"""Train, calibrate and evaluate routing heads on SPROUT outcome labels.

Heads (same features, different labels):
  tier                  3-class: cheapest sufficient tier (T1 / T2 / T3)
  small_suffices        binary: does the small (T1) model's answer suffice?
  medium_suffices       binary: does the medium (T2) model's answer suffice?
  *_soft                same, trained on peer-smoothed soft labels

Estimator: probe_logreg, frozen bge-small embeddings + logistic regression (a
linear probe). The router itself is LightGBM (training/models/train_lgbm.py, D-016..D-018);
this script keeps the label/split/routing machinery and the linear-probe reference.

Splits (no number reported on eval is tuned on eval):
  train        fit the heads
  calibration  fit isotonic calibration
  selection    choose routing knobs (tau, thresholds, two-step a/b) per quality target
  eval         score the chosen knobs; report whether each target was actually met

Data: estimators see `router_text` (cleaned, training/data/clean.py). Near duplicates
are excluded everywhere they leak; label-noisy rows are excluded from train and
calibration only, so selection and eval stay representative traffic.

Routing simulation uses SPROUT's real per-model judge scores and token counts.
It is still SPROUT's prompt mix, not our benchmark (D-012): these numbers are a
training diagnostic, not a submission result.

Run:  python -m training.models.train_tier
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)

from training.features.embed import cache_key, embedding_paths
from training.settings import ModelsConfig, TrainConfig, load_config, load_models

try:  # scikit-learn >= 1.6
    from sklearn.frozen import FrozenEstimator
except ImportError:  # pragma: no cover - older sklearn
    FrozenEstimator = None

SPLITS = ("train", "calibration", "selection", "eval")
HELDOUT = ("selection", "eval")  # splits routing policies are simulated on

Probs = dict[str, np.ndarray]  # split -> calibrated probabilities
Frames = dict[str, pd.DataFrame]  # split -> rows


# ---------------------------------------------------------------- metrics


def _bins(proba: np.ndarray, y_idx: np.ndarray, bins: int):  # type: ignore[no-untyped-def]
    conf = proba.max(axis=1)
    correct = proba.argmax(axis=1) == y_idx
    edges = np.linspace(0.0, 1.0, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            yield m, conf[m].mean(), correct[m].mean()


def top_label_ece(proba: np.ndarray, y_idx: np.ndarray, bins: int) -> float:
    return float(sum(m.mean() * abs(acc - c) for m, c, acc in _bins(proba, y_idx, bins)))


def reliability_points(proba: np.ndarray, y_idx: np.ndarray, bins: int) -> list[dict[str, float]]:
    return [
        {"conf": float(c), "acc": float(acc), "n": int(m.sum())}
        for m, c, acc in _bins(proba, y_idx, bins)
    ]


def classification_report(
    proba: np.ndarray, y_idx: np.ndarray, classes: list[str], bins: int
) -> dict[str, Any]:
    pred = proba.argmax(axis=1)
    labels = list(range(len(classes)))
    rec = recall_score(y_idx, pred, average=None, labels=labels, zero_division=0)
    out: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_idx, pred)), 4),
        "macro_f1": round(float(f1_score(y_idx, pred, average="macro")), 4),
        "recall": {c: round(float(r), 4) for c, r in zip(classes, rec, strict=True)},
        "ece": round(top_label_ece(proba, y_idx, bins), 4),
        "confusion": confusion_matrix(y_idx, pred, labels=labels).tolist(),
    }
    if len(classes) == 2:
        out["auc"] = round(float(roc_auc_score(y_idx, proba[:, 1])), 4)
    return out


# ---------------------------------------------------------------- simulation


def tier_cost(df: pd.DataFrame, models: ModelsConfig, tier: str) -> np.ndarray:
    r = models.tier_role(tier)
    return (
        df[f"in_tok_{tier}"].to_numpy() * r.price_in_per_mtok
        + df[f"out_tok_{tier}"].to_numpy() * r.price_out_per_mtok
    ) / 1e6


def simulate(
    df: pd.DataFrame, choice: np.ndarray, models: ModelsConfig, cfg: TrainConfig
) -> dict[str, float]:
    """Quality and cost of sending row i to tier index choice[i], using SPROUT outcomes."""
    tiers = cfg.labels.tiers
    rows = np.arange(len(df))
    scores = np.stack([df[f"score_{t}"].fillna(0.0).to_numpy() for t in tiers], axis=1)
    costs = np.stack([tier_cost(df, models, t) for t in tiers], axis=1)
    s, c = scores[rows, choice], costs[rows, choice]
    return {
        "mean_score": round(float(s.mean()), 4),
        "success_rate": round(float((s >= cfg.labels.sufficient_score).mean()), 4),
        "cost_per_1k_usd": round(float(c.mean() * 1000), 4),
        **{f"share_{t}": round(float((choice == i).mean()), 4) for i, t in enumerate(tiers)},
    }


def baselines(frames: Frames, models: ModelsConfig, cfg: TrainConfig) -> dict[str, Any]:
    """Always-T*, and the oracle, on each held-out split."""
    out: dict[str, Any] = {}
    for s, df in frames.items():
        n = len(df)
        b = {
            f"always_{t}": simulate(df, np.full(n, i), models, cfg)
            for i, t in enumerate(cfg.labels.tiers)
        }
        b["oracle"] = simulate(df, _tier_labels(df, cfg), models, cfg)
        out[s] = b
    return out


# ---------------------------------------------------------------- policies


def cumulative_choice(proba: np.ndarray, tau: float) -> np.ndarray:
    """Cheapest tier t with P(cheapest-sufficient <= t) >= tau. Uncertainty routes up (D-004)."""
    cum = np.cumsum(proba, axis=1)
    cum[:, -1] = 1.0
    # Tolerance for float summation (0.7 + 0.2 == 0.8999...), not a tuning knob.
    return (cum >= tau - 1e-9).argmax(axis=1)


def two_step_choice(p_small: np.ndarray, p_medium: np.ndarray, a: float, b: float) -> np.ndarray:
    """T1 if P(small ok) >= a, else T2 if P(medium ok) >= b, else T3."""
    return np.where(p_small >= a, 0, np.where(p_medium >= b, 1, 2))


def sweep(
    knobs: list[dict[str, Any]],
    choose: Callable[[str, dict[str, Any]], np.ndarray],
    frames: Frames,
    models: ModelsConfig,
    cfg: TrainConfig,
) -> list[dict[str, Any]]:
    """Simulate each knob setting on every held-out split: [{knob, selection, eval}]."""
    return [
        {"knob": k, **{s: simulate(frames[s], choose(s, k), models, cfg) for s in HELDOUT}}
        for k in knobs
    ]


def tier_routing(probs: Probs, frames: Frames, models: ModelsConfig, cfg: TrainConfig):  # type: ignore[no-untyped-def]
    knobs = [{"tau": t} for t in cfg.routing_eval.taus]
    return sweep(knobs, lambda s, k: cumulative_choice(probs[s], k["tau"]), frames, models, cfg)


def binary_routing(probs: Probs, frames: Frames, models: ModelsConfig, cfg: TrainConfig):  # type: ignore[no-untyped-def]
    """Escalate base -> up when P(base suffices) < threshold; vs random at the same rate."""
    r, tiers = cfg.routing_eval, cfg.labels.tiers
    base, up = tiers.index(r.binary_base_tier), tiers.index(r.binary_up_tier)
    knobs = [{"threshold": th} for th in r.binary_thresholds]
    pts = sweep(
        knobs,
        lambda s, k: np.where(probs[s][:, 1] < k["threshold"], up, base),
        frames,
        models,
        cfg,
    )
    rng = np.random.default_rng(r.random_seed)
    ev = frames["eval"]
    for p in pts:
        rate = (probs["eval"][:, 1] < p["knob"]["threshold"]).mean()
        rand = rng.random(len(ev)) < rate
        p["random_same_rate_eval"] = simulate(ev, np.where(rand, up, base), models, cfg)
    return pts


def two_step_routing(
    p_small: Probs, p_medium: Probs, frames: Frames, models: ModelsConfig, cfg: TrainConfig
) -> list[dict[str, Any]]:
    grid = cfg.routing_eval.two_step_grid
    knobs = [{"a": a, "b": b} for a in grid for b in grid]
    return sweep(
        knobs,
        lambda s, k: two_step_choice(p_small[s][:, 1], p_medium[s][:, 1], k["a"], k["b"]),
        frames,
        models,
        cfg,
    )


def pareto(points: list[dict[str, Any]], split: str = "eval") -> list[dict[str, Any]]:
    """Points not beaten on both cost (lower) and score (higher) on `split`, by cost.

    Descriptive only: it shows the achievable trade-off curve. Reported targets
    come from `select_targets`, which never looks at eval to choose.
    """
    front, best = [], -np.inf
    for p in sorted(points, key=lambda p: (p[split]["cost_per_1k_usd"], -p[split]["mean_score"])):
        if p[split]["mean_score"] > best:
            front.append(p)
            best = p[split]["mean_score"]
    return front


def select_targets(
    points: list[dict[str, Any]], base: dict[str, Any], cfg: TrainConfig
) -> dict[str, Any]:
    """For each quality target: choose the cheapest knob on `selection`, score it on `eval`.

    `base[split]` is always-top-tier on that split; targets are fractions of it.
    """
    top_sel, top_ev = base["selection"], base["eval"]
    out: dict[str, Any] = {}
    for frac in cfg.routing_eval.quality_targets:
        ok = [p for p in points if p["selection"]["mean_score"] >= frac * top_sel["mean_score"]]
        if not ok:
            out[f"{frac:.0%}"] = None
            continue
        pick = min(ok, key=lambda p: p["selection"]["cost_per_1k_usd"])
        ev = pick["eval"]
        quality = ev["mean_score"] / top_ev["mean_score"]
        out[f"{frac:.0%}"] = {
            "knob": pick["knob"],
            "eval_cost_per_1k_usd": ev["cost_per_1k_usd"],
            "eval_saving_vs_always_top": round(
                1 - ev["cost_per_1k_usd"] / top_ev["cost_per_1k_usd"], 4
            ),
            "eval_mean_score": ev["mean_score"],
            "eval_quality_vs_always_top": round(quality, 4),
            "met_on_eval": bool(quality >= frac - 1e-9),
            "selection_cost_per_1k_usd": pick["selection"]["cost_per_1k_usd"],
            **{f"share_{t}": ev[f"share_{t}"] for t in cfg.labels.tiers},
        }
    return out


def two_step_report(
    p_small: Probs,
    p_medium: Probs,
    frames: Frames,
    models: ModelsConfig,
    cfg: TrainConfig,
    base: dict[str, Any],
) -> dict[str, Any]:
    points = two_step_routing(p_small, p_medium, frames, models, cfg)
    front = pareto(points)
    rng = np.random.default_rng(cfg.routing_eval.random_seed)
    tiers, ev = cfg.labels.tiers, frames["eval"]
    for p in front:  # fair baseline: random routing with the same eval tier shares
        shares = np.array([p["eval"][f"share_{t}"] for t in tiers])
        rand = rng.choice(len(tiers), size=len(ev), p=shares / shares.sum())
        p["random_same_shares_eval"] = simulate(ev, rand, models, cfg)
    return {"eval_frontier": front, "targets": select_targets(points, base, cfg)}


# ---------------------------------------------------------------- heads


LabelFn = Callable[[pd.DataFrame, TrainConfig], np.ndarray]


@dataclass(frozen=True)
class Head:
    name: str
    classes: list[str]
    labels: LabelFn  # hard labels: used for calibration and eval, and train if no soft
    routing: Callable[..., list[dict[str, Any]]] | None = None
    soft_train: LabelFn | None = None  # P(class 1) targets for training only


def _tier_labels(df: pd.DataFrame, cfg: TrainConfig) -> np.ndarray:
    return df["label"].map({t: i for i, t in enumerate(cfg.labels.tiers)}).to_numpy()


def _suffices(tier: str) -> LabelFn:
    def hard(df: pd.DataFrame, cfg: TrainConfig) -> np.ndarray:
        return (
            (df[f"score_{tier}"].fillna(0.0) >= cfg.labels.sufficient_score).astype(int).to_numpy()
        )

    return hard


def _suffices_soft(tier: str) -> LabelFn:
    """Own outcome smoothed with similar-strength peers' outcomes (config: labels.peers)."""

    def soft(df: pd.DataFrame, cfg: TrainConfig) -> np.ndarray:
        thr, w = cfg.labels.sufficient_score, cfg.labels.peer_self_weight
        own = (df[f"score_{tier}"].fillna(0.0) >= thr).to_numpy(dtype=float)
        peer_cols = [f"peer_score_{tier}_{i}" for i in range(len(cfg.labels.peers[tier]))]
        peers = (df[peer_cols].fillna(0.0) >= thr).to_numpy(dtype=float).mean(axis=1)
        return w * own + (1.0 - w) * peers

    return soft


def heads(cfg: TrainConfig) -> list[Head]:
    yn = ["no", "yes"]
    return [
        Head("tier", list(cfg.labels.tiers), _tier_labels, tier_routing),
        Head("small_suffices", yn, _suffices("T1")),
        Head("small_suffices_soft", yn, _suffices("T1"), soft_train=_suffices_soft("T1")),
        Head("medium_suffices", yn, _suffices("T2"), binary_routing),
        Head("medium_suffices_soft", yn, _suffices("T2"), binary_routing, _suffices_soft("T2")),
    ]


# ---------------------------------------------------------------- estimators


def calibrate(clf: Any, x_cal: Any, y_cal: np.ndarray, method: str) -> CalibratedClassifierCV:
    if FrozenEstimator is not None:
        cal = CalibratedClassifierCV(FrozenEstimator(clf), method=method)
    else:  # pragma: no cover
        cal = CalibratedClassifierCV(clf, method=method, cv="prefit")
    cal.fit(x_cal, y_cal)
    return cal


def logreg(cfg: TrainConfig) -> LogisticRegression:
    return LogisticRegression(
        max_iter=cfg.logreg.max_iter,
        C=cfg.logreg.C,
        class_weight=cfg.logreg.class_weight,
        random_state=cfg.seed,
    )


def fit_soft(cfg: TrainConfig, x: Any, p: np.ndarray) -> LogisticRegression:
    """Binary logistic regression on soft targets: each row appears once as class 1
    with weight p and once as class 0 with weight 1 - p (cross-entropy on p)."""
    n = x.shape[0]
    stack = sp.vstack if sp.issparse(x) else np.vstack
    xx = stack([x, x])
    yy = np.concatenate([np.ones(n, dtype=int), np.zeros(n, dtype=int)])
    ww = np.concatenate([p, 1.0 - p])
    keep = ww > 0
    return logreg(cfg).fit(xx[keep], yy[keep], sample_weight=ww[keep])


def fit_eval(
    cfg: TrainConfig,
    x: dict[str, Any],
    y: dict[str, np.ndarray],
    soft_train: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit on train, calibrate on calibration, return calibrated probs on held-out splits."""
    if soft_train is None:
        clf = logreg(cfg).fit(x["train"], y["train"])
    else:
        clf = fit_soft(cfg, x["train"], soft_train)
    cal = calibrate(clf, x["calibration"], y["calibration"], cfg.calibration.method)
    return {
        "raw_eval": clf.predict_proba(x["eval"]),
        "probs": {s: cal.predict_proba(x[s]) for s in HELDOUT},
        "calibrated": cal,
    }


# ---------------------------------------------------------------- outputs


def plot(run_dir: Path, report: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1, label="perfect")
    for hname, h in report["heads"].items():
        for ename, est in h["estimators"].items():
            pts = est["reliability_calibrated"]
            ax.plot(
                [p["conf"] for p in pts],
                [p["acc"] for p in pts],
                marker="o",
                label=f"{hname}/{ename}",
            )
    ax.set(
        xlabel="predicted confidence",
        ylabel="observed accuracy",
        title="Reliability on eval (calibrated)",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(run_dir / "reliability.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.8))
    for name, ts in report.get("two_step", {}).items():
        pts = ts["eval_frontier"]
        ax.plot(
            [p["eval"]["cost_per_1k_usd"] for p in pts],
            [p["eval"]["mean_score"] for p in pts],
            lw=2,
            label=f"two-step {name}",
        )
        picked = [t for t in ts["targets"].values() if t]
        ax.scatter(
            [t["eval_cost_per_1k_usd"] for t in picked],
            [t["eval_mean_score"] for t in picked],
            marker="*",
            s=90,
            zorder=4,
        )
    for hname, h in report["heads"].items():
        for ename, est in h["estimators"].items():
            pts = est["routing"]
            if pts and ename == "probe_logreg":
                ax.plot(
                    [p["eval"]["cost_per_1k_usd"] for p in pts],
                    [p["eval"]["mean_score"] for p in pts],
                    marker="o",
                    label=f"{hname}/{ename}",
                )
    for name, b in report["baselines"]["eval"].items():
        ax.scatter(b["cost_per_1k_usd"], b["mean_score"], marker="s", s=50, zorder=3)
        ax.annotate(
            name,
            (b["cost_per_1k_usd"], b["mean_score"]),
            textcoords="offset points",
            xytext=(5, -10),
            fontsize=8,
        )
    ax.set(
        xlabel="cost per 1k requests (USD)",
        ylabel="mean judge score",
        title="Eval cost vs quality (stars: knobs chosen on selection split)",
    )
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(run_dir / "cost_quality.png", dpi=130)
    plt.close(fig)


def update_manifest(cfg: TrainConfig, entries: list[dict[str, Any]]) -> None:
    path = cfg.path(cfg.output.manifest_path)
    manifest = json.loads(path.read_text()) if path.exists() else {"heads": []}
    manifest["heads"].extend(entries)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def fmt_target(t: dict[str, Any] | None) -> str:
    if t is None:
        return "unreached on selection"
    mark = "met" if t["met_on_eval"] else f"MISSED ({t['eval_quality_vs_always_top']:.1%})"
    return f"${t['eval_cost_per_1k_usd']:.2f} (-{t['eval_saving_vs_always_top']:.0%}) {mark}"


def print_targets(rows: dict[str, dict[str, Any]]) -> None:
    print("\nknobs chosen on SELECTION, scored on EVAL — cost per 1k (saving vs always-T3):")
    for name, t in rows.items():
        print(f"  {name:<26}")
        for q, v in t.items():
            print(f"      {q:>4}: {fmt_target(v)}")


# ---------------------------------------------------------------- data


@dataclass
class SplitData:
    full: pd.DataFrame  # all prepared rows, before filtering
    df: pd.DataFrame  # rows kept after filtering
    emb: np.ndarray  # embeddings aligned with df
    masks: dict[str, np.ndarray]
    frames: Frames  # held-out splits' rows, for simulation
    filtering: dict[str, dict[str, int]]
    sizes: dict[str, int]

    @property
    def ev(self) -> pd.DataFrame:
        return self.frames["eval"]


def _selection_mask(full: pd.DataFrame, frac: float) -> np.ndarray:
    """Deterministic half of the calibration split, keyed on row id (a hex digest)."""
    u = full["id"].str[:8].map(lambda h: int(h, 16) / 16**8).to_numpy()
    return (full["split"] == "calibration").to_numpy() & (u < frac)


def load_split_data(cfg: TrainConfig) -> SplitData:
    """Prepared rows + cached embeddings, split four ways and filtered."""
    full = pd.read_parquet(cfg.path(cfg.data.labels_path))
    emb_path, dup_path, _ = embedding_paths(cfg, full)
    if not emb_path.exists():
        raise FileNotFoundError(
            "embeddings missing — run `python -m training.features.embed` first"
        )
    emb_all = np.load(emb_path)
    near_dup = np.load(dup_path)

    full = full.copy()
    full.loc[_selection_mask(full, cfg.calibration.selection_fraction), "split"] = "selection"

    # Near duplicates leave every split; label-noisy rows leave train/calibration only.
    split = full["split"].to_numpy()
    noisy = full["label_noisy"].to_numpy() & np.isin(split, ["train", "calibration"])
    keep = ~near_dup & ~noisy
    filtering = {
        "near_dup_removed": pd.Series(near_dup).groupby(split).sum().to_dict(),
        "label_noisy_removed": pd.Series(noisy & ~near_dup).groupby(split).sum().to_dict(),
    }
    filtering = {k: {s: int(n) for s, n in v.items()} for k, v in filtering.items()}

    df = full[keep].reset_index(drop=True)
    masks = {s: (df["split"] == s).to_numpy() for s in SPLITS}
    return SplitData(
        full=full,
        df=df,
        emb=emb_all[keep],
        masks=masks,
        frames={s: df[masks[s]].reset_index(drop=True) for s in HELDOUT},
        filtering=filtering,
        sizes={s: int(m.sum()) for s, m in masks.items()},
    )


# ---------------------------------------------------------------- main


def main() -> None:
    cfg = load_config()
    models = load_models(cfg)
    t_start = time.perf_counter()

    data = load_split_data(cfg)
    df, masks, frames, ev = data.df, data.masks, data.frames, data.ev
    print("filtering:", data.filtering)
    print("rows used:", data.sizes)

    features = {
        "probe_logreg": {s: data.emb[m] for s, m in masks.items()},
    }

    bins = cfg.calibration.ece_bins
    tiers = cfg.labels.tiers
    base_all = baselines(frames, models, cfg)
    base_top = {s: base_all[s][f"always_{tiers[-1]}"] for s in HELDOUT}
    report: dict[str, Any] = {
        "filtering": data.filtering,
        "rows_used": data.sizes,
        "heads": {},
        "baselines": base_all,
    }
    fitted: dict[tuple[str, str], Any] = {}
    probs: dict[tuple[str, str], Probs] = {}

    for head in heads(cfg):
        y_all = head.labels(df, cfg)
        y = {s: y_all[m] for s, m in masks.items()}
        soft = None if head.soft_train is None else head.soft_train(df, cfg)[masks["train"]]
        h: dict[str, Any] = {
            "classes": head.classes,
            "eval_class_share": {
                c: round(float((y["eval"] == i).mean()), 4) for i, c in enumerate(head.classes)
            },
            "estimators": {},
        }
        for ename, x in features.items():
            t0 = time.perf_counter()
            res = fit_eval(cfg, x, y, soft)
            secs = time.perf_counter() - t0
            fitted[(head.name, ename)] = res["calibrated"]
            probs[(head.name, ename)] = res["probs"]
            cal = res["probs"]["eval"]
            routing = head.routing(res["probs"], frames, models, cfg) if head.routing else []
            h["estimators"][ename] = {
                "train_seconds": round(secs, 1),
                "raw": classification_report(res["raw_eval"], y["eval"], head.classes, bins),
                "calibrated": classification_report(cal, y["eval"], head.classes, bins),
                "reliability_calibrated": reliability_points(cal, y["eval"], bins),
                "routing": routing,
                "targets": select_targets(routing, base_top, cfg) if routing else {},
                "per_source_accuracy": (
                    pd.Series(cal.argmax(axis=1) == y["eval"])
                    .groupby(ev["source"])
                    .mean()
                    .round(3)
                    .to_dict()
                ),
            }
            c = h["estimators"][ename]["calibrated"]
            print(
                f"{head.name}/{ename}: {secs:.1f}s  acc {c['accuracy']}  "
                f"macroF1 {c['macro_f1']}  ECE {c['ece']}"
                + (f"  AUC {c['auc']}" if "auc" in c else "")
            )
        report["heads"][head.name] = h

    # Two-step 3-way routing from the two binary heads, hard vs soft labels.
    report["two_step"] = {}
    for variant, suffix in (("hard", ""), ("soft", "_soft")):
        for ename in features:
            report["two_step"][f"{variant}/{ename}"] = two_step_report(
                probs[(f"small_suffices{suffix}", ename)],
                probs[(f"medium_suffices{suffix}", ename)],
                frames,
                models,
                cfg,
                base_top,
            )

    run_id = f"{cfg.run_name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = cfg.path(cfg.output.runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    report["run_id"] = run_id
    report["config"] = json.loads(cfg.model_dump_json())
    report["total_seconds"] = round(time.perf_counter() - t_start, 1)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2))
    plot(run_dir, report)

    art_dir = cfg.path(cfg.output.artifacts_dir) / run_id
    art_dir.mkdir(parents=True, exist_ok=True)
    dataset_key = cache_key(cfg, data.full[["id", "text_hash"]])
    entries = []
    for head in heads(cfg):
        for ename in features:
            artifact = {
                "classes": head.classes,
                "calibrated": fitted[(head.name, ename)],
                "encoder": cfg.encoder.name,
            }
            joblib.dump(artifact, art_dir / f"{head.name}_{ename}.joblib")
        est = report["heads"][head.name]["estimators"]
        entries.append(
            {
                "run_id": run_id,
                "head": head.name,
                "classes": head.classes,
                "label_source": "oracle:sprout",
                "tier_models": {t: models.tier_role(t).model for t in tiers},
                "encoder": cfg.encoder.name,
                "dataset_key": dataset_key,
                "files": [f"{head.name}_{e}.joblib" for e in features],
                "ece_eval": {k: v["calibrated"]["ece"] for k, v in est.items()},
                "accuracy_eval": {k: v["calibrated"]["accuracy"] for k, v in est.items()},
            }
        )
    update_manifest(cfg, entries)

    print(f"\nrun dir:   {run_dir}\nartifacts: {art_dir}\ntotal {report['total_seconds']}s")
    print("\nbaselines on eval:")
    for k, v in base_all["eval"].items():
        print(f"  {k:<10} score {v['mean_score']}  cost/1k ${v['cost_per_1k_usd']}")

    rows = {f"3-class/{e}": v["targets"] for e, v in report["heads"]["tier"]["estimators"].items()}
    rows |= {
        f"medium-only/{e}": v["targets"]
        for e, v in report["heads"]["medium_suffices"]["estimators"].items()
    }
    rows |= {f"two-step {k}": v["targets"] for k, v in report["two_step"].items()}
    print_targets(rows)


if __name__ == "__main__":
    main()
