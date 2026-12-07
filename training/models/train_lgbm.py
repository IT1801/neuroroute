"""The router: routing embedding + hand features -> LightGBM per head (D-016, D-017, D-018).

One LightGBM per binary head over the bge-small embedding of the first
`encoder.routing_max_seq_length` tokens, the cheap hand features in
training/features/features.py and, with `lgbm.use_knn`, the nearest-neighbour outcome
features in training/features/knn.py (D-022); isotonic-calibrated. Two heads feed two-step routing:

  small_suffices   P(T1 answers correctly)  -> T1 if >= a
  medium_suffices  P(T2 answers correctly)  -> else T2 if >= b, else T3

Reference baseline on the same rows: logistic regression on the embedding alone
(`lr_emb`). Retrieval is not a head: RAG stays a tool (`doc_search`, D-001).
Knobs are chosen on `selection` and scored on `eval`.

Run:  python -m training.models.train_lgbm
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split

from training.features.embed import routing_embeddings
from training.features.features import FEATURE_NAMES, text_features
from training.features.knn import KnnIndex, build_index
from training.models.train_tier import (
    HELDOUT,
    SPLITS,
    Probs,
    SplitData,
    _suffices,
    baselines,
    calibrate,
    classification_report,
    fit_eval,
    fmt_target,
    load_split_data,
    reliability_points,
    two_step_report,
    update_manifest,
)
from training.settings import TrainConfig, load_config, load_models

HEADS = {"small_suffices": "T1", "medium_suffices": "T2"}
ROUTER = "lgbm"
ARTIFACT = "lgbm.joblib"


# Config name -> LightGBM sklearn argument, for parameters a head may override.
TUNABLE = {
    "num_leaves": "num_leaves",
    "min_child_samples": "min_child_samples",
    "feature_fraction": "colsample_bytree",
    "bagging_fraction": "subsample",
    "lambda_l2": "reg_lambda",
    "learning_rate": "learning_rate",
}


def lgbm_params(
    cfg: TrainConfig, head: str | None = None, override: dict[str, float] | None = None
) -> dict[str, float]:
    """Shared `lgbm:` values, then the head's `head_params`, then an explicit override."""
    c = cfg.lgbm
    p: dict[str, float] = {k: getattr(c, k) for k in TUNABLE}
    p |= c.head_params.get(head, {}) if head else {}
    p |= override or {}
    unknown = set(p) - set(TUNABLE)
    if unknown:
        raise ValueError(f"unknown LightGBM parameters: {sorted(unknown)}")
    return p


def lgbm(
    cfg: TrainConfig,
    head: str | None = None,
    override: dict[str, float] | None = None,
    seed: int | None = None,
) -> lgb.LGBMClassifier:
    c = cfg.lgbm
    p = lgbm_params(cfg, head, override)
    return lgb.LGBMClassifier(
        n_estimators=c.n_estimators,
        subsample_freq=c.bagging_freq,
        random_state=cfg.seed if seed is None else seed,
        verbose=-1,
        **{
            TUNABLE[k]: (int(v) if k in ("num_leaves", "min_child_samples") else v)
            for k, v in p.items()
        },
    )


def fit_lgbm(
    cfg: TrainConfig,
    x: np.ndarray,
    y: np.ndarray,
    head: str | None = None,
    override: dict[str, float] | None = None,
    seed: int | None = None,
) -> lgb.LGBMClassifier:
    """Fit with early stopping on a stratified slice of the train split.

    `seed` drives both LightGBM's sampling and which train rows form the slice.
    """
    seed = cfg.seed if seed is None else seed
    x_fit, x_stop, y_fit, y_stop = train_test_split(
        x,
        y,
        test_size=cfg.lgbm.early_stopping_fraction,
        stratify=y,
        random_state=seed,
    )
    model = lgbm(cfg, head, override, seed)
    model.fit(
        x_fit,
        y_fit,
        eval_X=(x_stop,),
        eval_y=(y_stop,),
        eval_metric="auc",
        callbacks=[lgb.early_stopping(cfg.lgbm.early_stopping_rounds, verbose=False)],
    )
    return model


class SeedEnsemble(ClassifierMixin, BaseEstimator):
    """Mean of several LightGBMs trained with different seeds (D-020).

    Averaging removes the run-to-run variance from bagging, column sampling and
    the early-stopping slice without making any single model less flexible.
    """

    def __init__(self, members: list[lgb.LGBMClassifier]) -> None:
        self.members = members
        self.classes_ = members[0].classes_

    def fit(self, x: np.ndarray, y: np.ndarray) -> SeedEnsemble:
        """Members arrive fitted (see fit_ensemble); sklearn only needs the method to exist."""
        raise NotImplementedError("SeedEnsemble is built prefit by fit_ensemble()")

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return np.mean([m.predict_proba(x) for m in self.members], axis=0)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(x).argmax(axis=1)]

    def best_iterations(self) -> list[int]:
        return [int(m.best_iteration_) for m in self.members]


def fit_ensemble(
    cfg: TrainConfig,
    x: np.ndarray,
    y: np.ndarray,
    head: str | None = None,
    n_seeds: int | None = None,
    override: dict[str, float] | None = None,
) -> SeedEnsemble:
    n = cfg.lgbm.n_seeds if n_seeds is None else n_seeds
    return SeedEnsemble([fit_lgbm(cfg, x, y, head, override, seed=cfg.seed + i) for i in range(n)])


@dataclass
class RouterData:
    split: SplitData
    emb: dict[str, np.ndarray]  # routing-length embeddings per split
    hand: dict[str, np.ndarray]  # hand features per split
    text: dict[str, pd.Series]
    knn: dict[str, np.ndarray] | None = None  # D-022 kNN features per split
    index: KnnIndex | None = None

    def labels(self, cfg: TrainConfig, head: str) -> dict[str, np.ndarray]:
        y_all = _suffices(HEADS[head])(self.split.df, cfg)
        return {s: y_all[m] for s, m in self.split.masks.items()}

    def x(self, split: str) -> np.ndarray:
        """The router's full input rows for one split."""
        return router_features(
            self.emb[split], self.hand[split], None if self.knn is None else self.knn[split]
        )


def load_router_data(cfg: TrainConfig) -> RouterData:
    """Filtered splits plus the router's inputs: 128-token embeddings (D-017) + hand features."""
    data = load_split_data(cfg)
    df, masks = data.df, data.masks
    text = {s: df.loc[m, "router_text"] for s, m in masks.items()}
    # data.emb (full length) is only for dedupe; the router uses routing-length embeddings.
    r_all = routing_embeddings(cfg, data.full)
    r_emb = r_all[pd.Index(data.full["id"]).get_indexer(df["id"])]
    emb = {s: r_emb[m] for s, m in masks.items()}
    knn, index = None, None
    if cfg.lgbm.use_knn:
        index = build_index(cfg, emb["train"], df[masks["train"]])
        knn = {s: index.features(emb[s], leave_one_out=(s == "train")) for s in SPLITS}
    return RouterData(
        split=data,
        emb=emb,
        hand={s: text_features(text[s]) for s in SPLITS},
        text=text,
        knn=knn,
        index=index,
    )


def router_features(emb: np.ndarray, hand: np.ndarray, knn: np.ndarray | None = None) -> np.ndarray:
    """The router's input row: [embedding | hand features | kNN features (D-022)]."""
    return np.hstack([emb, hand] if knn is None else [emb, hand, knn])


def fit_head(
    cfg: TrainConfig,
    emb: dict[str, np.ndarray],
    hand: dict[str, np.ndarray],
    y: dict[str, np.ndarray],
    head: str | None = None,
    knn: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """One router head: LightGBM fit on train, isotonic on calibration, probs on held-out."""
    x = {s: router_features(emb[s], hand[s], None if knn is None else knn[s]) for s in SPLITS}
    booster = fit_ensemble(cfg, x["train"], y["train"], head)
    cal = calibrate(booster, x["calibration"], y["calibration"], cfg.calibration.method)
    return {
        "booster": booster,
        "calibrated": cal,
        "probs": {s: cal.predict_proba(x[s]) for s in HELDOUT},
        "train_auc": classification_report(
            cal.predict_proba(x["train"]), y["train"], ["no", "yes"], cfg.calibration.ece_bins
        )["auc"],
    }


def gain_shares(model: SeedEnsemble, groups: dict[str, slice]) -> dict[str, float]:
    """Share of split gain per feature group, averaged over the ensemble's members."""
    shares = []
    for m in model.members:
        gain = m.booster_.feature_importance(importance_type="gain")
        total = float(gain.sum()) or 1.0
        shares.append({g: float(gain[s].sum()) / total for g, s in groups.items()})
    return {g: round(float(np.mean([sh[g] for sh in shares])), 4) for g in groups}


def pct(ms: list[float]) -> dict[str, float]:
    return {
        "p50_ms": round(float(np.percentile(ms, 50)), 2),
        "p95_ms": round(float(np.percentile(ms, 95)), 2),
    }


def latency(
    cfg: TrainConfig, texts: list[str], heads: dict[str, Any], index: KnnIndex | None = None
) -> dict[str, Any]:
    """Single-request routing time on CPU, from cleaned text to both calibrated probs."""
    import torch
    from sentence_transformers import SentenceTransformer

    # One request is served on one thread. It also avoids a deadlock: LightGBM
    # and torch each load their own libomp on macOS, and a multi-threaded torch
    # op after LightGBM has trained hangs in the OpenMP join barrier.
    torch.set_num_threads(1)
    enc = SentenceTransformer(cfg.encoder.name, device="cpu")
    enc.max_seq_length = cfg.encoder.routing_max_seq_length
    enc.encode(texts[:5], normalize_embeddings=True)  # warm-up

    t_embed, t_heads = [], []
    for t in texts:
        t0 = time.perf_counter()
        e = enc.encode([t], normalize_embeddings=True)
        t1 = time.perf_counter()
        k = None if index is None else index.features(e)
        x = router_features(e, text_features(pd.Series([t])), k)
        for cal in heads.values():
            cal.predict_proba(x)
        t2 = time.perf_counter()
        t_embed.append((t1 - t0) * 1e3)
        t_heads.append((t2 - t1) * 1e3)
    total = [a + b for a, b in zip(t_embed, t_heads, strict=True)]
    return {
        "embed_cpu_torch": pct(t_embed),
        "features_and_heads": pct(t_heads),
        "router_total": pct(total),
        "within_budget": pct(total)["p95_ms"] <= cfg.lgbm.latency_budget_p95_ms,
    }


def main() -> None:
    cfg = load_config()
    models = load_models(cfg)
    t_start = time.perf_counter()
    rd = load_router_data(cfg)
    data, emb, hand, text = rd.split, rd.emb, rd.hand, rd.text
    frames = data.frames
    print("rows used:", data.sizes)
    d_emb, d_hand = emb["train"].shape[1], hand["train"].shape[1]
    d_knn = 0 if rd.knn is None else rd.knn["train"].shape[1]
    groups = {"embedding": slice(0, d_emb), "hand": slice(d_emb, d_emb + d_hand)}
    if d_knn:
        groups["knn"] = slice(d_emb + d_hand, d_emb + d_hand + d_knn)

    bins = cfg.calibration.ece_bins
    report: dict[str, Any] = {
        "rows_used": data.sizes,
        "filtering": data.filtering,
        "routing_max_seq_length": cfg.encoder.routing_max_seq_length,
        "hand_features": FEATURE_NAMES,
        "knn_features": None if rd.index is None else rd.index.names,
        "heads": {},
        "baselines": baselines(frames, models, cfg),
        "two_step": {},
    }
    top = f"always_{cfg.labels.tiers[-1]}"
    base_top = {s: report["baselines"][s][top] for s in HELDOUT}

    proba: dict[tuple[str, str], Probs] = {}
    fitted: dict[str, Any] = {}

    for head in HEADS:
        y = rd.labels(cfg, head)
        h: dict[str, Any] = {"estimators": {}}

        def record(method: str, p: Probs, secs: float, *, _h=h, _y=y, _head=head) -> None:
            proba[(_head, method)] = p
            c = classification_report(p["eval"], _y["eval"], ["no", "yes"], bins)
            _h["estimators"][method] = {
                "train_seconds": round(secs, 1),
                "calibrated": c,
                "reliability_calibrated": reliability_points(p["eval"], _y["eval"], bins),
            }
            print(
                f"  {_head:<16} {method:<8} AUC {c['auc']:.4f}  ECE {c['ece']:.4f}  ({secs:.1f}s)"
            )

        t0 = time.perf_counter()
        record("lr_emb", fit_eval(cfg, emb, y)["probs"], time.perf_counter() - t0)

        t0 = time.perf_counter()
        st = fit_head(cfg, emb, hand, y, head, rd.knn)
        record(ROUTER, st["probs"], time.perf_counter() - t0)
        fitted[head] = st["calibrated"]
        h[ROUTER] = {
            "params": lgbm_params(cfg, head),
            "n_seeds": len(st["booster"].members),
            "best_iterations": st["booster"].best_iterations(),
            "train_auc": st["train_auc"],
            "gain_share": gain_shares(st["booster"], groups),
        }
        report["heads"][head] = h

    methods = list(report["heads"]["small_suffices"]["estimators"])
    for method in methods:
        report["two_step"][method] = two_step_report(
            proba[("small_suffices", method)],
            proba[("medium_suffices", method)],
            frames,
            models,
            cfg,
            base_top,
        )

    run_id = f"{cfg.lgbm.run_name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = cfg.path(cfg.output.runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    report["run_id"] = run_id
    report["config"] = json.loads(cfg.model_dump_json())
    report["total_seconds"] = round(time.perf_counter() - t_start, 1)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2))

    art_dir = cfg.path(cfg.output.artifacts_dir) / run_id
    art_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "heads": fitted,
            "encoder": cfg.encoder.name,
            "routing_max_seq_length": cfg.encoder.routing_max_seq_length,
            "hand_features": FEATURE_NAMES,
            "knn": None if rd.index is None else rd.index.to_dict(),
        },
        art_dir / ARTIFACT,
    )
    update_manifest(
        cfg,
        [
            {
                "run_id": run_id,
                "head": head,
                "estimator": ROUTER,
                "label_source": "oracle:sprout",
                "encoder": cfg.encoder.name,
                "routing_max_seq_length": cfg.encoder.routing_max_seq_length,
                "files": [ARTIFACT],
                "auc_eval": report["heads"][head]["estimators"][ROUTER]["calibrated"]["auc"],
                "ece_eval": report["heads"][head]["estimators"][ROUTER]["calibrated"]["ece"],
            }
            for head in HEADS
        ],
    )

    print(f"\nrun dir: {run_dir}   total {report['total_seconds']}s")
    print(f"\n{'method':<8} {'AUC small':>9} {'AUC med':>8} {'ECE small':>9} {'ECE med':>8}")
    for m in methods:
        c = [report["heads"][hd]["estimators"][m]["calibrated"] for hd in HEADS]
        auc = f"{c[0]['auc']:>9.4f} {c[1]['auc']:>8.4f}"
        print(f"{m:<8} {auc} {c[0]['ece']:>9.4f} {c[1]['ece']:>8.4f}")
    for hd in HEADS:
        print(f"  {hd}: {report['heads'][hd][ROUTER]}")

    ev_top = base_top["eval"]
    print(
        f"\nalways-T3 on eval: score {ev_top['mean_score']}  cost/1k ${ev_top['cost_per_1k_usd']}"
    )
    print("two-step routing — knobs chosen on SELECTION, scored on EVAL:")
    for m in methods:
        print(f"  {m}")
        for q, v in report["two_step"][m]["targets"].items():
            print(f"      {q:>4}: {fmt_target(v)}")

    # Last, after everything above is saved: torch + LightGBM share a process here.
    print("\nmeasuring single-request latency on CPU...", flush=True)
    sample = text["eval"].sample(cfg.lgbm.latency_samples, random_state=cfg.seed).tolist()
    report["latency"] = latency(cfg, sample, fitted, rd.index)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2))
    print("single-request latency (CPU, one thread):")
    for k, v in report["latency"].items():
        if isinstance(v, dict):
            print(f"  {k:<20} p50 {v['p50_ms']:>7} ms   p95 {v['p95_ms']:>7} ms")
    budget = cfg.lgbm.latency_budget_p95_ms
    print(f"  within {budget} ms p95: {report['latency']['within_budget']}")


if __name__ == "__main__":
    # Run through the importable module so pickled classes (SeedEnsemble) are saved
    # as training.models.train_lgbm.SeedEnsemble, not __main__.SeedEnsemble.
    import training.models.train_lgbm

    training.models.train_lgbm.main()
