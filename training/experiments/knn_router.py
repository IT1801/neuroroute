"""Nearest-neighbour outcome features for the router: the D-022 comparison.

The features are defined in training/features/knn.py (D-022). Train rows use leave-one-out
neighbours; calibration, selection and eval rows search all train rows, so train never
sees a held-out label.

Variants (`knn.variants`), all the same D-020 LightGBM seed ensemble:
  base       embedding + hand features (the current router)
  knn        base + kNN features
  knn_hand   hand + kNN features (no embedding columns)

The winner is chosen on `knn.select_on`; eval only reports. Each variant gets a paired
bootstrap of its AUC difference to `base`, and a within-source AUC check, because a
neighbour vote can partly encode "which dataset is this" (docs/13 §11).

Run:  python -m training.experiments.knn_router
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from training.features.knn import KnnIndex, build_index
from training.models.train_lgbm import HEADS, fit_head, load_router_data
from training.models.train_tier import (
    HELDOUT,
    SPLITS,
    baselines,
    classification_report,
    fmt_target,
    two_step_report,
)
from training.settings import load_config, load_models

MIN_SOURCE_ROWS = 100


def paired_delta(
    y: np.ndarray, p_base: np.ndarray, p_new: np.ndarray, n: int, seed: int
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        deltas.append(roc_auc_score(y[i], p_new[i]) - roc_auc_score(y[i], p_base[i]))
    d = np.array(deltas)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {
        "delta": round(float(roc_auc_score(y, p_new) - roc_auc_score(y, p_base)), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_not_better": round(float((d <= 0).mean()), 4),
    }


def within_source_auc(y: np.ndarray, p: np.ndarray, source: np.ndarray) -> float:
    """Mean AUC inside each source: ranking ability that is not 'which dataset'."""
    aucs = []
    for s in np.unique(source):
        m = source == s
        if m.sum() >= MIN_SOURCE_ROWS and 0 < y[m].mean() < 1:
            aucs.append(roc_auc_score(y[m], p[m]))
    return round(float(np.mean(aucs)), 4)


def query_latency(index: KnnIndex, q: np.ndarray) -> dict[str, float]:
    """One request: similarity to every train row + top-k + means (CPU, numpy)."""
    ms = []
    for row in q:
        t0 = time.perf_counter()
        index.features(row[None, :])
        ms.append((time.perf_counter() - t0) * 1e3)
    return {
        "p50_ms": round(float(np.percentile(ms, 50)), 3),
        "p95_ms": round(float(np.percentile(ms, 95)), 3),
    }


def main() -> None:
    cfg = load_config()
    models = load_models(cfg)
    kc = cfg.knn
    t_start = time.perf_counter()

    rd = load_router_data(cfg)
    data, masks = rd.split, rd.split.masks
    df = data.df
    print("rows used:", data.sizes)

    t0 = time.perf_counter()
    index = (
        rd.index if rd.index is not None else build_index(cfg, rd.emb["train"], df[masks["train"]])
    )
    knn = (
        rd.knn
        if rd.knn is not None
        else {s: index.features(rd.emb[s], leave_one_out=(s == "train")) for s in SPLITS}
    )
    knn_seconds = round(time.perf_counter() - t0, 1)
    names = index.names
    print(f"kNN features: {len(names)} columns in {knn_seconds}s")

    empty = {s: np.zeros((len(rd.emb[s]), 0), dtype=np.float32) for s in SPLITS}
    inputs = {
        "base": (rd.emb, rd.hand),
        "knn": (rd.emb, {s: np.hstack([rd.hand[s], knn[s]]) for s in SPLITS}),
        "knn_hand": (empty, {s: np.hstack([rd.hand[s], knn[s]]) for s in SPLITS}),
    }
    unknown = set(kc.variants) - set(inputs)
    if unknown or "base" not in kc.variants:
        raise ValueError(
            f"knn.variants must include base and only {sorted(inputs)}; got {kc.variants}"
        )

    labels = {head: rd.labels(cfg, head) for head in HEADS}
    source = {s: df.loc[masks[s], "source"].to_numpy() for s in HELDOUT}
    bins = cfg.calibration.ece_bins

    probs: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    report: dict[str, Any] = {
        "rows_used": data.sizes,
        "knn_features": names,
        "knn_seconds": knn_seconds,
        "variants": {},
    }
    for v in kc.variants:
        e, h = inputs[v]
        probs[v] = {}
        vr: dict[str, Any] = {}
        for head in HEADS:
            t0 = time.perf_counter()
            st = fit_head(cfg, e, h, labels[head], head)
            probs[v][head] = st["probs"]
            r: dict[str, Any] = {
                "train_seconds": round(time.perf_counter() - t0, 1),
                "train_auc": st["train_auc"],
            }
            for s in HELDOUT:
                c = classification_report(st["probs"][s], labels[head][s], ["no", "yes"], bins)
                r[s] = {
                    "auc": c["auc"],
                    "ece": c["ece"],
                    "within_source_auc": within_source_auc(
                        labels[head][s], st["probs"][s][:, 1], source[s]
                    ),
                }
            if v == "knn":
                gain = np.mean(
                    [
                        m.booster_.feature_importance(importance_type="gain")
                        for m in st["booster"].members
                    ],
                    axis=0,
                )
                d_emb, d_hand = e["train"].shape[1], rd.hand["train"].shape[1]
                total = float(gain.sum()) or 1.0
                r["gain_share"] = {
                    "embedding": round(float(gain[:d_emb].sum()) / total, 4),
                    "hand": round(float(gain[d_emb : d_emb + d_hand].sum()) / total, 4),
                    "knn": round(float(gain[d_emb + d_hand :].sum()) / total, 4),
                }
            vr[head] = r
            print(
                f"  {v:<9} {head:<16} sel AUC {r['selection']['auc']:.4f}  "
                f"eval AUC {r['eval']['auc']:.4f}  ECE {r['eval']['ece']:.4f}  "
                f"({r['train_seconds']}s)"
            )
        report["variants"][v] = vr

    # Paired bootstrap vs base, on selection (decides) and eval (reports).
    for v in kc.variants:
        if v == "base":
            continue
        for head in HEADS:
            report["variants"][v][head]["vs_base"] = {
                s: paired_delta(
                    labels[head][s],
                    probs["base"][head][s][:, 1],
                    probs[v][head][s][:, 1],
                    kc.bootstrap_resamples,
                    cfg.seed,
                )
                for s in HELDOUT
            }

    sel = kc.select_on
    mean_sel = {
        v: float(np.mean([report["variants"][v][hd][sel]["auc"] for hd in HEADS]))
        for v in kc.variants
    }
    winner = max(mean_sel, key=mean_sel.__getitem__)
    report["selected_on"] = sel
    report["winner"] = winner

    report["baselines"] = baselines(data.frames, models, cfg)
    top = f"always_{cfg.labels.tiers[-1]}"
    base_top = {s: report["baselines"][s][top] for s in HELDOUT}
    report["two_step"] = {
        v: two_step_report(
            probs[v]["small_suffices"],
            probs[v]["medium_suffices"],
            data.frames,
            models,
            cfg,
            base_top,
        )
        for v in sorted({"base", winner})
    }

    q = rd.emb["eval"][: cfg.lgbm.latency_samples]
    report["knn_query_latency"] = query_latency(index, q)

    run_id = f"{kc.run_name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = cfg.path(cfg.output.runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    report["run_id"] = run_id
    report["config"] = json.loads(cfg.model_dump_json())
    report["total_seconds"] = round(time.perf_counter() - t_start, 1)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2))

    print(f"\nrun dir: {run_dir}   total {report['total_seconds']}s")
    print(
        f"winner on {sel}: {winner}   (mean {sel} AUC: "
        + ", ".join(f"{k} {v:.4f}" for k, v in mean_sel.items())
        + ")"
    )
    print(
        f"\n{'variant':<9} {'head':<16} {'eval AUC':>8} {'within-src':>10} {'ECE':>6}  "
        "Δ vs base (eval, 95% CI)"
    )
    for v in kc.variants:
        for head in HEADS:
            r = report["variants"][v][head]
            d = r.get("vs_base", {}).get("eval")
            ds = f"{d['delta']:+.4f} {d['ci95']}" if d else ""
            print(
                f"{v:<9} {head:<16} {r['eval']['auc']:>8.4f} "
                f"{r['eval']['within_source_auc']:>10.4f} "
                f"{r['eval']['ece']:>6.4f}  {ds}"
            )
    if "knn" in report["variants"]:
        for head in HEADS:
            print(f"  knn gain share {head}: {report['variants']['knn'][head]['gain_share']}")
    print("\ntwo-step routing — knobs on SELECTION, scored on EVAL:")
    for v, ts in report["two_step"].items():
        print(f"  {v}")
        for t, val in ts["targets"].items():
            print(f"      {t:>4}: {fmt_target(val)}")
    print(f"\nkNN query latency (1 request, numpy): {report['knn_query_latency']}")


if __name__ == "__main__":
    main()
