"""Acceptance gates for the neutral router artifact and its ONNX path.

The artifact is written by training/export/export_router.py.

  a. neutral artifact + the ORIGINAL PyTorch routing embeddings (cached, as training used):
     eval AUC per head equals the joblib router's to within `--auc-exact-tol`;
  b. src ONNX encoder vs those PyTorch embeddings on the eval prompts: min / mean cosine
     (gate: min >= `--min-cos`);
  c. the full src path (raw prompt -> RouterTextCleaner -> ONNX -> features -> heads):
     eval AUC within `--auc-tol` of (a), and the `--target` knob's tier mix within
     `--mix-tol` (fraction) of (a)'s.
Plus single-request CPU latency of the src path (one thread, p50 / p95).

Reads the trained run and the cached embeddings from --data-root (read-only; aborts rather
than compute anything that training would cache). No torch is imported: gate (a) uses the
embeddings training cached with sentence-transformers.

Run:  python -m training.export.verify_router_export --artifact artifacts/heads/neutral/<run> \
          --data-root /path/to/main/repo
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

import training.settings as tsettings
from neuroroute.artifacts.features import RouterTextCleaner
from neuroroute.artifacts.manifest import load_meta
from neuroroute.artifacts.router import (
    MEDIUM_HEAD,
    SMALL_HEAD,
    load_encoder,
    load_router,
    two_step_choice,
)
from training.features.embed import embedding_paths
from training.models.train_lgbm import ARTIFACT, load_router_data
from training.models.train_tier import load_split_data

HEADS = (SMALL_HEAD, MEDIUM_HEAD)


def _mix(choice: np.ndarray) -> dict[str, float]:
    return {f"T{i + 1}": float((choice == i).mean()) for i in range(3)}


def _pct(ms: list[float]) -> dict[str, float]:
    return {
        "p50_ms": round(float(np.percentile(ms, 50)), 2),
        "p95_ms": round(float(np.percentile(ms, 95)), 2),
    }


def _bulk(enc: Any, texts: list[str], batch: int) -> np.ndarray:
    order = np.argsort([len(t) for t in texts])
    out = np.empty((len(texts), enc.dim), dtype=np.float32)
    for i in range(0, len(order), batch):
        idx = order[i : i + batch]
        out[idx] = enc.encode([texts[j] for j in idx])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--target", default="98%")
    ap.add_argument("--auc-exact-tol", type=float, default=1e-6)
    ap.add_argument("--min-cos", type=float, default=0.999)
    ap.add_argument("--auc-tol", type=float, default=0.002)
    ap.add_argument("--mix-tol", type=float, default=0.005)
    ap.add_argument("--latency-samples", type=int, default=200)
    ap.add_argument("--bulk-batch", type=int, default=64)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    meta = load_meta(a.artifact)
    run_id = meta.source_run_id
    # Training paths resolve against the data root; everything below only reads.
    tsettings.REPO_ROOT = a.data_root.resolve()
    cfg = tsettings.load_config()
    split = load_split_data(cfg)
    length = cfg.encoder.routing_max_seq_length
    cfg_r = cfg.model_copy(
        update={"encoder": cfg.encoder.model_copy(update={"max_seq_length": length})}
    )
    if not embedding_paths(cfg_r, split.full)[0].exists():
        sys.exit("routing embeddings are not cached under --data-root; refusing to compute them")
    rd = load_router_data(cfg)
    ev = rd.split.masks["eval"]
    df_ev = rd.split.df[ev]
    raw = df_ev["prompt"].tolist()
    router_text = rd.text["eval"].tolist()
    emb_torch = rd.emb["eval"]
    y = {h: rd.labels(cfg, h)["eval"] for h in HEADS}
    report: dict[str, Any] = {"run_id": run_id, "n_eval": int(ev.sum()), "target": a.target}

    # ---- cleaning port ----------------------------------------------------------
    clean = RouterTextCleaner.from_meta(meta.cleaning)
    same = sum(clean(p) == t for p, t in zip(raw, router_text, strict=True))
    report["cleaning_identical"] = f"{same}/{len(raw)}"

    # ---- a. neutral heads on torch embeddings vs the joblib router ---------------
    art = joblib.load(a.data_root / "artifacts/heads" / run_id / ARTIFACT)
    x_train = rd.x("eval")
    neutral_torch = load_router(a.artifact, encoder=None, threads=os.cpu_count() or 1)
    x_neutral = neutral_torch.features(router_text, emb_torch)
    pa: dict[str, np.ndarray] = {}
    gate_a: dict[str, Any] = {"feature_max_abs_diff": float(np.abs(x_neutral - x_train).max())}
    for h in HEADS:
        p_old = art["heads"][h].predict_proba(x_train)[:, 1]
        pa[h] = neutral_torch.heads[h].p_yes(x_neutral)
        auc_old = float(roc_auc_score(y[h], p_old))
        auc_new = float(roc_auc_score(y[h], pa[h]))
        gate_a[h] = {
            "auc_joblib": auc_old,
            "auc_neutral": auc_new,
            "prob_max_abs_diff": float(np.abs(pa[h] - p_old).max()),
            "pass": abs(auc_new - auc_old) <= a.auc_exact_tol,
        }
    knob = neutral_torch.knob(a.target)
    mix_a = _mix(two_step_choice(pa[SMALL_HEAD], pa[MEDIUM_HEAD], knob))
    gate_a["tier_mix"] = mix_a
    gate_a["pass"] = all(gate_a[h]["pass"] for h in HEADS)
    report["gate_a"] = gate_a
    print("gate a:", json.dumps(gate_a), flush=True)

    # ---- b. ONNX vs torch embeddings ----------------------------------------------
    bulk_enc = load_encoder(a.artifact, meta, threads=os.cpu_count() or 1)
    t0 = time.perf_counter()
    emb_onnx_clean = _bulk(bulk_enc, router_text, a.bulk_batch)
    cos = (emb_onnx_clean * emb_torch).sum(axis=1)
    gate_b = {
        "min_cos": float(cos.min()),
        "mean_cos": float(cos.mean()),
        "p001_cos": float(np.quantile(cos, 0.001)),
        "n_below_min": int((cos < a.min_cos).sum()),
        "encode_seconds": round(time.perf_counter() - t0, 1),
        "pass": bool(cos.min() >= a.min_cos),
    }
    report["gate_b"] = gate_b
    print("gate b:", json.dumps(gate_b), flush=True)

    # ---- c. full src path from raw prompts ----------------------------------------
    cleaned = [clean(p) for p in raw]
    emb_c = emb_onnx_clean if cleaned == router_text else _bulk(bulk_enc, cleaned, a.bulk_batch)
    pc_small, pc_medium = neutral_torch.probs(raw, emb_c)
    pc = {SMALL_HEAD: pc_small, MEDIUM_HEAD: pc_medium}
    gate_c: dict[str, Any] = {}
    for h in HEADS:
        auc = float(roc_auc_score(y[h], pc[h]))
        gate_c[h] = {
            "auc": auc,
            "delta_vs_a": auc - gate_a[h]["auc_neutral"],
            "pass": abs(auc - gate_a[h]["auc_neutral"]) <= a.auc_tol,
        }
    choice_a = two_step_choice(pa[SMALL_HEAD], pa[MEDIUM_HEAD], knob)
    choice_c = two_step_choice(pc_small, pc_medium, knob)
    mix_c = _mix(choice_c)
    gate_c["tier_mix"] = mix_c
    gate_c["tier_mix_delta"] = {t: mix_c[t] - mix_a[t] for t in mix_a}
    gate_c["choice_agreement"] = float((choice_a == choice_c).mean())
    gate_c["mix_pass"] = all(abs(d) <= a.mix_tol for d in gate_c["tier_mix_delta"].values())
    gate_c["pass"] = gate_c["mix_pass"] and all(gate_c[h]["pass"] for h in HEADS)
    report["gate_c"] = gate_c
    print("gate c:", json.dumps(gate_c), flush=True)

    # ---- latency: the serving path, one request at a time, one thread --------------
    serving = load_router(a.artifact, threads=1)
    rng = np.random.default_rng(cfg.seed)
    pick = rng.choice(len(raw), size=min(a.latency_samples, len(raw)), replace=False)
    sample = [raw[i] for i in pick]
    for t in sample[:5]:
        serving.probs([t])  # warm-up
    t_enc, t_rest = [], []
    for t in sample:
        t0 = time.perf_counter()
        txt = serving.clean(t)
        e = serving.encoder.encode([txt])
        t1 = time.perf_counter()
        x = serving.features([txt], e)
        for h in HEADS:
            serving.heads[h].p_yes(x)
        t2 = time.perf_counter()
        t_enc.append((t1 - t0) * 1e3)
        t_rest.append((t2 - t1) * 1e3)
    total = [p + q for p, q in zip(t_enc, t_rest, strict=True)]
    report["latency_cpu_1thread"] = {
        "n": len(sample),
        "clean_and_embed_onnx": _pct(t_enc),
        "features_and_heads": _pct(t_rest),
        "router_total": _pct(total),
        "baseline_torch_router_total": json.loads(
            (a.data_root / "runs" / run_id / "report.json").read_text()
        )["latency"]["router_total"],
    }
    print("latency:", json.dumps(report["latency_cpu_1thread"]), flush=True)

    report["all_pass"] = gate_a["pass"] and gate_b["pass"] and gate_c["pass"]
    out = a.out or a.artifact / "verify.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"ALL GATES {'PASS' if report['all_pass'] else 'FAIL'} -> {out}")


if __name__ == "__main__":
    main()
