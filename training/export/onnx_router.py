"""Bring the D-016 router's latency down: ONNX encoder, int8, shorter routing inputs.

For every (routing length, precision) in `onnx_router` config:
  1. train rows are embedded with torch at that length (training only needs a
     faithful encoder); calibration/selection/eval rows with the ONNX encoder that
     would serve, so scores include any drift from export or quantization;
  2. the router head (LightGBM over [embedding | hand features], D-018) is
     refit and scored with the usual two-step procedure (knobs on selection);
  3. single-request routing latency is measured on CPU, one thread, end to end
     from cleaned text to both calibrated probabilities.

Order matters on macOS: all torch work happens before LightGBM trains (the two
load separate libomp copies; see docs/13, "LightGBM heads").

Run:  python -m training.export.onnx_router
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from training.features.embed import encode
from training.features.features import text_features
from training.models.train_lgbm import HEADS, fit_head, router_features
from training.models.train_tier import (
    HELDOUT,
    SPLITS,
    _suffices,
    baselines,
    classification_report,
    fmt_target,
    load_split_data,
    two_step_report,
)
from training.settings import TrainConfig, load_config, load_models

INPUTS = ("input_ids", "attention_mask", "token_type_ids")


# ---------------------------------------------------------------- export


def export(cfg: TrainConfig) -> dict[str, Path]:
    """Export the encoder (CLS output) to ONNX fp32, then dynamic-quantize to int8."""
    out = cfg.path(cfg.onnx_router.export_dir)
    paths = {"fp32": out / "model_fp32.onnx", "int8": out / "model_int8.onnx"}
    if all(p.exists() for p in paths.values()):
        return paths
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModel, AutoTokenizer

    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(cfg.encoder.name)
    model = AutoModel.from_pretrained(cfg.encoder.name, attn_implementation="eager").eval()

    class Cls(torch.nn.Module):
        def __init__(self, m: Any) -> None:
            super().__init__()
            self.m = m

        def forward(self, input_ids: Any, attention_mask: Any, token_type_ids: Any) -> Any:
            h = self.m(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            ).last_hidden_state
            return h[:, 0]

    dummy = tok(
        ["export the encoder", "a second, longer example input"], padding=True, return_tensors="pt"
    )
    # The torch.export-based exporter: the legacy TorchScript one segfaults on
    # this model with torch 2.15 on macOS.
    batch = torch.export.Dim("batch")
    seq = torch.export.Dim("seq", max=cfg.encoder.max_seq_length)
    with torch.no_grad():
        prog = torch.onnx.export(
            Cls(model),
            tuple(dummy[n] for n in INPUTS),
            dynamic_shapes={n: {0: batch, 1: seq} for n in INPUTS},
            input_names=list(INPUTS),
            output_names=["cls"],
            opset_version=cfg.onnx_router.opset,
            dynamo=True,
            external_data=False,
        )
    prog.save(str(paths["fp32"]))
    quantize_dynamic(str(paths["fp32"]), str(paths["int8"]), weight_type=QuantType.QInt8)
    return paths


class OnnxEncoder:
    """bge-small on onnxruntime: tokenize, CLS vector, L2-normalize (as sentence-transformers)."""

    def __init__(self, cfg: TrainConfig, path: Path, max_len: int, threads: int) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.tok = AutoTokenizer.from_pretrained(cfg.encoder.name)
        self.max_len = max_len

    def __call__(self, texts: list[str]) -> np.ndarray:
        enc = self.tok(
            texts, truncation=True, max_length=self.max_len, padding=True, return_tensors="np"
        )
        cls = self.sess.run(None, {n: enc[n].astype(np.int64) for n in INPUTS})[0]
        return cls / np.linalg.norm(cls, axis=1, keepdims=True)

    def bulk(self, texts: list[str], batch: int) -> np.ndarray:
        """Batch by length (less padding), return in the original order."""
        order = np.argsort([len(t) for t in texts])
        parts = [
            self([texts[j] for j in order[i : i + batch]]) for i in range(0, len(order), batch)
        ]
        out = np.empty_like(np.vstack(parts), dtype=np.float32)
        out[order] = np.vstack(parts)
        return out


# ---------------------------------------------------------------- embeddings


def _key(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def cached(path: Path, make: Any) -> np.ndarray:
    if path.exists():
        return np.load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = make()
    np.save(path, arr)
    return arr


def pct(ms: list[float]) -> dict[str, float]:
    return {
        "p50_ms": round(float(np.percentile(ms, 50)), 2),
        "p95_ms": round(float(np.percentile(ms, 95)), 2),
    }


def main() -> None:
    cfg = load_config()
    oc = cfg.onnx_router
    models = load_models(cfg)
    t_start = time.perf_counter()
    data = load_split_data(cfg)
    df, masks, frames = data.df, data.masks, data.frames
    print("rows used:", data.sizes, flush=True)
    text = {s: df.loc[m, "router_text"] for s, m in masks.items()}
    rows_key = _key(cfg.encoder.name, "".join(df["id"] + df["text_hash"]))
    emb_dir = cfg.path(oc.embeddings_dir)
    held = np.isin(df["split"].to_numpy(), list(SPLITS[1:]))
    held_text = df.loc[held, "router_text"].tolist()

    # ---- 1. torch embeddings of train rows at each routing length (MPS) -------
    train_emb: dict[int, np.ndarray] = {}
    for L in oc.seq_lengths:
        if cfg.encoder.max_seq_length == L:
            train_emb[L] = data.emb[masks["train"]]
            continue
        cfg_l = cfg.model_copy(
            update={"encoder": cfg.encoder.model_copy(update={"max_seq_length": L})}
        )
        train_emb[L] = cached(
            emb_dir / f"torch_train_L{L}_{rows_key}.npy",
            lambda c=cfg_l: encode(c, text["train"].tolist()),
        )

    # ---- 2. ONNX export + held-out embeddings with the serving encoder --------
    paths = export(cfg)
    held_emb: dict[tuple[int, str], np.ndarray] = {}
    for prec in oc.precisions:
        for L in oc.seq_lengths:
            t0 = time.perf_counter()
            enc = OnnxEncoder(cfg, paths[prec], L, oc.bulk_threads)
            held_emb[(L, prec)] = cached(
                emb_dir / f"onnx_{prec}_held_L{L}_{rows_key}.npy",
                lambda e=enc: e.bulk(held_text, oc.bulk_batch_size),
            )
            print(f"held-out embeddings {prec} L={L}: {time.perf_counter() - t0:.0f}s", flush=True)

    # Fidelity at the stored length: ONNX vs the torch embeddings everything else used.
    full_len = cfg.encoder.max_seq_length
    rng = np.random.default_rng(cfg.seed)
    ref = data.emb[held]
    pick = rng.choice(len(ref), size=min(oc.fidelity_samples, len(ref)), replace=False)
    fidelity = {}
    for prec in oc.precisions:
        if (full_len, prec) in held_emb:
            cos = (held_emb[(full_len, prec)][pick] * ref[pick]).sum(axis=1)
            fidelity[prec] = {
                "mean_cos": round(float(cos.mean()), 5),
                "min_cos": round(float(cos.min()), 5),
            }
    print("fidelity vs torch at full length:", fidelity, flush=True)

    # ---- 3. refit the router head per configuration (no torch from here on) -----
    hand = {s: text_features(text[s]) for s in SPLITS}
    held_split = df.loc[held, "split"].to_numpy()
    ys = {}
    for head, tier in HEADS.items():
        y_all = _suffices(tier)(df, cfg)
        ys[head] = {s: y_all[m] for s, m in masks.items()}

    configs: list[tuple[str, int, str]] = [("torch", full_len, "fp32")] + [
        ("onnx", L, prec) for prec in oc.precisions for L in oc.seq_lengths
    ]
    bins = cfg.calibration.ece_bins
    base = baselines(frames, models, cfg)
    base_top = {s: base[s][f"always_{cfg.labels.tiers[-1]}"] for s in HELDOUT}
    results: dict[str, Any] = {}
    fitted: dict[str, dict[str, Any]] = {}
    for backend, L, prec in configs:
        name = f"{backend}/{prec}/L{L}"
        if backend == "torch":
            emb = {s: data.emb[m] for s, m in masks.items()}
        else:
            h_emb = held_emb[(L, prec)]
            emb = {"train": train_emb[L]} | {s: h_emb[held_split == s] for s in SPLITS[1:]}
        r: dict[str, Any] = {"heads": {}}
        probs, fitted[name] = {}, {}
        for head in HEADS:
            st = fit_head(cfg, emb, hand, ys[head])
            probs[head] = st["probs"]
            fitted[name][head] = st["calibrated"]
            r["heads"][head] = classification_report(
                st["probs"]["eval"], ys[head]["eval"], ["no", "yes"], bins
            )
        r["two_step"] = two_step_report(
            probs["small_suffices"], probs["medium_suffices"], frames, models, cfg, base_top
        )
        results[name] = r
        a = [r["heads"][h]["auc"] for h in HEADS]
        print(f"{name:<18} AUC small {a[0]:.4f}  medium {a[1]:.4f}", flush=True)

    # ---- 4. single-request latency, ONNX on one thread ---------------------
    sample = text["eval"].sample(oc.latency_samples, random_state=cfg.seed).tolist()
    for backend, L, prec in configs:
        if backend != "onnx":
            continue
        name = f"onnx/{prec}/L{L}"
        enc = OnnxEncoder(cfg, paths[prec], L, oc.serve_threads)
        enc(sample[:5])  # warm-up
        t_emb, t_all = [], []
        for t in sample:
            t0 = time.perf_counter()
            e = enc([t])
            t1 = time.perf_counter()
            x = router_features(e, text_features(pd.Series([t])))
            for head in HEADS:
                fitted[name][head].predict_proba(x)
            t2 = time.perf_counter()
            t_emb.append((t1 - t0) * 1e3)
            t_all.append((t2 - t0) * 1e3)
        results[name]["latency"] = {"embed": pct(t_emb), "router_total": pct(t_all)}
        results[name]["within_budget"] = (
            results[name]["latency"]["router_total"]["p95_ms"] <= cfg.lgbm.latency_budget_p95_ms
        )

    run_id = f"{oc.run_name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = cfg.path(cfg.output.runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "run_id": run_id,
        "rows_used": data.sizes,
        "fidelity_vs_torch": fidelity,
        "onnx_files": {k: str(p) for k, p in paths.items()},
        "onnx_size_mb": {k: round(p.stat().st_size / 1e6, 1) for k, p in paths.items()},
        "results": results,
        "config": json.loads(cfg.model_dump_json()),
        "total_seconds": round(time.perf_counter() - t_start, 1),
    }
    (run_dir / "report.json").write_text(json.dumps(report, indent=2))

    print(f"\nrun dir: {run_dir}   total {report['total_seconds']}s")
    print(f"onnx sizes (MB): {report['onnx_size_mb']}   fidelity: {fidelity}")
    print(f"budget: router p95 <= {cfg.lgbm.latency_budget_p95_ms} ms\n")
    hdr = f"{'config':<18} {'AUC s':>6} {'AUC m':>6} {'emb p50':>8} {'emb p95':>8} {'all p95':>8}"
    print(hdr)
    for name, r in results.items():
        a = [r["heads"][h]["auc"] for h in HEADS]
        lat = r.get("latency")
        tail = (
            f"{lat['embed']['p50_ms']:>8} {lat['embed']['p95_ms']:>8} "
            f"{lat['router_total']['p95_ms']:>8}"
            if lat
            else f"{'(D-016 reference)':>26}"
        )
        print(f"{name:<18} {a[0]:>6.4f} {a[1]:>6.4f} {tail}")
    print("\ntwo-step targets (knobs on selection, scored on eval):")
    for name, r in results.items():
        t = r["two_step"]["targets"]
        print(f"  {name:<18} 98%: {fmt_target(t.get('98%'))} | 99%: {fmt_target(t.get('99%'))}")


if __name__ == "__main__":
    main()
