"""Route classifiers on the route dataset (training/configs/route_models.yaml).

Stage `compare`: fit every configured algorithm on the balanced train rows, score each on
calibration. Stage `tune`: random search over the winner's space, scored the same way, then
the best configuration is scored ONCE on eval (the only time eval is read).

Selection (user decision 2026-12-06), on calibration:
  routing value  SPROUT prompts routed by the prediction -> that model's stored score and
                 cost; quality Q and cost ratio C vs always-GPT-4o on the same prompts
  winner         highest Q among models with C <= cost_cap; within quality_tie of the
                 best Q, the higher macro-F1 over all routes wins

Run:  python -m training.models.train_route_models compare
      python -m training.models.train_route_models tune [--model NAME]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from training.features.embed import encode, routing_embeddings
from training.features.features import FEATURE_NAMES, text_features
from training.settings import REPO_ROOT, load_config

CONFIG = REPO_ROOT / "training" / "configs" / "route_models.yaml"
MODEL_ROUTES = ["T1", "T2", "70B", "T3"]


# --------------------------------------------------------------------------- data


def _synthetic_embeddings(texts: list[str], cache_dir: Path) -> np.ndarray:
    tcfg = load_config()
    length = tcfg.encoder.routing_max_seq_length
    h = hashlib.sha256(f"{tcfg.encoder.name}|{length}|".encode())
    h.update("\x00".join(texts).encode())
    path = cache_dir / f"route_synth_L{length}_{h.hexdigest()[:16]}.npy"
    if path.exists():
        return np.load(path)
    enc_cfg = tcfg.model_copy(
        update={"encoder": tcfg.encoder.model_copy(update={"max_seq_length": length})}
    )
    emb = encode(enc_cfg, texts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, emb)
    return emb


def load_data(cfg: dict[str, Any]) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_parquet(REPO_ROOT / cfg["dataset"])
    tcfg = load_config()
    base = pd.read_parquet(
        tcfg.path(tcfg.data.labels_path), columns=["id", "text_hash", "router_text", "split"]
    )
    sprout_emb = routing_embeddings(tcfg, base)  # cached; rows aligned with `base`
    pos = {k: i for i, k in enumerate(base["id"])}
    emb = np.zeros((len(df), sprout_emb.shape[1]), dtype=np.float32)
    is_s = (df["origin"] == "sprout").to_numpy()
    emb[is_s] = sprout_emb[[pos[k] for k in df.loc[is_s, "id"]]]
    syn_texts = df.loc[~is_s, "router_text"].tolist()
    emb[~is_s] = _synthetic_embeddings(syn_texts, REPO_ROOT / cfg["synthetic_embeddings_dir"])
    hand = text_features(df["router_text"])
    return df, np.hstack([emb, hand]).astype(np.float32)


# --------------------------------------------------------------------------- models


def _sample_space(space: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in space.items():
        if isinstance(v, list):
            out[k] = v[int(rng.integers(len(v)))]
        elif "log" in v:
            a, b = v["log"]
            out[k] = float(math.exp(rng.uniform(math.log(a), math.log(b))))
        elif "int" in v:
            a, b = v["int"]
            out[k] = int(rng.integers(a, b + 1))
        else:
            raise ValueError(f"bad search space entry {k}: {v}")
    if "hidden_layer_sizes" in out:
        out["hidden_layer_sizes"] = tuple(out["hidden_layer_sizes"])
    return out


def build(spec: dict[str, Any], params: dict[str, Any]) -> Any:
    mod, cls = spec["kind"].rsplit(".", 1)
    klass = getattr(importlib.import_module(mod), cls)
    p = dict(params)
    if "hidden_layer_sizes" in p:
        p["hidden_layer_sizes"] = tuple(p["hidden_layer_sizes"])
    if "base_tree_depth" in spec:
        p["estimator"] = DecisionTreeClassifier(max_depth=spec["base_tree_depth"])
    est = klass(**p)
    return make_pipeline(StandardScaler(), est) if spec.get("scale") else est


# --------------------------------------------------------------------------- metrics


def evaluate(pred: np.ndarray, df: pd.DataFrame, sel: dict[str, Any]) -> dict[str, Any]:
    y = df["route"].to_numpy()
    out: dict[str, Any] = {
        "n": len(df),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "accuracy": float(accuracy_score(y, pred)),
    }
    syn = (df["origin"] == "synthetic").to_numpy()
    out["synthetic_accuracy"] = float((pred[syn] == y[syn]).mean()) if syn.any() else math.nan
    out["sprout_accuracy"] = float((pred[~syn] == y[~syn]).mean())
    out.update(routing_value(pred[~syn], df[~syn], sel))
    rep = classification_report(y, pred, output_dict=True, zero_division=0)
    out["per_route"] = {
        k: {m: round(float(v[m]), 4) for m in ("precision", "recall", "f1-score", "support")}
        for k, v in rep.items()
        if isinstance(v, dict) and k not in ("macro avg", "weighted avg")
    }
    return out


def routing_value(pred: np.ndarray, df: pd.DataFrame, sel: dict[str, Any]) -> dict[str, Any]:
    ok = df[[f"score_{r}" for r in MODEL_ROUTES]].notna().all(axis=1).to_numpy()
    d, p = df[ok], pred[ok]
    q = np.zeros(len(d))
    c = np.zeros(len(d))
    as_tool = sel["tool_routes_answer_with"]
    for i, r in enumerate(p):
        if r == "T0":
            q[i], c[i] = sel["t0_quality"], 0.0
            continue
        m = r if r in MODEL_ROUTES else as_tool
        q[i] = d[f"score_{m}"].iat[i]
        c[i] = d[f"cost_{m}"].iat[i]
    q4o = float(d["score_T3"].mean())
    c4o = float(d["cost_T3"].sum())
    mix = pd.Series(p).value_counts(normalize=True).round(4).to_dict()
    return {
        "routing_n": len(d),
        "quality": float(q.mean()),
        "quality_always_4o": q4o,
        "delta_vs_4o": float(q.mean()) - q4o,
        "cost_ratio": float(c.sum()) / c4o,
        "route_mix_sprout": mix,
    }


def reference_rows(df: pd.DataFrame, sel: dict[str, Any]) -> dict[str, Any]:
    """Fixed policies on the same calibration prompts, for context."""
    s = df[df["origin"] == "sprout"]
    out = {}
    for r in MODEL_ROUTES:
        out[f"always_{r}"] = routing_value(np.array([r] * len(s)), s, sel)
    out["true_labels"] = routing_value(s["route"].to_numpy(), s, sel)
    return {k: {m: v[m] for m in ("quality", "delta_vs_4o", "cost_ratio")} for k, v in out.items()}


def pick_winner(results: dict[str, dict[str, Any]], sel: dict[str, Any]) -> str | None:
    ok = {k: v for k, v in results.items() if v["cost_ratio"] <= sel["cost_cap"]}
    if not ok:
        return None
    best_q = max(v["quality"] for v in ok.values())
    close = {k: v for k, v in ok.items() if v["quality"] >= best_q - sel["quality_tie"]}
    return max(close, key=lambda k: close[k]["macro_f1"])


# --------------------------------------------------------------------------- stages


def _fit_score(
    spec: dict[str, Any],
    params: dict[str, Any],
    x: np.ndarray,
    df: pd.DataFrame,
    tr: np.ndarray,
    ev: np.ndarray,
    le: LabelEncoder,
    sel: dict[str, Any],
) -> tuple[dict[str, Any], Any]:
    model = build(spec, params)
    t0 = time.perf_counter()
    model.fit(x[tr], le.transform(df["route"].to_numpy()[tr]))
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = le.inverse_transform(model.predict(x[ev]))
    pred_ms = (time.perf_counter() - t0) / ev.sum() * 1e3
    t0 = time.perf_counter()
    for i in np.flatnonzero(ev)[:50]:  # single-request latency, as served
        model.predict(x[i : i + 1])
    one_ms = (time.perf_counter() - t0) / 50 * 1e3
    m = evaluate(pred, df[ev], sel)
    m.update(fit_s=round(fit_s, 1), batch_ms_per_row=round(pred_ms, 4), single_ms=round(one_ms, 2))
    m["confusion"] = {
        "labels": list(le.classes_),
        "matrix": confusion_matrix(df["route"].to_numpy()[ev], pred, labels=le.classes_).tolist(),
    }
    return m, model


def _ref_line(k: str, v: dict[str, Any]) -> str:
    q, d, c = v["quality"], v["delta_vs_4o"], v["cost_ratio"]
    return f"  reference {k:14} Q {q:.4f} Δ4o {d:+.4f} cost {c:.3f}x"


def _line(name: str, m: dict[str, Any]) -> str:
    return (
        f"{name:14} Q {m['quality']:.4f} (Δ4o {m['delta_vs_4o']:+.4f}) cost {m['cost_ratio']:.3f}x"
        f"  macroF1 {m['macro_f1']:.4f} acc {m['accuracy']:.4f} syn {m['synthetic_accuracy']:.4f}"
        f"  fit {m['fit_s']:.0f}s single {m['single_ms']:.1f}ms"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["compare", "tune"])
    ap.add_argument("--model", help="tune: which algorithm (default: the compare winner)")
    ap.add_argument("--only", nargs="*", help="compare: subset of models")
    args = ap.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text())
    sel = cfg["selection"]
    df, x = load_data(cfg)
    tr = df[cfg["train_rows"]].to_numpy()
    cal = (df["split"] == "calibration").to_numpy()
    le = LabelEncoder().fit(df["route"])
    print(f"features {x.shape[1]} ({len(FEATURE_NAMES)} hand) · train {tr.sum()} · cal {cal.sum()}")
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = REPO_ROOT / "runs" / f"route-models-{args.stage}-{ts}"
    out_dir.mkdir(parents=True)
    refs = reference_rows(df[cal], sel)
    for k, v in refs.items():
        print(_ref_line(k, v))

    if args.stage == "compare":
        results: dict[str, dict[str, Any]] = {}
        for name, spec in cfg["models"].items():
            if args.only and name not in args.only:
                continue
            m, _ = _fit_score(spec, spec["params"], x, df, tr, cal, le, sel)
            results[name] = m
            print(_line(name, m), flush=True)
            (out_dir / "results.json").write_text(
                json.dumps({"references": refs, "models": results}, indent=1)
            )
        winner = pick_winner(results, sel)
        print(f"winner: {winner}")
        (out_dir / "results.json").write_text(
            json.dumps({"references": refs, "models": results, "winner": winner}, indent=1)
        )
        print(out_dir)
        return

    name = args.model
    if not name:
        latest = sorted((REPO_ROOT / "runs").glob("route-models-compare-*/results.json"))[-1]
        name = json.loads(latest.read_text())["winner"]
    spec = cfg["models"][name]
    rng = np.random.default_rng(cfg["seed"])
    trials: list[dict[str, Any]] = []
    base = dict(spec["params"])
    cands = [base] + [
        {**base, **_sample_space(cfg["tuning"]["spaces"][name], rng)}
        for _ in range(cfg["tuning"]["n_trials"])
    ]
    for i, params in enumerate(cands):
        m, _ = _fit_score(spec, params, x, df, tr, cal, le, sel)
        m["params"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()}
        trials.append(m)
        print(_line(f"{name}#{i:02d}", m), flush=True)
        (out_dir / "trials.json").write_text(json.dumps(trials, indent=1, default=str))
    best_i = pick_winner({str(i): t for i, t in enumerate(trials)}, sel)
    if best_i is None:
        print("no trial met the cost cap")
        return
    best = trials[int(best_i)]
    print(f"best trial #{best_i}: {best['params']}")
    ev = (df["split"] == "eval").to_numpy()
    final, model = _fit_score(spec, best["params"], x, df, tr, ev, le, sel)
    eval_refs = reference_rows(df[ev], sel)
    print("EVAL (touched once):")
    for k, v in eval_refs.items():
        print(_ref_line(k, v))
    print(_line(f"{name}-best", final))
    (out_dir / "result.json").write_text(
        json.dumps(
            {
                "model": name,
                "best_trial": int(best_i),
                "params": best["params"],
                "calibration": best,
                "eval": final,
                "eval_references": eval_refs,
            },
            indent=1,
            default=str,
        )
    )
    import joblib

    joblib.dump(
        {"model": model, "labels": list(le.classes_), "params": best["params"]},
        out_dir / "model.joblib",
    )
    print(out_dir)


if __name__ == "__main__":
    main()
