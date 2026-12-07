"""Choose how many seeds each router head averages (D-020), without touching eval.

For each head, fit max(`lgbm_tune.seed_counts`) LightGBMs with the head's tuned
params and seeds seed, seed+1, ... Each ensemble size K uses the first K of them.
Rank K by raw AUC on the `lgbm_tune.select_on` splits, and take the smallest K
within `seed_auc_tolerance` of the best: every member adds inference time.
Eval is scored for K = 1 and the chosen K only.

Run:  python -m training.experiments.tune_seeds
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from training.models.train_lgbm import (
    HEADS,
    SeedEnsemble,
    fit_ensemble,
    load_router_data,
    pct,
)
from training.settings import load_config


def main() -> None:
    cfg = load_config()
    tc = cfg.lgbm_tune
    t_start = time.perf_counter()
    rd = load_router_data(cfg)
    print("rows used:", rd.split.sizes, flush=True)
    x = {s: rd.x(s) for s in rd.emb}
    x_sel = np.vstack([x[s] for s in tc.select_on])
    n_max = max(tc.seed_counts)
    report: dict[str, Any] = {"rows_used": rd.split.sizes, "select_on": tc.select_on, "heads": {}}

    def auc(model: SeedEnsemble, y: np.ndarray, xx: np.ndarray) -> float:
        return round(float(roc_auc_score(y, model.predict_proba(xx)[:, 1])), 4)

    # Single-row inference time per ensemble size (raw heads only; calibration adds ~0).
    one_rows = x["eval"][: cfg.lgbm.latency_samples]

    for head in HEADS:
        y = rd.labels(cfg, head)
        y_sel = np.concatenate([y[s] for s in tc.select_on])
        t0 = time.perf_counter()
        full = fit_ensemble(cfg, x["train"], y["train"], head, n_seeds=n_max)
        print(f"\n{head}: {n_max} members in {time.perf_counter() - t0:.0f}s", flush=True)
        print(f"  best iterations: {full.best_iterations()}")
        rows = []
        for k in tc.seed_counts:
            ens = SeedEnsemble(full.members[:k])
            ms = []
            for r in one_rows:
                t1 = time.perf_counter()
                ens.predict_proba(r[None, :])
                ms.append((time.perf_counter() - t1) * 1e3)
            rows.append(
                {
                    "n_seeds": k,
                    "auc_train": auc(ens, y["train"], x["train"]),
                    "auc_select": auc(ens, y_sel, x_sel),
                    "head_latency": pct(ms),
                }
            )
            r = rows[-1]
            print(
                f"  K={k:>2}  train {r['auc_train']:.4f}  select {r['auc_select']:.4f}  "
                f"one-row p50 {r['head_latency']['p50_ms']} ms  "
                f"p95 {r['head_latency']['p95_ms']} ms",
                flush=True,
            )
        top = max(r["auc_select"] for r in rows)
        chosen = min(
            (r for r in rows if r["auc_select"] >= top - tc.seed_auc_tolerance),
            key=lambda r: r["n_seeds"],
        )
        finals = {
            k: {
                "auc_train": auc(SeedEnsemble(full.members[:k]), y["train"], x["train"]),
                "auc_eval": auc(SeedEnsemble(full.members[:k]), y["eval"], x["eval"]),
            }
            for k in sorted({1, chosen["n_seeds"]})
        }
        report["heads"][head] = {
            "best_iterations": full.best_iterations(),
            "sizes": rows,
            "chosen": chosen["n_seeds"],
            "final": finals,
        }

    run_id = f"{tc.run_name}-seeds-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = cfg.path(cfg.output.runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    report["run_id"] = run_id
    report["config"] = json.loads(cfg.model_dump_json())
    report["total_seconds"] = round(time.perf_counter() - t_start, 1)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2))

    print(f"\nrun dir: {run_dir}   total {report['total_seconds']}s")
    for head, h in report["heads"].items():
        print(f"{head}: chosen K = {h['chosen']}")
        for k, f in h["final"].items():
            print(f"  K={k:>2}  train {f['auc_train']:.4f}  eval {f['auc_eval']:.4f}")
    k_all = max(h["chosen"] for h in report["heads"].values())
    print(f"\nlgbm.n_seeds to apply: {k_all}")


if __name__ == "__main__":
    main()
