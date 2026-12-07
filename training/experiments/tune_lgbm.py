"""Tune the router's LightGBM regularisation per head, without touching eval.

For each head and each point of `lgbm_tune.grid` (merged over `lgbm:` values):
fit on train with early stopping on a train slice, then rank by raw (uncalibrated)
AUC on the `lgbm_tune.select_on` splits. Ranking is what AUC measures and what
isotonic calibration preserves, so the raw score is the right thing to compare.

Eval is scored for two configs per head only: the current one and the winner.
The winner goes into `lgbm.head_params`; train_lgbm then rebuilds the artifact.

Run:  python -m training.experiments.tune_lgbm
"""

from __future__ import annotations

import itertools
import json
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from training.models.train_lgbm import HEADS, fit_lgbm, lgbm_params, load_router_data
from training.settings import load_config


def main() -> None:
    cfg = load_config()
    tc = cfg.lgbm_tune
    t_start = time.perf_counter()
    rd = load_router_data(cfg)
    print("rows used:", rd.split.sizes, flush=True)
    x = {s: rd.x(s) for s in rd.emb}
    x_sel = np.vstack([x[s] for s in tc.select_on])

    keys = list(tc.grid)
    grid = [dict(zip(keys, vals, strict=True)) for vals in itertools.product(*tc.grid.values())]
    report: dict[str, Any] = {"rows_used": rd.split.sizes, "select_on": tc.select_on, "heads": {}}

    def score(model: Any, y: dict[str, np.ndarray], y_sel: np.ndarray, splits: list[str]) -> dict:
        out = {"select": roc_auc_score(y_sel, model.predict_proba(x_sel)[:, 1])}
        out |= {s: roc_auc_score(y[s], model.predict_proba(x[s])[:, 1]) for s in splits}
        return {k: round(float(v), 4) for k, v in out.items()}

    for head in HEADS:
        y = rd.labels(cfg, head)
        y_sel = np.concatenate([y[s] for s in tc.select_on])
        current = lgbm_params(cfg, head)
        rows = []
        print(f"\n{head}: {len(grid)} configs", flush=True)
        for i, g in enumerate(grid, 1):
            t0 = time.perf_counter()
            m = fit_lgbm(cfg, x["train"], y["train"], head, g)
            a = score(m, y, y_sel, ["train"])
            rows.append(
                {
                    "params": g,
                    "best_iteration": int(m.best_iteration_),
                    "auc_train": a["train"],
                    "auc_select": a["select"],
                    "gap": round(a["train"] - a["select"], 4),
                    "seconds": round(time.perf_counter() - t0, 1),
                }
            )
            r = rows[-1]
            print(
                f"  [{i:>2}/{len(grid)}] {g}  iters {r['best_iteration']:>4}  "
                f"train {r['auc_train']:.4f}  select {r['auc_select']:.4f}  gap {r['gap']:.3f}",
                flush=True,
            )
        best = max(rows, key=lambda r: r["auc_select"])

        # Eval: only the current config and the winner, for the record.
        finals = {}
        for name, params in (("current", current), ("tuned", {**current, **best["params"]})):
            m = fit_lgbm(cfg, x["train"], y["train"], head, params)
            finals[name] = {
                "params": params,
                "best_iteration": int(m.best_iteration_),
                **{f"auc_{k}": v for k, v in score(m, y, y_sel, ["train", "eval"]).items()},
            }
        report["heads"][head] = {"grid": rows, "best": best, "final": finals}

    run_id = f"{tc.run_name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = cfg.path(cfg.output.runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    report["run_id"] = run_id
    report["config"] = json.loads(cfg.model_dump_json())
    report["total_seconds"] = round(time.perf_counter() - t_start, 1)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2))

    print(f"\nrun dir: {run_dir}   total {report['total_seconds']}s")
    cols = ("iters", "train", "select", "eval", "gap")
    print(f"\n{'head':<16} {'config':<8} " + " ".join(f"{c:>7}" for c in cols))
    for head, h in report["heads"].items():
        for name, f in h["final"].items():
            gap = f["auc_train"] - f["auc_eval"]
            print(
                f"{head:<16} {name:<8} {f['best_iteration']:>5} {f['auc_train']:>7.4f} "
                f"{f['auc_select']:>7.4f} {f['auc_eval']:>7.4f} {gap:>6.3f}"
            )
    print("\nlgbm.head_params to apply:")
    for head, h in report["heads"].items():
        print(f"  {head}: {h['best']['params']}")


if __name__ == "__main__":
    main()
