"""How high can router AUC go on SPROUT labels? A ceiling from the other models' outcomes.

A head's label is one attempt by one model, judged once (`score >= sufficient_score`).
Part of that outcome is luck no router can see before generation. To measure how much
is predictable, predict the tier model's pass/fail from the outcomes of the OTHER 13
SPROUT models on the same prompt (the tier model itself excluded):

  others_logreg   logistic regression on the 13 pass/fail outcomes, fit on train
  others_frac     share of the 13 that passed (no fitting)
  best_single     the single other model whose outcome ranks best (chosen on selection)

These know the prompt's real difficulty for 13 models, which a prompt-only router never
does, so they are a practical ceiling (not a proof). The current router (the
`live_check.router_run` artifact) is scored on the same rows for comparison. All AUCs
carry a bootstrap 95 % interval.

Run:  python -m training.experiments.ceiling
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from training.models.router import LgbmRouter
from training.models.train_lgbm import HEADS, load_router_data
from training.settings import TrainConfig, load_config, load_models

_META = {"key", "dataset", "dataset_level", "dataset_idx", "prompt", "golden_answer"}


def all_model_scores(cfg: TrainConfig) -> pd.DataFrame:
    """Every SPROUT model's judge score per prompt key (score fields only, no responses)."""
    cache = cfg.path(cfg.data.cache_dir)
    parts = []
    for f in sorted(cache.glob("*.parquet")):
        names = [n for n in pq.ParquetFile(f).schema_arrow.names if n not in _META]
        tb = pq.read_table(f, columns=["key"] + [f"{n}.score" for n in names])
        df = tb.to_pandas()
        df.columns = ["id", *names]  # nested reads all come back named "score"
        parts.append(df)
    return pd.concat(parts, ignore_index=True).drop_duplicates("id").set_index("id")


def auc_ci(y: np.ndarray, p: np.ndarray, n: int, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    point = roc_auc_score(y, p)
    boots = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        boots.append(roc_auc_score(y[i], p[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"auc": round(float(point), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def main() -> None:
    cfg = load_config()
    models = load_models(cfg)
    t_start = time.perf_counter()
    thr = cfg.labels.sufficient_score
    seed, n_boot = cfg.seed, cfg.ceiling.bootstrap_resamples

    rd = load_router_data(cfg)
    df, masks = rd.split.df, rd.split.masks
    scores = all_model_scores(cfg).reindex(df["id"])
    if scores.isna().all(axis=1).any():
        missing = int(scores.isna().all(axis=1).sum())
        raise ValueError(f"{missing} prompts missing from the raw SPROUT files")
    passed = (scores.fillna(0.0) >= thr).astype(int)

    router = LgbmRouter(cfg, cfg.live_check.router_run)
    router_p = {s: router.probs(rd.text[s], rd.emb[s]) for s in cfg.ceiling.score_on}

    report: dict[str, Any] = {
        "rows_used": rd.split.sizes,
        "router_run": cfg.live_check.router_run,
        "heads": {},
    }
    for head, tier in HEADS.items():
        own = models.tier_role(tier).sprout_column
        others = [c for c in passed.columns if c != own]
        y_all = passed[own].to_numpy()
        x_all = passed[others].to_numpy()
        y = {s: y_all[m] for s, m in masks.items()}
        x = {s: x_all[m] for s, m in masks.items()}

        lr = LogisticRegression(max_iter=2000).fit(x["train"], y["train"])
        # Best single other model: chosen on selection, then scored everywhere.
        single = {
            c: roc_auc_score(y["selection"], x["selection"][:, j]) for j, c in enumerate(others)
        }
        best = max(single, key=single.__getitem__)
        jb = others.index(best)

        h: dict[str, Any] = {"own_model": own, "other_models": len(others), "best_single": best}
        for s in cfg.ceiling.score_on:
            h[s] = {
                "base_rate": round(float(y[s].mean()), 4),
                "others_logreg": auc_ci(y[s], lr.predict_proba(x[s])[:, 1], n_boot, seed),
                "others_frac": auc_ci(y[s], x[s].mean(axis=1), n_boot, seed),
                "best_single": auc_ci(y[s], x[s][:, jb].astype(float), n_boot, seed),
                "router": auc_ci(y[s], router_p[s][head][:, 1], n_boot, seed),
            }
        report["heads"][head] = h

    run_id = f"{cfg.ceiling.run_name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = cfg.path(cfg.output.runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    report["run_id"] = run_id
    report["total_seconds"] = round(time.perf_counter() - t_start, 1)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2))

    print(f"run dir: {run_dir}   total {report['total_seconds']}s\n")
    for head, h in report["heads"].items():
        print(f"{head}  (own model {h['own_model']}; best single other: {h['best_single']})")
        for s in cfg.ceiling.score_on:
            r = h[s]
            print(f"  {s:<9} base rate {r['base_rate']:.3f}")
            for k in ("others_logreg", "others_frac", "best_single", "router"):
                print(f"    {k:<14} AUC {r[k]['auc']:.4f}  95% CI {r[k]['ci95']}")


if __name__ == "__main__":
    main()
