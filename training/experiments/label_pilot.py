"""Label pilot: do SPROUT's labels transfer to OUR models and OUR judge? (docs/13 §13)

Before paying to label new prompts, label prompts SPROUT already labelled and compare.
For `label_pilot.n_prompts` prompts from `label_pilot.splits` (held out from router
training, never eval), stratified by source:

  1. each tier in `label_pilot.tiers` answers on OpenRouter, with token logprobs
  2. the live_check judge grades each answer against SPROUT's reference answer
  3. we compare our pass/fail with SPROUT's for the same model + prompt

Report, per tier and per source:
  - agreement and Cohen's kappa with SPROUT's labels, and both pass rates
  - router AUC (the `live_check.router_run` artifact) on OUR labels vs SPROUT's
  - AUC of the answer's mean / min token logprob for our label (signal check for D-023)
  - logprob coverage, failures, real billed spend

Every response is cached (`label_pilot.cache_dir`), so a rerun never pays twice. Our
answers and logprobs land in the run's results.jsonl for later training.

Run:
  python -m training.experiments.label_pilot --dry-run     # sample + cost estimate, no API calls
  python -m training.experiments.label_pilot --limit 10    # paid smoke test
  python -m training.experiments.label_pilot               # full pilot
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from training.experiments.live_check import JUDGE_PROMPT, Cache, api_key, call, judge_score
from training.models.router import LgbmRouter
from training.models.train_lgbm import HEADS, load_router_data
from training.settings import ModelsConfig, TrainConfig, load_config, load_models

MIN_AUC_ROWS = 30


# ---------------------------------------------------------------- sampling


def stratified_sample(df: pd.DataFrame, n: int, min_per: int, seed: int) -> pd.DataFrame:
    """At least `min_per` rows per source (if available); the rest proportional to size."""
    sizes = df["source"].value_counts()
    floor = sizes.clip(upper=min_per)
    rest = max(n - int(floor.sum()), 0)
    spare = sizes - floor
    extra = np.floor(spare / max(int(spare.sum()), 1) * rest).astype(int)
    # Hand rounding leftovers to the largest sources.
    short = n - int(floor.sum()) - int(extra.sum())
    for s in spare.sort_values(ascending=False).index[: max(short, 0)]:
        extra[s] += 1
    quota = (floor + extra).clip(upper=sizes)
    parts = [
        df[df["source"] == s].sample(n=int(q), random_state=seed) for s, q in quota.items() if q
    ]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def golden_answers(cfg: TrainConfig) -> pd.Series:
    files = sorted(cfg.path(cfg.data.cache_dir).glob("*.parquet"))
    gold = pq.read_table(files, columns=["key", "golden_answer"]).to_pandas()
    return gold.drop_duplicates("key").set_index("key")["golden_answer"]


def estimate_cost(cfg: TrainConfig, models: ModelsConfig, rows: pd.DataFrame) -> dict[str, float]:
    """Answers from SPROUT's token counts; judge from prompt + reference + answer length."""
    pc = cfg.label_pilot
    judge_base = (
        len(JUDGE_PROMPT.read_text()) + rows["prompt"].str.len() + rows["golden_answer"].str.len()
    )
    answers = judge = 0.0
    for t in pc.tiers:
        r = models.tier_role(t)
        answers += float(
            (
                rows[f"in_tok_{t}"] * r.price_in_per_mtok
                + rows[f"out_tok_{t}"] * r.price_out_per_mtok
            ).sum()
        )
        judge_in = judge_base / pc.chars_per_token_est + rows[f"out_tok_{t}"]
        judge += float(
            (
                judge_in * pc.judge_price_in_per_mtok
                + pc.judge_out_tokens_est * pc.judge_price_out_per_mtok
            ).sum()
        )
    return {"answers_usd": round(answers / 1e6, 3), "judge_usd": round(judge / 1e6, 3)}


# ---------------------------------------------------------------- API


async def collect(cfg: TrainConfig, models: ModelsConfig, rows: pd.DataFrame) -> pd.DataFrame:
    pc, lc = cfg.label_pilot, cfg.live_check
    key = api_key(cfg)
    cache = Cache(cfg.path(pc.cache_dir) / "responses.jsonl")
    template = JUDGE_PROMPT.read_text()
    sem = asyncio.Semaphore(pc.concurrency)
    res = rows[["id", "source", "split"]].copy()

    def answer_body(t: str, prompt: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": models.tier_role(t).model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": lc.answer_max_tokens,
            "temperature": 0,
            "usage": {"include": True},
        }
        if models.tier_role(t).logprobs:
            body["logprobs"] = True
            if pc.require_logprobs:
                body["provider"] = {"require_parameters": True}
        return body

    async with httpx.AsyncClient() as client:
        jobs = {
            (i, t): call(client, sem, cache, cfg, key, answer_body(t, p))
            for i, p in enumerate(rows["prompt"])
            for t in pc.tiers
        }
        print(f"answering: {len(jobs)} calls ({len(rows)} prompts x {len(pc.tiers)} tiers)")
        answers = dict(zip(jobs, await asyncio.gather(*jobs.values()), strict=True))
        if not any(a["ok"] for a in answers.values()):
            first = next(iter(answers.values()))["error"]
            raise SystemExit(f"Every answer call failed. First error: {first}")

        jjobs = {
            (i, t): call(
                client,
                sem,
                cache,
                cfg,
                key,
                {
                    "model": lc.judge_model,
                    "messages": [
                        {
                            "role": "user",
                            "content": template.replace("{question}", rows.at[i, "prompt"])
                            .replace("{reference}", rows.at[i, "golden_answer"])
                            .replace("{answer}", a.get("text", "")),
                        }
                    ],
                    "max_tokens": lc.judge_max_tokens,
                    "temperature": 0,
                    "usage": {"include": True},
                },
            )
            for (i, t), a in answers.items()
            if a["ok"]
        }
        print(f"judging:   {len(jjobs)} calls with {lc.judge_model}")
        judged = dict(zip(jjobs, await asyncio.gather(*jjobs.values()), strict=True))

    for t in pc.tiers:
        r = models.tier_role(t)
        a = [answers[(i, t)] for i in range(len(rows))]
        j = [judged.get((i, t), {}) for i in range(len(rows))]
        res[f"ok_{t}"] = [x["ok"] for x in a]
        res[f"error_{t}"] = [x.get("error") for x in a]
        res[f"served_{t}"] = [x.get("served_model") for x in a]
        res[f"latency_{t}"] = [x.get("latency_ms", np.nan) for x in a]
        res[f"out_tok_{t}"] = [x.get("completion_tokens", 0) for x in a]
        res[f"cost_{t}"] = [
            x["cost_usd"]
            if x.get("cost_usd") is not None
            else (
                x.get("prompt_tokens", 0) * r.price_in_per_mtok
                + x.get("completion_tokens", 0) * r.price_out_per_mtok
            )
            / 1e6
            for x in a
        ]
        res[f"answer_{t}"] = [x.get("text", "") for x in a]
        res[f"logprobs_{t}"] = [x.get("logprobs") for x in a]
        res[f"judge_{t}"] = [judge_score(x["text"]) if x.get("ok") else None for x in j]
        res[f"judge_cost_{t}"] = [x.get("cost_usd") or 0.0 for x in j]
        res[f"sprout_{t}"] = rows[f"score_{t}"].to_numpy()
    return res


# ---------------------------------------------------------------- scoring


def _auc(y: np.ndarray, p: np.ndarray) -> float | None:
    ok = ~np.isnan(p)
    y, p = y[ok], p[ok]
    if len(y) < MIN_AUC_ROWS or y.min() == y.max():
        return None
    return round(float(roc_auc_score(y, p)), 4)


def agreement(ours: pd.Series, theirs: pd.Series) -> dict[str, Any]:
    defined = len(ours) > 0 and len(set(ours) | set(theirs)) > 1
    return {
        "n": len(ours),
        "agree": round(float((ours == theirs).mean()), 3) if len(ours) else None,
        "cohen_kappa": round(float(cohen_kappa_score(ours, theirs)), 3) if defined else None,
        "our_pass_rate": round(float(ours.mean()), 3) if len(ours) else None,
        "sprout_pass_rate": round(float(theirs.mean()), 3) if len(ours) else None,
    }


def score(cfg: TrainConfig, res: pd.DataFrame, router_p: dict[str, np.ndarray]) -> dict[str, Any]:
    thr = cfg.labels.sufficient_score
    tier_head = {t: h for h, t in HEADS.items()}
    out: dict[str, Any] = {}
    for t in cfg.label_pilot.tiers:
        judged = res[f"judge_{t}"].notna()
        r = res[judged]
        ours = r[f"judge_{t}"] >= thr
        theirs = r[f"sprout_{t}"].fillna(0.0) >= thr
        lp = r[f"logprobs_{t}"]
        mean_lp = np.array([np.mean(x) if x else np.nan for x in lp])
        min_lp = np.array([np.min(x) if x else np.nan for x in lp])
        o: dict[str, Any] = {
            "overall": agreement(ours, theirs),
            "by_source": {
                s: agreement(ours[r["source"] == s], theirs[r["source"] == s])
                for s in sorted(r["source"].unique())
            },
            "logprob_coverage": round(float(np.mean([bool(x) for x in lp])), 3),
            "logprob_auc_our_label": {
                "mean_logprob": _auc(ours.to_numpy().astype(int), mean_lp),
                "min_logprob": _auc(ours.to_numpy().astype(int), min_lp),
            },
        }
        head = tier_head.get(t)
        if head in router_p:
            p = router_p[head][judged.to_numpy()]
            o["router_auc"] = {
                "head": head,
                "on_our_labels": _auc(ours.to_numpy().astype(int), p),
                "on_sprout_labels": _auc(theirs.to_numpy().astype(int), p),
            }
        out[t] = o
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="sample + cost estimate only")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N sampled prompts")
    args = ap.parse_args()

    cfg = load_config()
    models = load_models(cfg)
    pc = cfg.label_pilot

    rd = load_router_data(cfg)
    df = rd.split.df
    pool_mask = df["split"].isin(pc.splits).to_numpy()
    pool = df[pool_mask].reset_index(drop=True)
    rows = stratified_sample(pool, pc.n_prompts, pc.min_per_source, pc.seed)
    if args.limit:
        rows = rows.head(args.limit)
    rows["golden_answer"] = rows["id"].map(golden_answers(cfg))
    if rows["golden_answer"].isna().any():
        raise RuntimeError(f"{int(rows['golden_answer'].isna().sum())} prompts lack a reference")

    est = estimate_cost(cfg, models, rows)
    total = est["answers_usd"] + est["judge_usd"]
    print(f"prompts: {len(rows)} from {pc.splits}")
    print(f"sources: {rows['source'].value_counts().to_dict()}")
    print(
        f"estimated spend: answers ${est['answers_usd']:.2f} + judge ${est['judge_usd']:.2f}"
        f" = ${total:.2f}  (cap ${pc.max_usd:.2f})"
    )
    if total > pc.max_usd:
        raise SystemExit("Estimated spend is above label_pilot.max_usd; not running.")
    if args.dry_run:
        return

    # Router probabilities on the same rows (it never trained on these splits).
    router = LgbmRouter(cfg, cfg.live_check.router_run)
    pos = pd.Index(df["id"]).get_indexer(rows["id"])
    emb_all = np.zeros((len(df), rd.emb["train"].shape[1]), dtype=np.float32)
    for s, m in rd.split.masks.items():
        emb_all[m] = rd.emb[s]
    router_p = router.probs(rows["router_text"], emb_all[pos])

    res = asyncio.run(collect(cfg, models, rows))
    report: dict[str, Any] = {
        "n_prompts": len(res),
        "splits": pc.splits,
        "judge_model": cfg.live_check.judge_model,
        "tier_models": {t: models.tier_role(t).model for t in pc.tiers},
        "router_run": cfg.live_check.router_run,
        "sources": res["source"].value_counts().to_dict(),
        "estimate": est,
        "spend": {
            "answers_usd": round(float(sum(res[f"cost_{t}"].sum() for t in pc.tiers)), 4),
            "judge_usd": round(float(sum(res[f"judge_cost_{t}"].sum() for t in pc.tiers)), 4),
        },
        "failed_calls": {t: int((~res[f"ok_{t}"]).sum()) for t in pc.tiers},
        "unjudged": {t: int(res[f"judge_{t}"].isna().sum()) for t in pc.tiers},
        "served_models": {t: res[f"served_{t}"].value_counts().to_dict() for t in pc.tiers},
        "tiers": score(cfg, res, router_p),
    }

    run_id = f"{pc.run_name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = cfg.path(cfg.output.runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    report["run_id"] = run_id
    (run_dir / "report.json").write_text(json.dumps(report, indent=2))
    res.to_json(run_dir / "results.jsonl", orient="records", lines=True)

    print(f"\nrun dir: {run_dir}")
    print(f"failed: {report['failed_calls']}   unjudged: {report['unjudged']}")
    sp = report["spend"]
    print(f"actual spend: answers ${sp['answers_usd']:.3f}, judge ${sp['judge_usd']:.3f}")
    for t, o in report["tiers"].items():
        a = o["overall"]
        print(
            f"\n{t}: agree {a['agree']:.1%}  kappa {a['cohen_kappa']}  pass rate ours "
            f"{a['our_pass_rate']:.1%} vs SPROUT {a['sprout_pass_rate']:.1%}  (n={a['n']})"
        )
        for s, b in o["by_source"].items():
            print(
                f"    {s:<22} agree {b['agree']:.1%}  kappa {b['cohen_kappa']}  "
                f"ours {b['our_pass_rate']:.1%} / SPROUT {b['sprout_pass_rate']:.1%}  n={b['n']}"
            )
        print(f"  logprob coverage {o['logprob_coverage']:.1%}  AUC {o['logprob_auc_our_label']}")
        if "router_auc" in o:
            print(f"  router AUC {o['router_auc']}")


if __name__ == "__main__":
    main()
