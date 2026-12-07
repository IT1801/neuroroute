"""Live check: real eval prompts -> real models on OpenRouter -> independent judge.

For each sampled held-out prompt:
  1. our trained router (two-step, knobs chosen on the selection split) picks a tier
  2. every tier model answers (so router, always-X and oracle share the same answers)
  3. a judge from a third model family grades each answer against the reference

Reports accuracy, real billed cost and real latency per policy, and how often our
judge agrees with SPROUT's judge on the same model + prompt (label-transfer check).

Every response is cached under `live_check.cache_dir`, so a rerun never pays twice.
Diagnostic only (D-012): the benchmark harness is the submission number.

Run:
  python -m training.experiments.live_check --dry-run      # router + cost estimate, no API calls
  python -m training.experiments.live_check --limit 5      # paid pilot on 5 prompts
  python -m training.experiments.live_check                # full run
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import cohen_kappa_score

from training.models.router import LgbmRouter
from training.models.train_tier import load_split_data
from training.settings import REPO_ROOT, ModelsConfig, TrainConfig, load_config, load_models

JUDGE_PROMPT = REPO_ROOT / "training" / "configs" / "judge_prompt.md"
_SCORE_RE = re.compile(r'"correctness_score"\s*:\s*([0-9.]+)')
_RETRY_STATUS = {408, 429, 500, 502, 503, 504}


# ---------------------------------------------------------------- setup


def api_key(cfg: TrainConfig) -> str:
    names = cfg.live_check.api_key_env
    for n in names:
        if os.environ.get(n):
            return os.environ[n].strip()
    env = REPO_ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() in names and v.strip():
                return v.strip().strip("'\"")
    raise SystemExit(f"No OpenRouter API key. Set one of {names} in the environment or in {env}.")


def sample_prompts(cfg: TrainConfig, limit: int | None) -> pd.DataFrame:
    lc = cfg.live_check
    ev = load_split_data(cfg).ev
    rows = ev.sample(n=min(lc.n_prompts, len(ev)), random_state=lc.seed)
    if limit:
        rows = rows.head(limit)
    files = sorted(cfg.path(cfg.data.cache_dir).glob("test-*.parquet"))
    gold = pq.read_table(files, columns=["key", "golden_answer"]).to_pandas()
    rows = rows.merge(gold.rename(columns={"key": "id"}), on="id", how="left")
    if rows["golden_answer"].isna().any():
        raise RuntimeError("some sampled prompts have no reference answer")
    return rows.reset_index(drop=True)


def route(cfg: TrainConfig, rows: pd.DataFrame) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
    """Two-step LightGBM router from the saved artifact; per-prompt routing latency in ms."""
    lc = cfg.live_check
    router = LgbmRouter(cfg, lc.router_run, target=lc.router_target)
    router.route_one(rows["router_text"].iloc[0])  # warm-up (loads the encoder)
    choice, ms = np.zeros(len(rows), dtype=int), np.zeros(len(rows))
    for i, text in enumerate(rows["router_text"]):
        choice[i], ms[i] = router.route_one(text)
    return choice, {"knob": router.knob, "selection_target": lc.router_target}, ms


def estimate_cost(rows: pd.DataFrame, models: ModelsConfig, tiers: list[str]) -> float:
    """Expected answer cost from SPROUT's own token counts for these prompts."""
    total = 0.0
    for t in tiers:
        r = models.tier_role(t)
        total += (
            float(
                (
                    rows[f"in_tok_{t}"] * r.price_in_per_mtok
                    + rows[f"out_tok_{t}"] * r.price_out_per_mtok
                ).sum()
            )
            / 1e6
        )
    return total


# ---------------------------------------------------------------- API + cache


class Cache:
    """Append-only JSONL of every API response, keyed by request content."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.items: dict[str, dict[str, Any]] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                rec = json.loads(line)
                if rec.get("ok"):
                    self.items[rec["key"]] = rec

    @staticmethod
    def key(body: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    def put(self, rec: dict[str, Any]) -> None:
        if rec.get("ok"):
            self.items[rec["key"]] = rec
        with self.path.open("a") as f:
            f.write(json.dumps(rec) + "\n")


async def call(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    cache: Cache,
    cfg: TrainConfig,
    key: str,
    body: dict[str, Any],
) -> dict[str, Any]:
    """One chat completion with timeout, bounded retries, and caching. Never raises."""
    lc = cfg.live_check
    ck = Cache.key(body)
    if ck in cache.items:
        return {**cache.items[ck], "cached": True}
    rec: dict[str, Any] = {"key": ck, "model": body["model"], "ok": False}
    async with sem:
        for attempt in range(lc.max_retries + 1):
            t0 = time.perf_counter()
            try:
                r = await client.post(
                    lc.base_url,
                    json=body,
                    headers={"Authorization": f"Bearer {key}", "X-Title": "NeuroRoute"},
                    timeout=lc.timeout_s,
                )
                rec["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                data = r.json()
                if r.status_code == 200 and "choices" in data:
                    usage = data.get("usage") or {}
                    lp = (data["choices"][0].get("logprobs") or {}).get("content")
                    if lp:
                        rec["logprobs"] = [round(float(t["logprob"]), 4) for t in lp]
                    rec.update(
                        ok=True,
                        text=data["choices"][0]["message"].get("content") or "",
                        served_model=data.get("model"),
                        prompt_tokens=usage.get("prompt_tokens", 0),
                        completion_tokens=usage.get("completion_tokens", 0),
                        cost_usd=usage.get("cost"),
                        error=None,
                    )
                    break
                rec["error"] = f"HTTP {r.status_code}: {json.dumps(data)[:300]}"
                if r.status_code not in _RETRY_STATUS:
                    break
            except (httpx.TimeoutException, httpx.TransportError, ValueError) as e:
                rec["error"] = f"{type(e).__name__}: {e}"
            await asyncio.sleep((2**attempt) + random.random())  # noqa: S311 - jitter
    cache.put(rec)
    return rec


def judge_score(text: str) -> float | None:
    try:
        return float(json.loads(text.strip().strip("`").removeprefix("json"))["correctness_score"])
    except (ValueError, KeyError, TypeError):
        m = _SCORE_RE.search(text)
        return float(m.group(1)) if m else None


# ---------------------------------------------------------------- scoring


def policy_metrics(
    choice: np.ndarray,
    res: pd.DataFrame,
    tiers: list[str],
    thr: float,
    router_ms: np.ndarray | None,
) -> dict[str, Any]:
    idx = np.arange(len(choice))
    score = np.stack([res[f"judge_{t}"].fillna(0.0).to_numpy() for t in tiers], 1)[idx, choice]
    cost = np.stack([res[f"cost_{t}"].to_numpy() for t in tiers], 1)[idx, choice]
    lat = np.stack([res[f"latency_{t}"].to_numpy() for t in tiers], 1)[idx, choice]
    if router_ms is not None:
        lat = lat + router_ms
    return {
        "accuracy": round(float((score >= thr).mean()), 4),
        "mean_score": round(float(score.mean()), 4),
        "cost_per_1k_usd": round(float(cost.mean() * 1000), 4),
        "latency_p50_ms": round(float(np.nanpercentile(lat, 50)), 1),
        "latency_p95_ms": round(float(np.nanpercentile(lat, 95)), 1),
        **{f"share_{t}": round(float((choice == i).mean()), 3) for i, t in enumerate(tiers)},
    }


async def run(cfg: TrainConfig, models: ModelsConfig, rows: pd.DataFrame) -> pd.DataFrame:
    lc = cfg.live_check
    tiers = cfg.labels.tiers
    key = api_key(cfg)
    cache = Cache(cfg.path(lc.cache_dir) / "responses.jsonl")
    template = JUDGE_PROMPT.read_text()
    sem = asyncio.Semaphore(lc.concurrency)
    res = rows[["id", "source"]].copy()

    async with httpx.AsyncClient() as client:
        answer_jobs = {
            (i, t): call(
                client,
                sem,
                cache,
                cfg,
                key,
                {
                    "model": models.tier_role(t).model,
                    "messages": [{"role": "user", "content": p}],
                    "max_tokens": lc.answer_max_tokens,
                    "temperature": 0,
                    "usage": {"include": True},
                },
            )
            for i, p in enumerate(rows["prompt"])
            for t in tiers
        }
        print(f"answering: {len(answer_jobs)} calls ({len(rows)} prompts x {len(tiers)} tiers)")
        answers = dict(zip(answer_jobs, await asyncio.gather(*answer_jobs.values()), strict=True))
        if not any(a["ok"] for a in answers.values()):
            first = next(iter(answers.values()))["error"]
            raise SystemExit(f"Every answer call failed; nothing to score. First error: {first}")

        judge_jobs = {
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
        print(f"judging:   {len(judge_jobs)} calls with {lc.judge_model}")
        judged = dict(zip(judge_jobs, await asyncio.gather(*judge_jobs.values()), strict=True))

    for t in tiers:
        r = models.tier_role(t)
        a = [answers[(i, t)] for i in range(len(rows))]
        j = [judged.get((i, t), {}) for i in range(len(rows))]
        res[f"ok_{t}"] = [x["ok"] for x in a]
        res[f"error_{t}"] = [x.get("error") for x in a]
        res[f"served_{t}"] = [x.get("served_model") for x in a]
        res[f"latency_{t}"] = [x.get("latency_ms", np.nan) for x in a]  # cached: original call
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
        res[f"judge_{t}"] = [judge_score(x["text"]) if x.get("ok") else None for x in j]
        res[f"judge_cost_{t}"] = [x.get("cost_usd") or 0.0 for x in j]
        res[f"answer_{t}"] = [x.get("text", "") for x in a]
        res[f"sprout_{t}"] = rows[f"score_{t}"].to_numpy()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="router + cost estimate only")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N sampled prompts")
    args = ap.parse_args()

    cfg = load_config()
    models = load_models(cfg)
    lc, tiers, thr = cfg.live_check, cfg.labels.tiers, cfg.labels.sufficient_score

    rows = sample_prompts(cfg, args.limit)
    choice, router_info, router_ms = route(cfg, rows)
    est = estimate_cost(rows, models, tiers)
    print(f"prompts: {len(rows)}  sources: {rows['source'].value_counts().to_dict()}")
    print(
        f"router (LightGBM {lc.router_run}, knobs for {lc.router_target}: {router_info['knob']}) "
        f"-> T1/T2/T3 = {[int((choice == i).sum()) for i in range(len(tiers))]}, "
        f"inference p50 {np.percentile(router_ms, 50):.2f} ms, "
        f"p95 {np.percentile(router_ms, 95):.2f} ms"
    )
    print(
        f"estimated answer cost, all 3 tiers: ${est:.2f}  "
        f"(+ judge, roughly ${0.0004 * 3 * len(rows):.2f})"
    )
    if args.dry_run:
        return

    res = asyncio.run(run(cfg, models, rows))
    failed = {t: int((~res[f"ok_{t}"]).sum()) for t in tiers}
    unjudged = {t: int(res[f"judge_{t}"].isna().sum()) for t in tiers}

    n = len(res)
    passes = np.stack([res[f"judge_{t}"].fillna(0).to_numpy() >= thr for t in tiers], 1)
    oracle = np.where(passes.any(1), passes.argmax(1), len(tiers) - 1)
    policies = {f"always_{t}": np.full(n, i) for i, t in enumerate(tiers)}
    policies |= {"router": choice, "oracle": oracle}
    metrics = {
        name: policy_metrics(c, res, tiers, thr, router_ms if name == "router" else None)
        for name, c in policies.items()
    }
    agreement = {}
    for t in tiers:
        ok = res[f"judge_{t}"].notna()
        ours = res.loc[ok, f"judge_{t}"] >= thr
        theirs = res.loc[ok, f"sprout_{t}"].fillna(0) >= thr
        # Kappa is undefined with no rows or a single class on both sides.
        defined = ok.sum() > 0 and len(set(ours) | set(theirs)) > 1
        agreement[t] = {
            "n": int(ok.sum()),
            "agree": round(float((ours == theirs).mean()), 3) if ok.any() else None,
            "cohen_kappa": round(float(cohen_kappa_score(ours, theirs)), 3) if defined else None,
            "our_pass_rate": round(float(ours.mean()), 3),
            "sprout_pass_rate": round(float(theirs.mean()), 3),
        }
    spend = {
        "answers_usd": round(float(sum(res[f"cost_{t}"].sum() for t in tiers)), 4),
        "judge_usd": round(float(sum(res[f"judge_cost_{t}"].sum() for t in tiers)), 4),
    }

    run_id = f"{lc.run_name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = cfg.path(cfg.output.runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "run_id": run_id,
        "n_prompts": n,
        "judge_model": lc.judge_model,
        "tier_models": {t: models.tier_role(t).model for t in tiers},
        "router": router_info,
        "policies": metrics,
        "judge_agreement_with_sprout": agreement,
        "failed_calls": failed,
        "unjudged": unjudged,
        "spend": spend,
        "sources": rows["source"].value_counts().to_dict(),
    }
    (run_dir / "report.json").write_text(json.dumps(report, indent=2))
    res.assign(router_tier=[tiers[c] for c in choice]).to_json(
        run_dir / "results.jsonl", orient="records", lines=True
    )

    print(f"\nrun dir: {run_dir}")
    print(f"failed answer calls: {failed}   unjudged: {unjudged}")
    print(f"actual spend: answers ${spend['answers_usd']:.3f}, judge ${spend['judge_usd']:.3f}")
    print(
        f"\n{'policy':<10} {'accuracy':>9} {'score':>7} {'$/1k req':>9} "
        f"{'p50 ms':>8} {'p95 ms':>8}  T1/T2/T3"
    )
    for name, m in metrics.items():
        print(
            f"{name:<10} {m['accuracy']:>9.1%} {m['mean_score']:>7.3f} "
            f"{m['cost_per_1k_usd']:>9.2f} "
            f"{m['latency_p50_ms']:>8.0f} {m['latency_p95_ms']:>8.0f}  "
            f"{m['share_T1']:.2f}/{m['share_T2']:.2f}/{m['share_T3']:.2f}"
        )
    print("\nour judge vs SPROUT's judge (same model, same prompt):")
    for t, a in agreement.items():
        if a["agree"] is None:
            print(f"  {t}: no judged answers")
            continue
        kappa = "n/a" if a["cohen_kappa"] is None else f"{a['cohen_kappa']:.2f}"
        print(
            f"  {t}: agree {a['agree']:.0%}  kappa {kappa}  "
            f"pass rate ours {a['our_pass_rate']:.0%} vs SPROUT {a['sprout_pass_rate']:.0%}  "
            f"(n={a['n']})"
        )


if __name__ == "__main__":
    main()
