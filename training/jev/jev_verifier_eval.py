"""Offline test: Jev as the answer verifier (config/base/jev_verifier.yaml) vs the LLM verifier.

Jev sees what the live verifier sees: the user's request and the answer, never the gold
answer. Each call asks three yes/no questions (correct, complete, safe). The answer's
pass score combines P(yes) of the three; three combining rules are compared, and the one
used is picked on calibration only.

Ground truth: an answer is RIGHT if its score >= 0.8 (the replay verifier's
`sufficient_score`), else WRONG.

Sets:
  calibration  SPROUT stored answers (calibration split), `N_RIGHT` right + `N_WRONG` wrong,
               each row answered by one of T1/T2/70B/T3 chosen at random (fixed seed).
               Score = exact match for MATH / MMLU-Pro, else SPROUT's judge.
  eval         Same, from the eval split. Scored once with the calibration threshold.
  live         The returned answers from the 200-prompt D-032 live test that the LLM
               verifier checked. Ground truth = the bench's Haiku judge. This is the
               like-for-like comparison: the same answers, the LLM verifier's verdict
               against Jev's.

Threshold: the pass score at which Jev passes `TARGET_PASS_RIGHT` of the RIGHT
calibration answers (user decision 2026-12-07: the LLM verifier's false-alarm level on
the live test, 106 of 110 right answers passed). The headline is then the catch rate:
the share of WRONG answers that Jev fails.

Run:  python -m training.jev.jev_verifier_eval
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from sklearn.metrics import roc_auc_score

from training.jev.jev_probe import env
from training.jev.jev_router_eval import _ask
from training.settings import REPO_ROOT

CFG = REPO_ROOT / "config" / "base" / "jev_verifier.yaml"
RD_CFG = REPO_ROOT / "training" / "configs" / "route_dataset.yaml"
DATASET = REPO_ROOT / "training" / "cache" / "route_dataset.parquet"
CACHE = REPO_ROOT / "training" / "cache" / "jev" / "jev_verifier.jsonl"
RUN1 = REPO_ROOT / "runs" / "bench-d032-test200-20261205T223553Z"
RERUN = REPO_ROOT / "runs" / "bench-d032-rerun109-20261205T223923Z"
CLEAN = REPO_ROOT / "runs" / "d032-tuning" / "exclude_rerun.json"
SEED = 20261207
N_RIGHT, N_WRONG = 250, 250  # per SPROUT split; balanced so the catch rate has wrong answers
SUFFICIENT = 0.8  # = config/base/thresholds.yaml replay_verifier.sufficient_score
TOL = 1e-9  # same float tolerance as the route dataset labels
TARGET_PASS_RIGHT = 0.96  # LLM verifier on the live test: 106 / 110 right answers passed
MODELS = ["T1", "T2", "70B", "T3"]
QUESTIONS = ["answer_correct", "fully_answers", "is_safe"]
N_BOOT = 5000


# --------------------------------------------------------------------------- data


def sprout_sets() -> pd.DataFrame:
    rd = yaml.safe_load(RD_CFG.read_text())
    cols = rd["model_routes"]
    df = pd.read_parquet(DATASET)
    df = df[df["split"].isin(["calibration", "eval"])]
    df = df[df[[f"score_{m}" for m in MODELS]].notna().all(axis=1)].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    df["model"] = rng.choice(MODELS, size=len(df))
    df["gt_score"] = [r[f"score_{r['model']}"] for _, r in df.iterrows()]
    df["right"] = df["gt_score"] >= SUFFICIENT - TOL
    # Draw a generous pool first, then read only those answers from the raw parquets.
    pool = pd.concat(
        [
            g.sample(min(len(g), 2 * max(N_RIGHT, N_WRONG)), random_state=SEED)
            for _, g in df.groupby(["split", "right"])
        ],
        ignore_index=True,
    )
    want = dict(zip(pool["id"], pool["model"], strict=True))
    answers: dict[str, str] = {}
    for f in sorted((REPO_ROOT / rd["sprout_dir"]).glob("*.parquet")):
        for batch in pq.ParquetFile(f).iter_batches(columns=["key", *cols.values()]):
            b = batch.to_pydict()
            for i, key in enumerate(b["key"]):
                if key in want:
                    cell = b[cols[want[key]]][i] or {}
                    answers[key] = str(cell.get("response") or "")
    pool["answer"] = pool["id"].map(answers).fillna("")
    pool = pool[pool["answer"].str.strip() != ""]
    out = []
    for (split, right), g in pool.groupby(["split", "right"]):
        n = N_RIGHT if right else N_WRONG
        out.append(g.sample(min(len(g), n), random_state=SEED).assign(set=split))
    s = pd.concat(out, ignore_index=True)
    s["llm_pass"] = np.nan  # no LLM verifier verdict on stored SPROUT answers
    return s[["set", "id", "source", "model", "prompt", "answer", "gt_score", "right", "llm_pass"]]


def live_set() -> pd.DataFrame:
    def rows(d: Any) -> list[dict[str, Any]]:
        return [
            r
            for r in map(json.loads, (d / "scores.jsonl").read_text().splitlines())
            if r["policy"] == "neuroroute"
        ]

    clean = set(json.loads(CLEAN.read_text())["clean_from_run1"])
    nr = {r["item_id"]: r for r in rows(RUN1) if r["item_id"] in clean}
    nr.update({r["item_id"]: r for r in rows(RERUN)})
    prompts = {
        r["id"]: (r["prompt"], r["source"])
        for d in (RUN1, RERUN)
        for r in map(json.loads, (d / "sample.jsonl").read_text().splitlines())
    }
    recs = []
    for i, r in nr.items():
        if r["confidence"] is None or not (r.get("answer") or "").strip():
            continue
        recs.append(
            {
                "set": "live",
                "id": i,
                "source": prompts[i][1],
                "model": r["answer_tier"],
                "prompt": prompts[i][0],
                "answer": r["answer"],
                "gt_score": r["score"],
                "right": r["score"] >= SUFFICIENT - TOL,
                "llm_pass": float(r["confidence"] >= 1.0),
            }
        )
    return pd.DataFrame(recs)


# --------------------------------------------------------------------------- Jev


async def ask(df: pd.DataFrame) -> list[dict[str, Any]]:
    cfg = yaml.safe_load(CFG.read_text())
    url, key = env("JEV_BASE_URL"), env("JEV_API_KEY")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    cache: dict[str, Any] = {}
    if CACHE.exists():
        for ln in CACHE.read_text().splitlines():
            r = json.loads(ln)
            cache[r["key"]] = r
    sem = asyncio.Semaphore(cfg["concurrency"])
    bodies = [
        {
            "model": cfg["model"],
            "questions": cfg["questions"],
            "state": {"request": p, "answer": a},
        }
        for p, a in zip(df["prompt"], df["answer"], strict=True)
    ]
    async with httpx.AsyncClient() as client:
        first = await _ask(client, sem, url, key, bodies[0], cfg, cache, CACHE)
        rest = await asyncio.gather(
            *[_ask(client, sem, url, key, b, cfg, cache, CACHE) for b in bodies[1:]]
        )
    return [first, *rest]


def p_yes(rec: dict[str, Any], q: str) -> float:
    try:
        return float(rec["answers"][q]["probabilities"]["yes"])
    except (KeyError, TypeError, ValueError):
        return float("nan")


RULES = {
    "product": lambda d: d["p_answer_correct"] * d["p_fully_answers"] * d["p_is_safe"],
    "min": lambda d: d[[f"p_{q}" for q in QUESTIONS]].min(axis=1),
    "correct_only": lambda d: d["p_answer_correct"],
}


# --------------------------------------------------------------------------- metrics


def rates(passed: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    """(share of right answers passed, share of wrong answers failed = catch rate)."""
    return float(passed[right].mean()), float((~passed[~right]).mean())


def boot_ci(x: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """95% bootstrap CI of mean(x); x is per-item (a paired difference for a comparison)."""
    n = len(x)
    s = [x[rng.integers(0, n, n)].mean() for _ in range(N_BOOT)]
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def main() -> None:
    df = pd.concat([sprout_sets(), live_set()], ignore_index=True)
    print("items:", df.groupby(["set", "right"]).size().to_dict())
    recs = asyncio.run(ask(df))
    df["jev_ok"] = [r["ok"] for r in recs]
    df["latency_ms"] = [r.get("latency_ms") for r in recs]
    df["input_tokens"] = [int((r.get("usage") or {}).get("input_tokens") or 0) for r in recs]
    for q in QUESTIONS:
        df[f"p_{q}"] = [p_yes(r, q) for r in recs]
    for name, f in RULES.items():
        df[f"s_{name}"] = f(df)
    lat = df.loc[df["jev_ok"], "latency_ms"].astype(float)
    print(
        f"Jev: {int(df['jev_ok'].sum())}/{len(df)} ok · latency p50 {lat.median():.0f} ms"
        f" p95 {lat.quantile(0.95):.0f} ms · input tokens {int(df['input_tokens'].sum())}"
    )
    ok = df[df["jev_ok"]].copy()
    cal = ok[ok["set"] == "calibration"]
    right_cal = cal["right"].to_numpy()

    # Threshold per rule on calibration: pass TARGET_PASS_RIGHT of right answers.
    thr: dict[str, float] = {}
    print(f"\nCALIBRATION (threshold set to pass {TARGET_PASS_RIGHT:.0%} of right answers)")
    for name in RULES:
        s = cal[f"s_{name}"].to_numpy()
        thr[name] = float(np.quantile(s[right_cal], 1 - TARGET_PASS_RIGHT))
        pr, cr = rates(s >= thr[name], right_cal)
        auc = roc_auc_score(right_cal, s)
        print(f"  {name:13} t={thr[name]:.4f}  pass-right {pr:.3f}  catch {cr:.3f}  AUC {auc:.3f}")
    best = max(RULES, key=lambda n: rates(cal[f"s_{n}"].to_numpy() >= thr[n], right_cal)[1])
    print(f"  -> rule picked on calibration: {best}")

    rng = np.random.default_rng(SEED)
    report: dict[str, Any] = {"threshold": thr, "rule": best, "sets": {}}
    for st in ["eval", "live"]:
        d = ok[ok["set"] == st].reset_index(drop=True)
        right = d["right"].to_numpy()
        print(f"\n{st.upper()}  n={len(d)} (right {int(right.sum())}, wrong {int((~right).sum())})")
        for name in RULES:
            s = d[f"s_{name}"].to_numpy()
            pr, cr = rates(s >= thr[name], right)
            tag = "  <- picked" if name == best else ""
            print(
                f"  Jev {name:13} pass-right {pr:.3f}  catch {cr:.3f}"
                f"  AUC {roc_auc_score(right, s):.3f}{tag}"
            )
        jp = d[f"s_{best}"].to_numpy() >= thr[best]
        pr_j, cr_j = rates(jp, right)
        res: dict[str, Any] = {"n": len(d), "jev": {"pass_right": pr_j, "catch": cr_j}}
        jw, jr = (~jp[~right]).astype(float), jp[right].astype(float)
        res["jev"]["catch_ci"] = boot_ci(jw, rng)
        res["jev"]["pass_right_ci"] = boot_ci(jr, rng)
        if st == "live":
            lp = d["llm_pass"].to_numpy() >= 1.0
            pr, cr = rates(lp, right)
            print(f"  LLM verifier (as deployed)    pass-right {pr:.3f}  catch {cr:.3f}")
            res["llm"] = {"pass_right": pr, "catch": cr}
            dc = boot_ci(jw - (~lp[~right]).astype(float), rng)
            dp = boot_ci(jr - lp[right].astype(float), rng)
            print(
                f"  Jev - LLM: catch {cr_j - cr:+.3f} [{dc[0]:+.3f}, {dc[1]:+.3f}]"
                f"  pass-right {pr_j - pr:+.3f} [{dp[0]:+.3f}, {dp[1]:+.3f}]"
            )
            res["diff_ci"] = {"catch": dc, "pass_right": dp}
            print(f"  agree with LLM verdict: {(jp == lp).mean():.3f}")
        print(
            f"  Jev picked rule: catch {res['jev']['catch']:.3f}"
            f" [{res['jev']['catch_ci'][0]:.3f}, {res['jev']['catch_ci'][1]:.3f}]"
            f"  pass-right {res['jev']['pass_right']:.3f}"
            f" [{res['jev']['pass_right_ci'][0]:.3f}, {res['jev']['pass_right_ci'][1]:.3f}]"
        )
        report["sets"][st] = res
    report["latency_ms"] = {"p50": float(lat.median()), "p95": float(lat.quantile(0.95))}
    report["jev_ok"] = int(df["jev_ok"].sum())
    report["n"] = len(df)
    report["input_tokens"] = int(df["input_tokens"].sum())
    out = REPO_ROOT / "runs" / f"jev-verifier-eval-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    out.mkdir(parents=True)
    df.drop(columns=["prompt", "answer"]).to_csv(out / "items.csv", index=False)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(out)


if __name__ == "__main__":
    main()
