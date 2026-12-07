"""Jev (TypeSafe System One) as the router, vs our classifier, vs both combined.

For every held-out prompt (calibration, selection, eval) and every context level
in config/base/jev_questions.yaml, Jev is asked two questions in one call:
small_suffices and medium_suffices. Its P("yes") is then treated exactly like
our classifier's output:

  calibration  isotonic map from Jev's P(yes) to our tier model's real pass rate
  selection    choose the two-step (a, b) knobs per quality target
  eval         score them (AUC, ECE, cost and quality vs always-T3, met / missed)

Tier outcomes come from SPROUT, so only Jev is called. Systems compared:
  ours                our trained LightGBM router (artifacts of `jev_eval.router_run`)
  jev/<variant>       Jev alone, per context level
  hybrid/<variant>    logistic combination of ours + Jev, fit on calibration

Run:
  python -m training.experiments.jev_eval --dry-run    # sizes and cost estimate, no calls
  python -m training.experiments.jev_eval --stub       # offline plumbing test, fake Jev
  python -m training.experiments.jev_eval --limit 50   # paid pilot, 50 rows per split
  python -m training.experiments.jev_eval              # full run
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time
from datetime import UTC, datetime
from typing import Any

import httpx
import numpy as np
import pandas as pd
import yaml
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from training.experiments.live_check import Cache
from training.features.embed import routing_embeddings
from training.models.router import LgbmRouter
from training.models.train_tier import (
    HELDOUT,
    Probs,
    _suffices,
    baselines,
    fmt_target,
    load_split_data,
    top_label_ece,
    two_step_report,
)
from training.settings import REPO_ROOT, TrainConfig, load_config, load_models

HEADS = {"small_suffices": "T1", "medium_suffices": "T2"}
SPLITS = ("calibration", *HELDOUT)
_RETRY_STATUS = {408, 429, 500, 502, 503, 504}
_EPS = 1e-4


# ---------------------------------------------------------------- questions


def build_variants(cfg: TrainConfig, train: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Resolve each context level into a Jev `questions` dict (examples appended)."""
    je = cfg.jev_eval
    spec = yaml.safe_load(cfg.path(je.questions_config).read_text())
    out: dict[str, dict[str, Any]] = {}
    rng = np.random.default_rng(je.seed)
    for name in je.variants:
        v = spec["variants"][name]
        if "base" not in v:
            out[name] = v
            continue
        questions = json.loads(json.dumps(spec["variants"][v["base"]]))  # deep copy
        k, cap = v["examples_per_question"], v["example_max_chars"]
        for q, tier in HEADS.items():
            ok = (train[f"score_{tier}"].fillna(0.0) >= cfg.labels.sufficient_score).to_numpy()
            picks = []
            for label, mask in (("passed", ok), ("failed", ~ok)):
                idx = rng.choice(np.flatnonzero(mask), size=k // 2, replace=False)
                picks += [(label, train["router_text"].iloc[i][:cap]) for i in idx]
            rng.shuffle(picks)
            lines = "\n".join(f"- [{lab}] {txt}" for lab, txt in picks)
            questions[q]["instructions"] += f"\nLabelled examples from our logs:\n{lines}"
        out[name] = questions
    return out


# ---------------------------------------------------------------- client


def endpoint(cfg: TrainConfig, url_override: str | None = None) -> tuple[str, str]:
    """(url, key). A local server given by --url needs no key."""
    je = cfg.jev_eval
    if url_override:
        return url_override, os.environ.get(je.api_key_env, "local")
    vals = {}
    env_file = REPO_ROOT / ".env"
    file_vals = {}
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            k, _, v = line.partition("=")
            file_vals[k.strip()] = v.strip().strip("'\"")
    for name in (je.base_url_env, je.api_key_env):
        vals[name] = os.environ.get(name) or file_vals.get(name, "")
    missing = [n for n, v in vals.items() if not v]
    if missing:
        raise SystemExit(f"Jev not configured: set {missing} in the environment or .env")
    return vals[je.base_url_env], vals[je.api_key_env]


async def ask_jev(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    cache: Cache,
    cfg: TrainConfig,
    url: str,
    key: str,
    body: dict[str, Any],
) -> dict[str, Any]:
    """One Jev call with timeout, bounded retries and caching. Never raises."""
    je = cfg.jev_eval
    ck = Cache.key(body)
    if ck in cache.items:
        return cache.items[ck]
    rec: dict[str, Any] = {"key": ck, "ok": False}
    headers = {je.auth_header: f"{je.auth_prefix}{key}"}
    async with sem:
        for attempt in range(je.max_retries + 1):
            t0 = time.perf_counter()
            try:
                r = await client.post(url, json=body, headers=headers, timeout=je.timeout_s)
                rec["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                data = r.json()
                if r.status_code == 200 and "answers" in data:
                    rec.update(
                        ok=True, answers=data["answers"], usage=data.get("usage"), error=None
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


def p_yes(rec: dict[str, Any], q: str) -> float:
    """Jev's probability of "yes"; NaN when the call or answer is missing."""
    try:
        return float(rec["answers"][q]["probabilities"]["yes"])
    except (KeyError, TypeError, ValueError):
        return float("nan")


async def run_jev(
    cfg: TrainConfig,
    variants: dict[str, dict[str, Any]],
    rows: dict[str, pd.DataFrame],
    url_override: str | None = None,
    cache_name: str = "responses.jsonl",
    concurrency: int | None = None,
) -> tuple[dict[str, dict[str, dict[str, np.ndarray]]], dict[str, Any]]:
    """raw[variant][split][head] = P(yes) per row, plus call stats.

    Any server speaking the System One format works: Jev, or a local StartLux
    `startlux-decide serve` endpoint passed as `url_override`.
    """
    je = cfg.jev_eval
    url, key = endpoint(cfg, url_override)
    cache = Cache(cfg.path(je.cache_dir) / cache_name)
    sem = asyncio.Semaphore(concurrency or je.concurrency)
    model = yaml.safe_load(cfg.path(je.questions_config).read_text())["model"]
    raw: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    stats: dict[str, Any] = {}
    async with httpx.AsyncClient() as client:
        for name, questions in variants.items():
            jobs = [
                ask_jev(
                    client,
                    sem,
                    cache,
                    cfg,
                    url,
                    key,
                    {
                        "model": model,
                        "questions": questions,
                        "state": {"request": text},
                    },
                )
                for s in SPLITS
                for text in rows[s]["router_text"]
            ]
            print(f"  {name}: {len(jobs)} Jev calls")
            recs = await asyncio.gather(*jobs)
            if not any(r["ok"] for r in recs):
                raise SystemExit(f"Every Jev call failed. First error: {recs[0].get('error')}")
            it = iter(recs)
            raw[name] = {}
            for s in SPLITS:
                part = [next(it) for _ in range(len(rows[s]))]
                raw[name][s] = {q: np.array([p_yes(r, q) for r in part]) for q in HEADS}
            lat = np.array([r.get("latency_ms", np.nan) for r in recs], dtype=float)
            stats[name] = {
                "calls": len(recs),
                "failed": int(sum(not r["ok"] for r in recs)),
                "latency_p50_ms": round(float(np.nanpercentile(lat, 50)), 1),
                "latency_p95_ms": round(float(np.nanpercentile(lat, 95)), 1),
                "input_tokens": int(
                    sum((r.get("usage") or {}).get("input_tokens", 0) for r in recs)
                ),
            }
    return raw, stats


def run_laya(
    cfg: TrainConfig, variants: dict[str, dict[str, Any]], rows: dict[str, pd.DataFrame]
) -> tuple[dict[str, dict[str, dict[str, np.ndarray]]], dict[str, Any]]:
    """Laya (open-source System One model) in-process, same questions, cached per call."""
    from laya import Agent  # optional dependency, imported only for this backend

    je = cfg.jev_eval
    cache = Cache(cfg.path(je.cache_dir) / "laya.jsonl")
    agent = None
    raw: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    stats: dict[str, Any] = {}
    for name, questions in variants.items():
        recs = []
        for s in SPLITS:
            for text in rows[s]["router_text"]:
                body = {"backend": "laya", "questions": questions, "state": text}
                ck = Cache.key(body)
                if ck in cache.items:
                    recs.append(cache.items[ck])
                    continue
                if agent is None:
                    agent = Agent("convaiinnovations/laya", vegaml=False, device="mps")
                    agent.predict("warm-up", questions)
                rec: dict[str, Any] = {"key": ck, "ok": False}
                t0 = time.perf_counter()
                try:
                    out = agent.predict(text, questions)
                    rec.update(ok=True, answers=out["answers"], error=None)
                except (RuntimeError, ValueError, KeyError) as e:
                    rec["error"] = f"{type(e).__name__}: {e}"
                rec["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                cache.put(rec)
                recs.append(rec)
                if len(recs) % 100 == 0:
                    print(f"    {name}: {len(recs)} done", flush=True)
        it = iter(recs)
        raw[name] = {
            s: (lambda part: {q: np.array([p_yes(r, q) for r in part]) for q in HEADS})(
                [next(it) for _ in range(len(rows[s]))]
            )
            for s in SPLITS
        }
        lat = np.array([r.get("latency_ms", np.nan) for r in recs], dtype=float)
        stats[name] = {
            "calls": len(recs),
            "failed": int(sum(not r["ok"] for r in recs)),
            "latency_p50_ms": round(float(np.nanpercentile(lat, 50)), 1),
            "latency_p95_ms": round(float(np.nanpercentile(lat, 95)), 1),
            "input_tokens": 0,
        }
        print(f"  {name}: done ({stats[name]})")
    return raw, stats


def stub_jev(
    variants: dict[str, dict[str, Any]], rows: dict[str, pd.DataFrame], ours: dict[str, Probs]
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Offline fake Jev for plumbing tests: our probabilities plus noise. NOT a result."""
    rng = np.random.default_rng(0)
    raw: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for i, name in enumerate(variants):
        noise = 0.6 - 0.1 * i
        raw[name] = {
            s: {
                q: np.clip(ours[q][s][:, 1] + rng.normal(0, noise, len(rows[s])), 0, 1)
                for q in HEADS
            }
            for s in SPLITS
        }
    return raw


# ---------------------------------------------------------------- scoring


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def as_probs(p_yes: dict[str, np.ndarray]) -> Probs:
    return {s: np.column_stack([1 - p_yes[s], p_yes[s]]) for s in HELDOUT}


def isotonic(raw: dict[str, np.ndarray], y_cal: np.ndarray) -> Probs:
    """Calibrate Jev's raw P(yes) on calibration; missing answers -> calibration base rate."""
    base = float(y_cal.mean())
    fill = {s: np.where(np.isnan(v), base, v) for s, v in raw.items()}
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(fill["calibration"], y_cal)
    return as_probs({s: iso.predict(fill[s]) for s in HELDOUT})


def combine(
    ours: Probs, ours_cal: np.ndarray, jev: dict[str, np.ndarray], y_cal: np.ndarray
) -> Probs:
    """Logistic regression on [logit(ours), logit(Jev)], fit on calibration."""
    base = float(y_cal.mean())

    def feats(o: np.ndarray, j: np.ndarray) -> np.ndarray:
        return np.column_stack([logit(o), logit(np.where(np.isnan(j), base, j))])

    lr = LogisticRegression().fit(feats(ours_cal, jev["calibration"]), y_cal)
    return as_probs({s: lr.predict_proba(feats(ours[s][:, 1], jev[s]))[:, 1] for s in HELDOUT})


def head_metrics(p: Probs, y_ev: np.ndarray, bins: int) -> dict[str, float]:
    ev = p["eval"]
    return {
        "auc": round(float(roc_auc_score(y_ev, ev[:, 1])), 4),
        "ece": round(top_label_ece(ev, y_ev, bins), 4),
    }


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="sizes and cost estimate only")
    ap.add_argument("--stub", action="store_true", help="offline fake Jev (plumbing test only)")
    ap.add_argument("--limit", type=int, default=None, help="rows per held-out split")
    ap.add_argument(
        "--backend",
        choices=["jev", "startlux", "laya"],
        default="jev",
        help="jev: hosted Jev; startlux: local startlux-decide server (--url); laya: in-process",
    )
    ap.add_argument("--url", default=None, help="System One endpoint, e.g. a local StartLux server")
    ap.add_argument("--variants", default=None, help="comma-separated subset of context levels")
    ap.add_argument("--concurrency", type=int, default=None, help="override jev_eval.concurrency")
    args = ap.parse_args()

    cfg = load_config()
    models = load_models(cfg)
    je = cfg.jev_eval
    data = load_split_data(cfg)
    df, masks = data.df, data.masks
    cap = args.limit or je.max_rows_per_split
    rows = {}
    for s in SPLITS:
        r = df[masks[s]]
        if cap and len(r) > cap:
            r = r.sample(n=cap, random_state=je.seed)
        rows[s] = r.reset_index(drop=True)
    frames = {s: rows[s] for s in HELDOUT}
    variants = build_variants(cfg, df[masks["train"]].reset_index(drop=True))
    if args.variants:
        variants = {k: variants[k] for k in args.variants.split(",")}

    # Cost estimate: ~4 characters per token, question text sent with every call.
    n_calls = sum(len(rows[s]) for s in SPLITS)
    est_tokens = sum(
        (rows[s]["router_text"].str.len().sum() + len(rows[s]) * len(json.dumps(q))) / 4
        for q in variants.values()
        for s in SPLITS
    )
    print(f"rows per split: { {s: len(rows[s]) for s in SPLITS} }")
    print(f"variants: {list(variants)}  ({n_calls} calls each, {n_calls * len(variants)} total)")
    print(f"question size (chars): { {k: len(json.dumps(v)) for k, v in variants.items()} }")
    print(
        f"estimated Jev input: {est_tokens / 1e6:.1f}M tokens "
        f"= ${est_tokens / 1e6 * je.price_in_per_mtok:.2f}"
    )
    if args.dry_run:
        return

    # Our classifier on the same rows (calibrated on the same calibration split).
    # Cached routing embeddings (same encoder and length as the artifact) skip re-encoding.
    router = LgbmRouter(cfg, je.router_run)
    r_all = routing_embeddings(cfg, data.full)
    pos = pd.Index(data.full["id"])
    by_split = {
        s: router.probs(rows[s]["router_text"], r_all[pos.get_indexer(rows[s]["id"])])
        for s in SPLITS
    }
    ours = {q: {s: by_split[s][q] for s in SPLITS} for q in HEADS}

    stats: dict[str, Any] = {}
    if args.stub:
        print("STUB MODE: fake Jev = our probabilities + noise. Numbers are NOT Jev results.")
        raw = stub_jev(variants, rows, ours)
    elif args.backend == "laya":
        raw, stats = run_laya(cfg, variants, rows)
    else:
        if args.backend == "startlux" and not args.url:
            raise SystemExit("--backend startlux needs --url of a running startlux-decide server")
        raw, stats = asyncio.run(
            run_jev(
                cfg,
                variants,
                rows,
                url_override=args.url,
                cache_name=f"{args.backend}.jsonl",
                concurrency=args.concurrency,
            )
        )

    bins = cfg.calibration.ece_bins
    tiers = cfg.labels.tiers
    base_top = {s: baselines(frames, models, cfg)[s][f"always_{tiers[-1]}"] for s in HELDOUT}
    y = {q: {s: _suffices(t)(rows[s], cfg) for s in SPLITS} for q, t in HEADS.items()}

    systems: dict[str, dict[str, Probs]] = {
        "ours": {q: {s: ours[q][s] for s in HELDOUT} for q in HEADS}
    }
    for name in variants:
        systems[f"{args.backend}/{name}"] = {
            q: isotonic({s: raw[name][s][q] for s in SPLITS}, y[q]["calibration"]) for q in HEADS
        }
        systems[f"hybrid/{name}"] = {
            q: combine(
                systems["ours"][q],
                ours[q]["calibration"][:, 1],
                {s: raw[name][s][q] for s in SPLITS},
                y[q]["calibration"],
            )
            for q in HEADS
        }

    report: dict[str, Any] = {
        "stub": args.stub,
        "rows": {s: len(rows[s]) for s in SPLITS},
        "jev_call_stats": stats,
        "systems": {},
    }
    for name, p in systems.items():
        report["systems"][name] = {
            "heads": {q: head_metrics(p[q], y[q]["eval"], bins) for q in HEADS},
            "two_step": two_step_report(
                p["small_suffices"], p["medium_suffices"], frames, models, cfg, base_top
            )["targets"],
        }

    tag = "stub" if args.stub else f"{args.backend}-eval"
    run_id = f"{tag}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = cfg.path(cfg.output.runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2))

    print(f"\nrun dir: {run_dir}")
    if args.stub:
        print("STUB MODE — plumbing check only; these are not Jev numbers.")
    print(
        f"\n{'system':<28} {'AUC small':>9} {'AUC med':>8} {'ECE med':>8}   "
        "two-step targets (knobs on selection, scored on eval)"
    )
    for name, r in report["systems"].items():
        h = r["heads"]
        t = " | ".join(f"{q} {fmt_target(v)}" for q, v in r["two_step"].items() if q != "100%")
        print(
            f"{name:<28} {h['small_suffices']['auc']:>9.3f} {h['medium_suffices']['auc']:>8.3f} "
            f"{h['medium_suffices']['ece']:>8.3f}   {t}"
        )
    for name, st in stats.items():
        print(
            f"jev/{name}: latency p50 {st['latency_p50_ms']} ms, p95 {st['latency_p95_ms']} ms, "
            f"failed {st['failed']}/{st['calls']}, input tokens {st['input_tokens']}"
        )


if __name__ == "__main__":
    main()
