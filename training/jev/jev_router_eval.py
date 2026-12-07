"""V2 (Jev, six questions in one call) vs our trained router, on the same prompts.

Prompts: `n_per_split` random rows (fixed seed) from the route dataset's calibration and
eval splits, natural mix (SPROUT questions + synthetic tool / docs / T0 / high-risk).
Ground truth: SPROUT's stored per-model scores and costs (routing value, as in
training/models/train_route_models.py) and the route label (accuracy, macro-F1).

Jev's answers -> a route, in the pipeline's rule order (risk first, D-003):
  P(risk high|critical) >= risk_t3          -> T3
  P(difficulty trivial) >= t0               -> T0
  P(document lookup yes) >= tool            -> rag:doc_search
  P(current_time_or_date) >= tool           -> tool:clock
  P(live_web_info) >= tool                  -> tool:web_search
  P(computation yes) >= tool                -> tool:calculator
  else tier: T1 if P(trivial|simple) >= a, T2 if P(<= moderate) >= b, else T3

Our router (ExtraTrees, the tuned route classifier) gets the same tier rule on its own
probabilities. (a, b) are chosen on calibration per cost budget and scored ONCE on eval.

Run:  python -m training.jev.jev_router_eval
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from training.jev.jev_probe import CFG, env, routing_context
from training.models.train_route_models import CONFIG as RM_CONFIG
from training.models.train_route_models import load_data, routing_value
from training.settings import REPO_ROOT

N_PER_SPLIT = 600
SEED = 20261207
ROUTER_RUN = "route-models-tune-20261206T001324Z"  # tuned ExtraTrees (model.joblib)
TOOL_T = 0.5  # tool / docs / T0 / risk thresholds: the plain "more likely than not"
BUDGETS = [0.1, 0.2, 0.3, 0.5, 1.0]  # cost ratio caps vs always-GPT-4o
GRID = np.round(np.arange(0.04, 1.0001, 0.02), 2)
CACHE = REPO_ROOT / "training" / "cache" / "jev" / "jev_router.jsonl"


# --------------------------------------------------------------------------- Jev calls


def _ckey(body: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


async def _ask(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    key: str,
    body: dict[str, Any],
    cfg: dict[str, Any],
    cache: dict[str, Any],
    cache_path: Path = CACHE,
) -> dict[str, Any]:
    ck = _ckey(body)
    if ck in cache:
        return cache[ck]
    rec: dict[str, Any] = {"key": ck, "ok": False}
    async with sem:
        for attempt in range(cfg["max_retries"] + 1):
            t0 = time.perf_counter()
            try:
                r = await client.post(
                    url,
                    json=body,
                    headers={"Authorization": f"Bearer {key}"},
                    timeout=cfg["timeout_s"],
                )
                rec["latency_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
                data = r.json()
                if r.status_code == 200 and isinstance(data.get("answers"), dict):
                    rec.update(
                        ok=True, answers=data["answers"], usage=data.get("usage"), error=None
                    )
                    break
                rec["error"] = f"HTTP {r.status_code}: {json.dumps(data)[:300]}"
                if r.status_code not in (408, 429, 500, 502, 503, 504):
                    break
            except (httpx.TimeoutException, httpx.TransportError, ValueError) as e:
                rec["error"] = f"{type(e).__name__}: {e}"
            await asyncio.sleep(2**attempt + random.random())  # noqa: S311 - jitter
    if rec["ok"]:
        cache[ck] = rec
        with cache_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
    return rec


async def ask_all(texts: list[str]) -> list[dict[str, Any]]:
    cfg = yaml.safe_load(CFG.read_text())
    url, key = env("JEV_BASE_URL"), env("JEV_API_KEY")
    ctx = routing_context(cfg)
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
            "state": {"request": t, "routing_context": ctx},
        }
        for t in texts
    ]
    async with httpx.AsyncClient() as client:
        # Warm-up: the first call after idle took 19 s in the probe.
        first = await _ask(client, sem, url, key, bodies[0], cfg, cache)
        rest = await asyncio.gather(
            *[_ask(client, sem, url, key, b, cfg, cache) for b in bodies[1:]]
        )
    return [first, *rest]


# --------------------------------------------------------------------------- routing


def jev_probs(rec: dict[str, Any]) -> dict[str, float]:
    a = rec.get("answers") or {}

    def p(q: str, c: str) -> float:
        try:
            return float(a[q]["probabilities"][c])
        except (KeyError, TypeError, ValueError):
            return float("nan")

    return {
        "risk_hi": p("risk", "high") + p("risk", "critical"),
        "trivial": p("difficulty", "trivial"),
        "le_simple": p("difficulty", "trivial") + p("difficulty", "simple"),
        "le_moderate": p("difficulty", "trivial")
        + p("difficulty", "simple")
        + p("difficulty", "moderate"),
        "doc": p("needs_document_lookup", "yes"),
        "clock": p("needs_fresh_data", "current_time_or_date"),
        "web": p("needs_fresh_data", "live_web_info"),
        "calc": p("needs_computation", "yes"),
        "verify": p("needs_verification", "yes"),
    }


def jev_route(p: dict[str, float], a: float, b: float) -> str:
    if p["risk_hi"] >= TOOL_T:
        return "T3"
    if p["trivial"] >= TOOL_T:
        return "T0"
    for k, r in (
        ("doc", "rag:doc_search"),
        ("clock", "tool:clock"),
        ("web", "tool:web_search"),
        ("calc", "tool:calculator"),
    ):
        if p[k] >= TOOL_T:
            return r
    if p["le_simple"] >= a:
        return "T1"
    return "T2" if p["le_moderate"] >= b else "T3"


def router_route(proba: dict[str, float], a: float, b: float) -> str:
    """Our classifier: argmax for non-model routes, the same tier rule for models."""
    top = max(proba, key=lambda k: proba[k])
    if top not in ("T1", "T2", "70B", "T3"):
        return top
    pm = proba["T1"] + proba["T2"] + proba["70B"] + proba["T3"]
    p1 = proba["T1"] / pm
    p2 = (proba["T1"] + proba["T2"] + proba["70B"]) / pm  # 70B ~ mini price class
    if p1 >= a:
        return "T1"
    return "T2" if p2 >= b else "T3"


def score(routes: list[str], d: pd.DataFrame, sel: dict[str, Any]) -> dict[str, Any]:
    y = d["route"].to_numpy()
    pr = np.array(routes)
    syn = (d["origin"] == "synthetic").to_numpy()
    rv = routing_value(pr[~syn], d[~syn], sel)
    return {
        "quality": rv["quality"],
        "delta_vs_4o": rv["delta_vs_4o"],
        "cost_ratio": rv["cost_ratio"],
        "macro_f1": float(f1_score(y, pr, average="macro", labels=sorted(set(y)))),
        "accuracy": float((pr == y).mean()),
        "synthetic_accuracy": float((pr[syn] == y[syn]).mean()),
        "sprout_mix": pd.Series(pr[~syn]).value_counts(normalize=True).round(3).to_dict(),
    }


def tune(fn: Any, d: pd.DataFrame, sel: dict[str, Any]) -> dict[float, tuple[float, float]]:
    """Per cost budget: (a, b) with the best calibration quality under that budget."""
    best: dict[float, tuple[float, float, float]] = {}
    for a in GRID:
        for b in GRID:
            s = score(fn(a, b), d, sel)
            for cap in BUDGETS:
                if s["cost_ratio"] <= cap and s["quality"] > best.get(cap, (0, 0, -1))[2]:
                    best[cap] = (float(a), float(b), s["quality"])
    return {cap: (v[0], v[1]) for cap, v in best.items()}


# --------------------------------------------------------------------------- main


def main() -> None:
    rm_cfg = yaml.safe_load(RM_CONFIG.read_text())
    sel = rm_cfg["selection"]
    df, x = load_data(rm_cfg)
    idx = {
        s: df[df["split"] == s].sample(N_PER_SPLIT, random_state=SEED).index
        for s in ("calibration", "eval")
    }
    rows = pd.concat([df.loc[idx["calibration"]], df.loc[idx["eval"]]])
    print(f"asking Jev about {len(rows)} prompts ...", flush=True)
    t0 = time.perf_counter()
    recs = asyncio.run(ask_all(rows["router_text"].tolist()))
    wall = time.perf_counter() - t0
    ok = np.array([r["ok"] for r in recs])
    lat = np.array([r.get("latency_ms", np.nan) for r in recs if r["ok"]])
    tok = sum(int((r.get("usage") or {}).get("input_tokens") or 0) for r in recs)
    print(
        f"Jev: {ok.sum()}/{len(recs)} ok in {wall:.0f}s · latency p50 "
        f"{np.nanpercentile(lat, 50):.0f} ms p95 {np.nanpercentile(lat, 95):.0f} ms · "
        f"input tokens {tok}"
    )
    for r in recs:
        if not r["ok"]:
            print("  failed:", r.get("error"))
            break
    rows = rows.assign(_ok=ok)
    jp = [jev_probs(r) for r in recs]

    bundle = joblib.load(REPO_ROOT / "runs" / ROUTER_RUN / "model.joblib")
    model, labels = bundle["model"], bundle["labels"]
    pos = {k: i for i, k in enumerate(df.index)}
    proba = model.predict_proba(x[[pos[i] for i in rows.index]])
    rp = [dict(zip(labels, p, strict=True)) for p in proba]

    out: dict[str, Any] = {
        "n": len(rows),
        "jev_ok": int(ok.sum()),
        "input_tokens": tok,
        "latency_p50_ms": float(np.nanpercentile(lat, 50)),
        "latency_p95_ms": float(np.nanpercentile(lat, 95)),
    }
    is_cal = np.array([i in set(idx["calibration"]) for i in rows.index]) & ok
    is_ev = np.array([i in set(idx["eval"]) for i in rows.index]) & ok
    cal, ev = rows[is_cal], rows[is_ev]
    jp_cal = [p for p, m in zip(jp, is_cal, strict=True) if m]
    jp_ev = [p for p, m in zip(jp, is_ev, strict=True) if m]
    rp_cal = [p for p, m in zip(rp, is_cal, strict=True) if m]
    rp_ev = [p for p, m in zip(rp, is_ev, strict=True) if m]

    # Hybrid: logistic regression on Jev's probabilities + our router's, fit on calibration.
    keys = list(jp[0])

    def feats(j: list[dict[str, float]], r: list[dict[str, float]]) -> np.ndarray:
        return np.nan_to_num(
            np.array(
                [[p[k] for k in keys] + [q[lb] for lb in labels] for p, q in zip(j, r, strict=True)]
            )
        )

    hyb = LogisticRegression(max_iter=5000, C=1.0).fit(feats(jp_cal, rp_cal), cal["route"])
    hp_cal = [
        dict(zip(hyb.classes_, p, strict=True)) for p in hyb.predict_proba(feats(jp_cal, rp_cal))
    ]
    hp_ev = [
        dict(zip(hyb.classes_, p, strict=True)) for p in hyb.predict_proba(feats(jp_ev, rp_ev))
    ]
    for p in hp_cal + hp_ev:
        for lb in labels:
            p.setdefault(lb, 0.0)

    systems = {
        "jev": (jp_cal, jp_ev, jev_route),
        "our_router": (rp_cal, rp_ev, router_route),
        "hybrid": (hp_cal, hp_ev, router_route),
    }
    res: dict[str, Any] = {}
    print("\nEVAL (600 prompts; thresholds chosen on the 600 calibration prompts)")
    for name, (pc, pe, fn) in systems.items():
        if name == "jev":
            argmax = [jev_route(p, 0.5, 0.5) for p in pe]
        else:
            argmax = [max(p, key=lambda k: p[k]) for p in pe]
        res[f"{name}/top-choice"] = score(argmax, ev, sel)
        knobs = tune(lambda a, b, pc=pc, fn=fn: [fn(p, a, b) for p in pc], cal, sel)
        for cap, (a, b) in sorted(knobs.items()):
            s = score([fn(p, a, b) for p in pe], ev, sel)
            s["knobs"] = {"a": a, "b": b}
            res[f"{name}/budget<={cap}"] = s
    s_ev = ev[ev["origin"] == "sprout"]
    for r in ("T1", "T2", "70B", "T3"):
        res[f"always_{r}"] = routing_value(np.array([r] * len(s_ev)), s_ev, sel)
    for k, v in res.items():
        extra = (
            f" macroF1 {v['macro_f1']:.3f} syn-acc {v['synthetic_accuracy']:.3f}"
            if "macro_f1" in v
            else ""
        )
        print(
            f"  {k:24} Q {v['quality']:.4f} Δ4o {v['delta_vs_4o']:+.4f} cost "
            f"{v['cost_ratio']:.3f}x{extra}"
        )
    out["results"] = res
    out["sprout_rows_eval"] = int(len(s_ev))
    d = REPO_ROOT / "runs" / f"jev-router-eval-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    d.mkdir(parents=True)
    (d / "report.json").write_text(json.dumps(out, indent=1, default=str))
    rows.assign(jev=[json.dumps(p) for p in jp]).drop(columns=["_ok"]).to_parquet(
        d / "rows.parquet"
    )
    print(d)


if __name__ == "__main__":
    main()
