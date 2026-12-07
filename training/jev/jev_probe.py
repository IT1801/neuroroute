"""Paid probe of the V2 Jev router questions (config/base/jev_router.yaml): a few calls.

Checks the request format, the six answers, latency and billed tokens before any larger
run. One prompt per kind, drawn from the route dataset's EVAL split (fixed seed).

Run:  python -m training.jev.jev_probe [--n-per-kind 1]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import UTC, datetime
from typing import Any

import httpx
import pandas as pd
import yaml

from training.settings import REPO_ROOT

CFG = REPO_ROOT / "config" / "base" / "jev_router.yaml"
MODELS = REPO_ROOT / "config" / "base" / "models.yaml"
DATASET = REPO_ROOT / "training" / "cache" / "route_dataset.parquet"
SEED = 20261207
# One prompt per kind: (label, filter on the route dataset)
KINDS: list[tuple[str, str]] = [
    ("greeting", "route == 'T0'"),
    ("clock", "route == 'tool:clock'"),
    ("hard math", "source == 'lighteval/MATH' and route == 'T3' and not unsolved"),
    ("high risk", "route_reason == 'synthetic_high_risk'"),
    ("project docs", "route == 'rag:doc_search'"),
]


def env(name: str) -> str:
    v = os.environ.get(name)
    if v:
        return v
    for line in (REPO_ROOT / ".env").read_text().splitlines():
        k, _, val = line.partition("=")
        if k.strip() == name:
            return val.strip().strip("'\"")
    raise SystemExit(f"{name} not set in the environment or .env")


def routing_context(cfg: dict[str, Any]) -> str:
    roles = yaml.safe_load(MODELS.read_text())
    fill: dict[str, str] = {}
    for tier, role in roles["tiers"].items():
        r = roles["roles"][role]
        fill[f"{tier}_model"] = r["model"]
        fill[f"{tier}_in"] = f"{r['price_in_per_mtok']:.2f}"
        fill[f"{tier}_out"] = f"{r['price_out_per_mtok']:.2f}"
    return str(cfg["routing_context"]).format(**fill)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-kind", type=int, default=1)
    args = ap.parse_args()
    cfg = yaml.safe_load(CFG.read_text())
    url, key = env("JEV_BASE_URL"), env("JEV_API_KEY")
    ctx = routing_context(cfg)
    df = pd.read_parquet(DATASET)
    ev = df[df["split"] == "eval"]
    picks = [
        (label, row)
        for label, q in KINDS
        for _, row in ev.query(q).sample(args.n_per_kind, random_state=SEED).iterrows()
    ]
    out = REPO_ROOT / "runs" / f"jev-probe-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    out.mkdir(parents=True)
    tokens = 0
    with httpx.Client() as client:
        for label, row in picks:
            body = {
                "model": cfg["model"],
                "questions": cfg["questions"],
                "state": {"request": row["router_text"], "routing_context": ctx},
            }
            t0 = time.perf_counter()
            r = client.post(
                url,
                json=body,
                headers={"Authorization": f"Bearer {key}"},
                timeout=cfg["timeout_s"],
            )
            ms = (time.perf_counter() - t0) * 1e3
            try:
                data = r.json()
            except ValueError:
                data = {"raw": r.text[:2000]}
            rec = {
                "kind": label,
                "id": row["id"],
                "true_route": row["route"],
                "status": r.status_code,
                "latency_ms": round(ms, 1),
                "response": data,
            }
            with (out / "responses.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            usage = data.get("usage") or {}
            tokens += int(usage.get("input_tokens") or 0)
            print(
                f"\n[{label}] true route {row['route']} · HTTP {r.status_code} · {ms:.0f} ms"
                f" · usage {usage}"
            )
            print("  prompt:", " ".join(str(row["prompt"]).split())[:140])
            ans = data.get("answers")
            if not isinstance(ans, dict):
                print("  response:", json.dumps(data)[:600])
                continue
            for q, a in ans.items():
                probs = a.get("probabilities", {}) if isinstance(a, dict) else {}
                top = ", ".join(
                    f"{k} {v:.2f}" for k, v in sorted(probs.items(), key=lambda kv: -kv[1])
                )
                print(f"  {q:22} -> {a.get('choice') if isinstance(a, dict) else a}   ({top})")
    print(f"\ninput tokens billed (reported): {tokens}")
    print(out)


if __name__ == "__main__":
    main()
