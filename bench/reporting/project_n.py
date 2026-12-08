"""PROJECTION, not a result: how wide the pilot's intervals would be at a larger n, and what
running the rest of the frozen set would cost.

    uv run python -m bench.reporting.project_n --per-source 75 --remaining 260 \
        --run B0=runs/bench-public-pilot-20261207T130607Z:scores_regraded.jsonl:B0_always_T3 \
        --run V1=runs/bench-public-pilot-20261207T130607Z:scores_regraded.jsonl:neuroroute \
        --run V2=runs/bench-public-pilot-v2strict-20261207T131940Z:scores.jsonl:neuroroute_v2

Each bootstrap resample draws `--per-source` items per dataset, with replacement, from the
pilot's measured items of that dataset (paired: the same draw for every policy), so the
point estimates stay the pilot's and only the interval widths change. This assumes the
unrun prompts behave like the pilot's 10 per dataset, which they need not; the real run
is the only test. Resamples, seed and level are the benchmark's (bench.yaml `stats`).

Cost: the pilot's billed $ per prompt per policy, plus its judge $ per graded answer, times
`--remaining` prompts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

BENCH_YAML = Path("config/environments/bench.yaml")


def _rows(spec: str) -> tuple[str, dict[str, dict[str, object]], Path]:
    name, rest = spec.split("=", 1)
    run, scores, policy = rest.split(":")
    rows = [json.loads(x) for x in (Path(run) / scores).read_text().splitlines() if x.strip()]
    return name, {str(r["item_id"]): r for r in rows if r["policy"] == policy}, Path(run)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", required=True, help="NAME=RUN_DIR:SCORES:POLICY")
    ap.add_argument("--per-source", type=int, required=True)
    ap.add_argument("--remaining", type=int, required=True)
    ap.add_argument("--ref", default="B0", help="reference policy for the deltas")
    args = ap.parse_args()
    st = yaml.safe_load(BENCH_YAML.read_text())["bench"]["stats"]
    rng = np.random.default_rng(st["bootstrap_seed"])
    lo_q, hi_q = (1 - st["ci_level"]) / 2, 1 - (1 - st["ci_level"]) / 2

    runs = [_rows(s) for s in args.run]
    items = sorted(set.intersection(*(set(r) for _, r, _ in runs)))
    sources = sorted({str(runs[0][1][i]["source"]) for i in items})
    by_src = {s: [i for i in items if runs[0][1][i]["source"] == s] for s in sources}
    score = {n: np.array([float(r[i]["score"]) for i in items]) for n, r, _ in runs}
    pos = {i: k for k, i in enumerate(items)}

    shape = (st["bootstrap_resamples"], args.per_source)
    draws = np.concatenate(
        [
            np.array([pos[i] for i in by_src[s]])[rng.integers(0, len(by_src[s]), size=shape)]
            for s in sources
        ],
        axis=1,
    )
    n_target = args.per_source * len(sources)
    print(f"PROJECTION at n={n_target} ({args.per_source} per dataset) from n={len(items)}")
    print("| Policy | Quality [projected 95 % CI] | vs ref [projected 95 % CI] |")
    print("|---|---|---|")
    ref = score[args.ref]
    for name, s in score.items():
        m = s[draws].mean(axis=1)
        mlo, mhi = np.quantile(m, lo_q), np.quantile(m, hi_q)
        line = f"| {name} | {s.mean():.3f} [{mlo:.3f}, {mhi:.3f}] |"
        if name != args.ref:
            d = (s - ref)[draws].mean(axis=1)
            dlo, dhi = np.quantile(d, lo_q), np.quantile(d, hi_q)
            line += f" {s.mean() - ref.mean():+.3f} [{dlo:+.3f}, {dhi:+.3f}] |"
        else:
            line += " — |"
        print(line)

    print(f"\nCost to run the remaining {args.remaining} prompts (pilot $ per prompt):")
    total = 0.0
    for name, r, run in runs:
        per = float(np.mean([float(x["usd"]) for x in r.values()]))
        spend = json.loads((run / "report.json").read_text())["spend"]
        n_policies = len(json.loads((run / "report.json").read_text())["policies"])
        judge = float(spend["judge_usd"]) / (len(r) * n_policies)
        cost = (per + judge) * args.remaining
        total += cost
        print(f"  {name}: ${per * 1e3:.2f}/1k answers + ${judge * 1e3:.2f}/1k judge -> ${cost:.2f}")
    print(f"  total: ${total:.2f}")


if __name__ == "__main__":
    main()
