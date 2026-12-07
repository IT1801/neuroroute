"""B2: cost-matched random router (docs/08) — the baseline that tests the estimator.

Copies NeuroRoute's tier counts exactly (not just in expectation) and shuffles which
items get which tier, so only the *assignment* differs from NeuroRoute. Needs a finished
NeuroRoute run for its tier mix; each item is then answered directly by its tier's model.
"""

from __future__ import annotations

import asyncio
from collections import Counter

import numpy as np

from bench.baselines.direct import answer_direct
from bench.core.contracts import BenchItem, ItemOutcome
from bench.core.env import RunEnv


def tier_counts(reference: list[ItemOutcome], env: RunEnv) -> dict[str, int]:
    """Per-tier counts to copy, after mapping tiers the direct path cannot serve (T0)."""
    rr = env.cfg.random_router
    tiers: list[str] = []
    for o in reference:
        if not o.tier_path:
            continue  # pipeline error: no tier to copy; the shortfall is filled below
        t = o.tier_path[-1] if rr.match_on == "final_tier" else o.tier_path[0]
        tiers.append(t if t in env.cfg.tiers else rr.t0_maps_to)
    return dict(Counter(tiers))


def assign(n_items: int, counts: dict[str, int], env: RunEnv) -> list[str]:
    """Exactly `counts[t]` items per tier, in random order. A shortfall goes to the top tier."""
    tiers = [t for t in env.cfg.tiers for _ in range(counts.get(t, 0))]
    tiers += [env.cfg.tiers[-1]] * (n_items - len(tiers))  # uncertainty routes up (D-004)
    rng = np.random.default_rng(env.cfg.random_router.seed)
    return [tiers[i] for i in rng.permutation(n_items)]


async def run_random(
    items: list[BenchItem], reference: list[ItemOutcome], policy: str, env: RunEnv
) -> list[ItemOutcome]:
    plan = assign(len(items), tier_counts(reference, env), env)
    return list(
        await asyncio.gather(
            *(answer_direct(it, t, policy, env) for it, t in zip(items, plan, strict=True))
        )
    )
