"""B0 always-large (T3) and B1 always-small (T1): every item to one tier's model."""

from __future__ import annotations

import asyncio

from bench.baselines.direct import answer_direct
from bench.core.contracts import BenchItem, ItemOutcome
from bench.core.env import RunEnv


async def run_always(
    items: list[BenchItem], tier: str, policy: str, env: RunEnv
) -> list[ItemOutcome]:
    return list(await asyncio.gather(*(answer_direct(it, tier, policy, env) for it in items)))
