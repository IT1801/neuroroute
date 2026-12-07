"""Send one item straight to one tier's model, no pipeline. Shared by B0, B1 and B2.

REPLAY: SPROUT's stored answer and SPROUT judge score; cost from stored token counts and
models.yaml prices; latency ESTIMATED. LIVE: a real OpenRouter call graded by the judge;
cost as billed; latency measured (for a cached response, the original call's latency).
"""

from __future__ import annotations

from bench.core.contracts import BenchItem, ItemOutcome
from bench.core.env import RunEnv
from bench.core.settings import Mode
from bench.runners.judge import grade


async def answer_direct(item: BenchItem, tier: str, policy: str, env: RunEnv) -> ItemOutcome:
    role = env.role_for(tier)
    base = {"item_id": item.id, "policy": policy, "source": item.source, "tier_path": [tier]}
    if env.mode is Mode.REPLAY:
        a = item.stored[tier]
        return ItemOutcome(
            **base,
            score=a.score,
            answer=a.text,
            usd=env.stored_usd(role, a),
            latency_ms=env.estimated_ms(role, a),
            latency_estimated=True,
            tokens_capped=env.tokens_out(a)[1],
            error=None if a.score is not None else "no stored SPROUT score",
        )

    client, judge = env.require_live()
    r = env.models.roles[role]
    rec = await client.chat(
        r.model,
        item.prompt,
        env.cfg.live.answer_max_tokens,
        (r.price_in_per_mtok, r.price_out_per_mtok),
    )
    if not rec.ok:
        return ItemOutcome(
            **base,
            score=None,
            usd=0.0,
            latency_ms=float("nan"),
            latency_estimated=False,
            status="error",
            error=rec.error,
        )
    score, err = await grade(judge, item, rec.text)
    return ItemOutcome(
        **base,
        score=score,
        answer=rec.text,
        usd=rec.cost_usd or 0.0,
        latency_ms=rec.latency_ms if rec.latency_ms is not None else float("nan"),
        latency_estimated=False,
        error=err or None,
    )
