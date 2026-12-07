"""Model node: one ModelClient call per attempt, each attempt in its own span, bounded retry.

Used for generation (kind=model) and verification (kind=verifier). The span records tokens,
cost and, for replay, the ESTIMATED latency (`ctx.set_estimated_latency`).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from neuroroute.core.context import Context
from neuroroute.core.contracts.enums import SpanKind
from neuroroute.core.contracts.model import Completion, Prompt
from neuroroute.core.errors import TimeoutError_
from neuroroute.core.log import get_logger, log_event
from neuroroute.core.resilience.retry import with_retry
from neuroroute.providers.models.base import ModelClient

_log = get_logger(__name__)


async def call_model(
    models: ModelClient,
    prompt: Prompt,
    ctx: Context,
    *,
    kind: SpanKind,
    node: str,
    from_: list[str],
    timeout_ms: float,
    **meta: Any,
) -> Completion:
    """Call the model with retries. Raises the last ProviderError if every attempt fails."""

    async def once(retry: int) -> Completion:
        async with ctx.span(
            kind, prompt.model, node=node, from_=from_, role=prompt.role, retry=retry, **meta
        ) as sp:
            try:
                async with asyncio.timeout(ctx.timeout_s(timeout_ms)):
                    c = await models.complete(prompt, ctx)
            except TimeoutError as e:
                raise TimeoutError_(f"{prompt.model} exceeded {timeout_ms} ms") from e
            sp.tokens_in = c.usage.prompt_tokens
            sp.tokens_out = c.usage.completion_tokens
            sp.usd = c.usd
            sp.meta["finish_reason"] = c.finish_reason
            sp.meta["provider_model"] = c.model
            if c.usage_estimated:
                sp.meta["usage_estimated"] = True
                log_event(
                    _log, "usage_estimated", level=logging.WARNING,
                    request_id=ctx.request_id, model=prompt.model,
                    tokens_in=c.usage.prompt_tokens, tokens_out=c.usage.completion_tokens,
                )  # fmt: skip
            if c.tool_calls:
                sp.meta["tool_calls"] = [t.name for t in c.tool_calls]
            if c.logprob_stats is not None:
                sp.meta["logprobs"] = c.logprob_stats.model_dump()
            if c.replay is not None:
                sp.meta["replay"] = {
                    "sprout_key": c.replay.sprout_key,
                    "sprout_column": c.replay.sprout_column,
                    "matched_exactly": c.replay.matched_exactly,
                    "tokens_capped": c.replay.tokens_capped,
                    "tokens_out_stored": c.replay.tokens_out_stored,
                }
            if c.latency_estimated and c.latency_ms is not None:
                ctx.set_estimated_latency(sp, c.latency_ms)
            return c

    return await with_retry(once, ctx.cfg.runtime.retry)
