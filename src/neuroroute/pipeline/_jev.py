"""One Jev call in one span, with a timeout (docs/06: every external call gets both).

Used by V2's router (pipeline/estimator/jev.py) and verifier
(pipeline/confidence/signals/jev_verifier.py). No retry: on failure the caller degrades
(router: route to T3; verifier: the LLM verifier checks the answer). User decision
2026-12-07.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from neuroroute.core.context import Context
from neuroroute.core.contracts.enums import SpanKind
from neuroroute.core.contracts.jev import JevCall, JevReply
from neuroroute.core.contracts.model import Usage
from neuroroute.core.errors import TimeoutError_
from neuroroute.core.pricing import usd_for
from neuroroute.providers.jev.base import JevClient


async def call_jev(
    client: JevClient,
    call: JevCall,
    ctx: Context,
    *,
    kind: SpanKind,
    node: str,
    from_: list[str],
    timeout_ms: float,
    price_in_per_mtok: float,
    annotate: Callable[[JevReply], dict[str, Any]] | None = None,
    **meta: Any,
) -> JevReply:
    """`annotate(reply)` adds the caller's reading of the reply (e.g. the verdict) to the
    span; a ProviderError it raises marks the span failed, like a failed call."""
    async with ctx.span(kind, call.model, node=node, from_=from_, jev=True, **meta) as sp:
        try:
            async with asyncio.timeout(ctx.timeout_s(timeout_ms)):
                reply = await client.ask(call)
        except TimeoutError as e:
            raise TimeoutError_(f"{call.model} exceeded {timeout_ms} ms") from e
        sp.tokens_in = reply.input_tokens
        sp.usd = usd_for(Usage(prompt_tokens=reply.input_tokens), price_in_per_mtok, 0.0)
        sp.meta["answers"] = {
            q: {"choice": a.choice, "probabilities": a.probabilities}
            for q, a in reply.answers.items()
        }
        if annotate is not None:
            sp.meta.update(annotate(reply))
        return reply
