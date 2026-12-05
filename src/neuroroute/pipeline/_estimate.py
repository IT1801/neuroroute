"""Stage 3 runner: embed once, then risk, tool need and tier odds in parallel (TaskGroup).

The query is embedded ONCE with the shared ONNX TextEncoder (Q-A2-11; `embed` span) and the
vector goes to all three components. If embedding fails, each component gets None and the
verdict is marked degraded ("embed failed: ...").

Each component gets its own `estimator` span. A component that raises is recorded on its
span (ok=False), the verdict is marked degraded with the reason, and the planner routes up
(unknown risk -> T3; no tier odds -> T3; no tool prediction -> no prefetch). This is the
docs/09 contract "estimate() never raises".
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

from neuroroute.core.context import Context
from neuroroute.core.contracts.enums import Risk, SpanKind, ToolName
from neuroroute.core.contracts.graded import Graded
from neuroroute.core.contracts.verdict import ComplexityVerdict, RiskAssessment, TierOdds
from neuroroute.core.encoder import QueryEmbedder, QueryEmbedding
from neuroroute.core.log import get_logger, log_event
from neuroroute.pipeline.estimator.base import RiskAssessor, TierSuccessEstimator, ToolPredictor

T = TypeVar("T")
log = get_logger(__name__)


async def _guarded(
    name: str, fn: Callable[[], Awaitable[T]], ctx: Context, from_: list[str]
) -> tuple[T | None, str | None]:
    try:
        async with ctx.span(SpanKind.ESTIMATOR, name, node="estimator", from_=from_) as sp:
            out = await fn()
            sp.meta["result"] = _summary(out)
            return out, None
    except Exception as e:  # noqa: BLE001 — degrade and route up; recorded on the span + log
        log_event(
            log,
            "estimator_component_failed",
            request_id=ctx.request_id,
            component=name,
            error=f"{type(e).__name__}: {e}",
        )
        return None, f"{name} failed: {type(e).__name__}: {e}"


def _summary(out: object) -> object:
    if isinstance(out, Graded):
        return {"value": str(out.value), "confidence": out.confidence}
    if isinstance(out, TierOdds):
        return {"p_t1_good": out.p_t1_good, "p_t2_good": out.p_t2_good}
    if isinstance(out, QueryEmbedding):
        return {"encoder": out.encoder, "dim": int(out.vector.shape[0]), "chars": len(out.text)}
    if isinstance(out, dict):
        return {str(k): v for k, v in out.items()}
    return str(out)


async def estimate(
    text: str,
    risk: RiskAssessor,
    tools: ToolPredictor,
    tier: TierSuccessEstimator | None,
    embedder: QueryEmbedder | None,
    ctx: Context,
    from_: list[str],
) -> ComplexityVerdict:
    t0 = ctx.clock.monotonic_ms()
    emb: QueryEmbedding | None = None
    e_err: str | None = None
    if embedder is not None:
        emb, e_err = await _guarded("embed", lambda: embedder.embed(text, ctx), ctx, from_)

    async def no_tier() -> TierOdds | None:
        return None

    async with asyncio.TaskGroup() as tg:
        r_task = tg.create_task(
            _guarded("risk", lambda: risk.assess(text, ctx, embedding=emb), ctx, from_)
        )
        t_task = tg.create_task(
            _guarded("tool_predictor", lambda: tools.predict(text, ctx, embedding=emb), ctx, from_)
        )
        o_task = tg.create_task(
            _guarded("tier_heads", lambda: tier.predict(text, ctx, embedding=emb), ctx, from_)
            if tier is not None
            else _guarded("tier_heads", no_tier, ctx, from_)
        )
    risk_out, r_err = r_task.result()
    tools_out, t_err = t_task.result()
    odds, o_err = o_task.result()
    reasons = [e for e in (e_err, r_err, t_err, o_err) if e]
    if isinstance(risk_out, RiskAssessment) and risk_out.degraded:
        reasons += [f"risk degraded: {r}" for r in risk_out.degraded_reasons] or ["risk degraded"]
    if tier is None:
        reasons.append("tier estimator not wired")
    needs: dict[ToolName, float] = dict(tools_out) if tools_out else {}
    risk_val: Graded[Risk] | None = risk_out
    return ComplexityVerdict(
        risk=risk_val,
        needs_tools=needs,
        tier_odds=odds,
        estimator=odds.estimator if odds is not None else "none",
        latency_ms=ctx.clock.monotonic_ms() - t0,
        degraded=bool(reasons),
        degraded_reasons=reasons,
    )
