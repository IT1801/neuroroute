"""V2 router: Jev answers the six routing questions in ONE call (D-035, D-036).

The orchestrator runs risk, tool need and tier odds as three components in parallel. In V2
all three read the same Jev reply: the first to ask makes the call (`ctx.once`), the
others await it. If the call fails, all three raise, the verdict is degraded and the
planner routes to T3 (D-004; user decision 2026-12-07: 1.5 s timeout, no retry).

Mapping (config/base/jev_router.yaml `pipeline`, the rules evaluated offline):
  risk        P(high) + P(critical) >= risk_t3_probability -> HIGH (CRITICAL if it is the
              larger of the two); otherwise the most likely of none / low / medium
  tools       doc lookup -> doc_search, current time/date -> clock, live web info ->
              web_search, computation -> calculator (the planner forces T2 when one is
              above the threshold: V2 sets tools_force_t2)
  tier odds   P(T1 good) = P(trivial) + P(simple); P(T2 good) = that + P(moderate)
"""

from __future__ import annotations

from typing import ClassVar

from neuroroute.core.config import Config, JevConnection, JevRouterConfig
from neuroroute.core.context import Context
from neuroroute.core.contracts.enums import Risk, SpanKind, ToolName
from neuroroute.core.contracts.graded import Graded
from neuroroute.core.contracts.jev import JevCall, JevReply
from neuroroute.core.contracts.verdict import TierOdds
from neuroroute.core.encoder import QueryEmbedding
from neuroroute.pipeline._jev import call_jev
from neuroroute.providers.jev.base import JevClient

MEMO_KEY = "jev-router"
ESTIMATOR_NAME = "jev-v2"
LOW_RISKS = (Risk.NONE, Risk.LOW, Risk.MEDIUM)
# Jev question -> (option, tool). Order is the evaluated rule order.
TOOL_QUESTIONS: tuple[tuple[str, str, ToolName], ...] = (
    ("needs_document_lookup", "yes", ToolName.DOC_SEARCH),
    ("needs_fresh_data", "current_time_or_date", ToolName.CLOCK),
    ("needs_fresh_data", "live_web_info", ToolName.WEB_SEARCH),
    ("needs_computation", "yes", ToolName.CALCULATOR),
)


def routing_context(router: JevRouterConfig, cfg: Config) -> str:
    """The disclosure of our tier models and prices, filled from models.yaml."""
    fill: dict[str, str] = {}
    for tier, role_name in cfg.models.tiers.items():
        role = cfg.models.role(role_name)
        fill[f"{tier}_model"] = role.model
        fill[f"{tier}_in"] = f"{role.price_in_per_mtok:.2f}"
        fill[f"{tier}_out"] = f"{role.price_out_per_mtok:.2f}"
    return router.routing_context.format(**fill)


class JevRouter:
    """Makes the one Jev routing call per request; the three adapters below share it."""

    def __init__(
        self, client: JevClient, router: JevRouterConfig, conn: JevConnection, context: str
    ) -> None:
        self.client = client
        self.cfg = router
        self.conn = conn
        self.context = context

    async def reply(self, text: str, ctx: Context) -> JevReply:
        async def ask() -> JevReply:
            return await call_jev(
                self.client,
                JevCall(
                    model=self.cfg.model,
                    questions=self.cfg.questions,
                    state={"request": text, "routing_context": self.context},
                ),
                ctx,
                kind=SpanKind.ESTIMATOR,
                node="estimator",
                from_=["cache"],
                timeout_ms=self.cfg.pipeline.timeout_ms,
                price_in_per_mtok=self.conn.price_in_per_mtok,
                component="jev-router",
            )

        return await ctx.once(MEMO_KEY, ask)


class JevRiskAssessor:
    def __init__(self, router: JevRouter) -> None:
        self.router = router

    async def assess(
        self, text: str, ctx: Context, embedding: QueryEmbedding | None = None
    ) -> Graded[Risk]:
        r = await self.router.reply(text, ctx)
        p_high, p_crit = r.p("risk", Risk.HIGH.value), r.p("risk", Risk.CRITICAL.value)
        if p_high + p_crit >= self.router.cfg.pipeline.risk_t3_probability:
            value = Risk.CRITICAL if p_crit > p_high else Risk.HIGH
            return Graded[Risk](value=value, confidence=min(1.0, p_high + p_crit))
        best = max(LOW_RISKS, key=lambda k: r.p("risk", k.value))
        return Graded[Risk](value=best, confidence=r.p("risk", best.value))


class JevToolPredictor:
    def __init__(self, router: JevRouter) -> None:
        self.router = router

    async def predict(
        self, text: str, ctx: Context, embedding: QueryEmbedding | None = None
    ) -> dict[ToolName, float]:
        r = await self.router.reply(text, ctx)
        return {tool: r.p(q, opt) for q, opt, tool in TOOL_QUESTIONS}


class JevTierEstimator:
    name: ClassVar[str] = ESTIMATOR_NAME

    def __init__(self, router: JevRouter) -> None:
        self.router = router

    async def predict(
        self, text: str, ctx: Context, embedding: QueryEmbedding | None = None
    ) -> TierOdds:
        t0 = ctx.clock.monotonic_ms()
        r = await self.router.reply(text, ctx)
        return TierOdds(
            p_t1_good=r.p("difficulty", "trivial", "simple"),
            p_t2_good=r.p("difficulty", "trivial", "simple", "moderate"),
            estimator=f"{ESTIMATOR_NAME}:{self.router.cfg.model}",
            latency_ms=ctx.clock.monotonic_ms() - t0,
        )
