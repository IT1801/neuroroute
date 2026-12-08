"""The pipeline, and the only place the escalation loop lives (docs/11).

    ingest -> signals -> T0 probe (cache) -> estimator -> planner -> [tools] -> model
           -> verifier -> confidence -> escalation -> (planner one tier up | response | abstain)

Every stage emits spans with meta.node (docs/14 graph id) and meta.from (predecessors,
critical path first). The request-start record is written first and the trace last, both
to the same sink.

Components arrive through `Services` as protocols; concrete wiring happens only in
`neuroroute.runtime` (the composition root).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from neuroroute.core.budget import escalate_budget, start_at
from neuroroute.core.config import AlertsConfig
from neuroroute.core.context import Context
from neuroroute.core.contracts.decision import Attempt
from neuroroute.core.contracts.enums import Risk, SpanKind, Status, Tier
from neuroroute.core.contracts.graded import Graded
from neuroroute.core.contracts.ingest import IngestResult
from neuroroute.core.contracts.plan import TierChoice, VisionChoice
from neuroroute.core.contracts.request import Request
from neuroroute.core.contracts.signals import GateResult, Signals
from neuroroute.core.contracts.trace import RequestStart, Response, Trace
from neuroroute.core.contracts.verdict import ComplexityVerdict
from neuroroute.core.encoder import QueryEmbedder
from neuroroute.core.errors import NeuroRouteError, NotWired, ReplayMiss
from neuroroute.core.log import get_logger, log_event
from neuroroute.pipeline._estimate import estimate
from neuroroute.pipeline._records import RunInfo, finish
from neuroroute.pipeline.confidence.base import Verifier
from neuroroute.pipeline.confidence.scorer import score
from neuroroute.pipeline.escalation.controller import decide
from neuroroute.pipeline.escalation.policy import best_of
from neuroroute.pipeline.estimator.base import (
    PrefetchPlanner,
    RiskAssessor,
    TierSuccessEstimator,
    ToolPredictor,
    VisionRouter,
)
from neuroroute.pipeline.executor.base import ToolCatalogue
from neuroroute.pipeline.executor.runner import Executor
from neuroroute.pipeline.planner.planner import GENERATE, PrefetchArgs, plan
from neuroroute.pipeline.planner.tiers import select_tier
from neuroroute.pipeline.signals.cache import CacheEntry, ReflexProbe
from neuroroute.providers.models.base import ModelClient

log = get_logger(__name__)
FINAL_MODEL_NONE = "none"  # Response.final_model of an ERROR response


def _alert(best: Attempt, alerts: AlertsConfig) -> str | None:
    """D-034: the user-facing alert when the returned answer did not pass verification."""
    if best.confidence.passed:
        return None
    if not best.draft.text.strip():
        return alerts.no_answer
    v = best.confidence.verdict
    reason = (v.reason if v is not None else best.confidence.reason).strip().rstrip(".")
    return (
        alerts.low_confidence.format(reason=reason) if reason else alerts.low_confidence_no_reason
    )


class SignalsExtractor(Protocol):
    """Stage 2 (Agent 2's SignalExtractor). Opens the stage's one `signals` span. Its output
    goes to Trace.signals only: it does not influence routing (user decision 2026-12-05)."""

    async def extract(self, request: Request, ctx: Context) -> Signals: ...


class Ingestor(Protocol):
    """Agent 3's ingest stage. Emits its own modality/ocr/keyframes/asr spans."""

    async def ingest(self, request: Request, ctx: Context) -> IngestResult: ...


@dataclass(frozen=True)
class Services:
    models: ModelClient
    verifier: Verifier
    tier_estimator: TierSuccessEstimator | None
    risk: RiskAssessor
    tool_predictor: ToolPredictor
    prefetch_planner: PrefetchPlanner
    tools: ToolCatalogue
    vision_router: VisionRouter | None
    ingestor: Ingestor | None
    reflex: ReflexProbe
    info: RunInfo
    embedder: QueryEmbedder | None = None  # embeds the query once (Q-A2-11); None = no embed
    signals: SignalsExtractor | None = None  # None = a bare `signals` span, Trace.signals None
    # D-047: set in the demo's replay runtime, which only answers at T0 (greetings). A T0
    # miss then raises ReplayMiss with this message instead of reaching any model.
    t0_only_miss: str | None = None


class Orchestrator:
    def __init__(self, services: Services) -> None:
        self.s = services
        self.executor = Executor(services.models, services.tools)

    async def run(self, request: Request, ctx: Context) -> Response:
        resp, _ = await self.run_with_trace(request, ctx)
        return resp

    async def run_with_trace(self, request: Request, ctx: Context) -> tuple[Response, Trace]:
        """Run one request. Typed errors (ReplayMiss, NotWired) still write an error trace."""
        await ctx.sink.write_request(
            RequestStart(
                request_id=request.id,
                text=request.text,
                modality=sorted(m.value for m in request.modality),
                started_at=ctx.started_wall,
                mode=ctx.mode,
                version=self.s.info.version,
            )
        )
        try:
            resp, trace = await self._run(request, ctx)
        except NeuroRouteError:
            _, trace = finish(
                request,
                ctx,
                self.s.info,
                text="",
                status=Status.ERROR,
                passed=False,
                tier_path=[],
                final_model=FINAL_MODEL_NONE,
                final_tier=None,
                attempts=[],
                gate=None,
                verdict=None,
                choice=None,
            )
            await ctx.sink.write_trace(trace)
            raise
        await ctx.sink.write_trace(trace)
        return resp, trace

    # ------------------------------------------------------------------ stages

    async def _run(self, request: Request, ctx: Context) -> tuple[Response, Trace]:
        has_att = bool(request.attachments)
        ingest = IngestResult()
        if has_att and self.s.ingestor is not None:
            # The ingestor opens the stage's one `ingest` span (from "input", richer meta).
            ingest = await self.s.ingestor.ingest(request, ctx)
        else:
            async with ctx.span(SpanKind.INGEST, "ingest", node="ingest", from_=["input"]) as sp:
                sp.meta["attachments"] = [a.modality.value for a in request.attachments]
            if has_att:
                raise NotWired("Q-A1-6: attachment ingest (Agent 3) is not wired in this build")

        signals = await self._signals(request, ingest, ctx)

        async with ctx.span(
            SpanKind.CACHE, "reflex", node="cache", from_=["signals"], tier=Tier.T0
        ) as sp:
            gate = await self.s.reflex.probe(request.text, has_att)
            sp.cache_hit = gate.hit is not None
            sp.meta["hit"] = gate.hit
        if gate.hit is not None and gate.text is not None:
            return finish(
                request,
                ctx,
                self.s.info,
                text=gate.text,
                status=Status.OK,
                passed=True,
                tier_path=[Tier.T0],
                final_model=f"t0:{gate.hit}",
                final_tier=Tier.T0,
                attempts=[],
                gate=gate,
                verdict=None,
                choice=None,
                signals=signals,
            )
        if self.s.t0_only_miss is not None:
            raise ReplayMiss(self.s.t0_only_miss)

        verdict = await estimate(
            request.text,
            self.s.risk,
            self.s.tool_predictor,
            self.s.tier_estimator,
            self.s.embedder,
            ctx,
            from_=["cache"],
        )
        vision = await self._vision(request, ingest, verdict, ctx)
        choice = select_tier(verdict, vision, ctx.cfg.thresholds.planner)
        return await self._attempts(request, ingest, gate, verdict, choice, ctx, signals)

    async def _signals(
        self, request: Request, ingest: IngestResult, ctx: Context
    ) -> Signals | None:
        """Stage 2: one `signals` span. Recorded in the trace; never used for routing."""
        from_ = [ingest.last_node]
        if self.s.signals is not None:
            try:
                return await self.s.signals.extract(
                    request, ctx.child(span_defaults={"from": from_})
                )
            except Exception as e:  # noqa: BLE001 — contract breach; recorded on its span + log
                log_event(
                    log,
                    "signal_extraction_failed",
                    request_id=ctx.request_id,
                    error=f"{type(e).__name__}: {e}",
                )
                return None
        async with ctx.span(SpanKind.SIGNALS, "signals", node="signals", from_=from_) as sp:
            sp.meta["chars"] = len(request.text)
        return None

    async def _vision(
        self, request: Request, ingest: IngestResult, verdict: ComplexityVerdict, ctx: Context
    ) -> VisionChoice | None:
        if not ingest.is_vision:
            return None
        if self.s.vision_router is None:
            raise NotWired("Q-A1-6: VisionRouter (Agent 3) is not wired in this build")
        # Unknown risk is passed on as HIGH with zero confidence; the planner sends it to T3.
        risk = verdict.risk or Graded[Risk](value=Risk.HIGH, confidence=0.0)
        asr = [t.text for t in ingest.texts if t.source == "asr"]
        return await self.s.vision_router.choose(
            request, risk, ctx, extra_text="\n".join(asr) if asr else None
        )

    async def _attempts(
        self,
        request: Request,
        ingest: IngestResult,
        gate: GateResult,
        verdict: ComplexityVerdict,
        choice: TierChoice,
        ctx: Context,
        signals: Signals | None = None,
    ) -> tuple[Response, Trace]:
        cfg = ctx.cfg
        tier = Tier(choice.tier)
        start_at(ctx.budget, tier, cfg.tiers)
        pargs: PrefetchArgs = (
            self.s.prefetch_planner.plan_prefetch(request.text, choice.prefetch)
            if choice.prefetch
            else {}
        )
        attempts: list[Attempt] = []
        carry: tuple[str, str] | None = None
        from_planner = ["estimator"]
        rationale = choice.rationale
        while True:
            n = len(attempts)
            actx = ctx.child(attempt=n, tier=tier)
            first_span = len(ctx.spans)
            async with actx.span(
                SpanKind.PLANNER, "planner", node="planner", from_=from_planner, rule=choice.rule
            ) as sp:
                p = plan(tier, n, choice, cfg, self.s.tools, rationale, pargs)
                est = p.estimate()
                sp.meta.update(
                    rationale=p.rationale,
                    nodes=[x.id for x in p.nodes],
                    prefetch=[t.value for t in p.prefetch],
                    est_usd=est.usd,
                    est_ms=est.ms,
                )
            draft = await self.executor.execute(p, request.text, ingest, carry, actx)
            gen_node = p.node(GENERATE).graph_node
            t0 = ctx.clock.monotonic_ms()
            v = await self.s.verifier.verify(request.text, ingest, draft, gen_node, actx)
            async with actx.span(
                SpanKind.CONFIDENCE, "confidence", node="confidence", from_=["verifier"]
            ) as sp:
                report = score(draft, v, ctx.clock.monotonic_ms() - t0)
                sp.meta.update(
                    passed=report.passed,
                    reason=report.reason,
                    stand_in=v.stand_in,
                    hard_fails=report.hard_fails,
                )
            next_est = None
            if tier < Tier.T3:
                next_est = plan(
                    Tier(tier + 1), n + 1, choice, cfg, self.s.tools, "", pargs
                ).estimate()
            async with actx.span(
                SpanKind.ESCALATION, "escalation", node="escalation", from_=["confidence"]
            ) as sp:
                decision = decide(report, tier, n, ctx.budget, next_est, cfg.tiers)
                sp.meta.update(
                    decision=decision.action,
                    reason=decision.reason,
                    status=decision.status.value if decision.status else None,
                )
            attempts.append(
                Attempt(
                    tier=tier,
                    plan_rationale=p.rationale,
                    draft=draft,
                    confidence=report,
                    decision=decision,
                    span_ids=[s.span_id for s in ctx.spans[first_span:]],
                )
            )
            if decision.action != "escalate" or decision.next_tier is None:
                break
            prev = tier
            tier = Tier(decision.next_tier)
            escalate_budget(ctx.budget, tier, cfg.tiers)
            carry = (
                (draft.text, v.reason) if cfg.tiers.prompts.carry_forward and draft.text else None
            )
            from_planner = ["escalation"]
            rationale = f"escalated {prev.name} -> {tier.name}: verifier said {v.reason}"

        best = best_of(attempts)
        status = decision.status or Status.ERROR
        if status is Status.UNVERIFIED and not best.draft.text.strip():
            # D-032: "unverified" means an answer is returned. With no answer at all (every
            # generation failed) it is a hard failure, so it abstains as before (D-010).
            status = Status.LOW_CONFIDENCE
        risk = verdict.risk.value.value if verdict.risk else None
        await self._maybe_cache(request, best, status, [a.tier.name for a in attempts], risk, ctx)
        return finish(
            request,
            ctx,
            self.s.info,
            text=best.draft.text,
            status=status,
            passed=best.confidence.passed,
            tier_path=[a.tier for a in attempts],
            final_model=best.draft.model,
            final_tier=best.tier,
            attempts=attempts,
            gate=gate,
            verdict=verdict,
            choice=choice,
            signals=signals,
            alert=_alert(best, cfg.tiers.alerts),
        )

    async def _maybe_cache(
        self,
        request: Request,
        best: Attempt,
        status: Status,
        tier_path: list[str],
        risk: str | None,
        ctx: Context,
    ) -> None:
        """Only verifier-PASSed answers with known, non-HIGH/CRITICAL risk are cached."""
        reflex = self.s.reflex
        if status is not Status.OK or not best.confidence.passed or reflex.cache is None:
            return
        if not reflex.cacheable(bool(request.attachments)) or not reflex.servable_risk(risk):
            return
        v = best.confidence.verdict
        await reflex.cache.store(
            CacheEntry(
                key=reflex.key(request.text),
                query=request.text,
                answer=best.draft.text,
                tier_path=tier_path,
                verifier_model=v.verifier_model if v else "",
                verifier_reason=best.confidence.reason,
                mode=ctx.mode.value,
                risk=risk,
                request_id=request.id,
                created_at=ctx.clock.wall_ms(),
            )
        )
