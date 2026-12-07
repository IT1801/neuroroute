"""Build the Response and Trace for a finished request."""

from __future__ import annotations

from dataclasses import dataclass

from neuroroute.core.context import Context
from neuroroute.core.contracts.confidence import FAIL_SCORE, PASS_SCORE
from neuroroute.core.contracts.decision import Attempt
from neuroroute.core.contracts.enums import LatencySource, RouterVersion, Status, Tier
from neuroroute.core.contracts.plan import TierChoice
from neuroroute.core.contracts.request import Request
from neuroroute.core.contracts.signals import GateResult, Signals
from neuroroute.core.contracts.trace import Response, Trace
from neuroroute.core.contracts.verdict import ComplexityVerdict
from neuroroute.core.ids import trace_id


@dataclass(frozen=True)
class RunInfo:
    config_sha: str
    git_sha: str
    version: RouterVersion = RouterVersion.V1  # D-036: which router + verifier answered


def finish(
    request: Request,
    ctx: Context,
    info: RunInfo,
    *,
    text: str,
    status: Status,
    passed: bool,
    tier_path: list[Tier],
    final_model: str,
    final_tier: Tier | None,
    attempts: list[Attempt],
    gate: GateResult | None,
    verdict: ComplexityVerdict | None,
    choice: TierChoice | None,
    signals: Signals | None = None,
    alert: str | None = None,
) -> tuple[Response, Trace]:
    estimated = any(
        s.meta.get("latency_source") == LatencySource.ESTIMATED.value for s in ctx.spans
    )
    # Wall-clock, plus (replay) the gap between estimated and measured model latency.
    total_ms = ctx.elapsed_ms() + ctx.estimated_extra_ms
    total_usd = sum(s.usd for s in ctx.spans)
    total_tokens = sum(s.tokens_in + s.tokens_out for s in ctx.spans)
    tid = trace_id()
    degraded = bool(verdict and verdict.degraded)
    resp = Response(
        request_id=request.id,
        text=text,
        status=status,
        confidence=PASS_SCORE if passed else FAIL_SCORE,
        tier_path=tier_path,
        final_model=final_model,
        final_tier=final_tier,
        total_ms=total_ms,
        total_usd=total_usd,
        total_tokens=total_tokens,
        escalations=max(0, len(attempts) - 1),
        degraded=degraded,
        trace_id=tid,
        verifier_reasons=[
            f"{a.tier.name}: {a.confidence.verdict.label.value} - {a.confidence.reason}"
            for a in attempts
            if a.confidence.verdict is not None
        ],
        alert=alert,
        version=info.version,
        mode=ctx.mode,
        latency_estimated=estimated,
        replay_tokens_capped=sum(
            1 for s in ctx.spans if (s.meta.get("replay") or {}).get("tokens_capped")
        ),
    )
    trace = Trace(
        trace_id=tid,
        request_id=request.id,
        tier_path=tier_path,
        final_status=status,
        total_ms=total_ms,
        total_usd=total_usd,
        risk=verdict.risk.value.value if verdict and verdict.risk else None,
        degraded=degraded,
        mode=ctx.mode,
        latency_estimated=estimated,
        request=request,
        gate=gate,
        signals=signals,
        verdict=verdict,
        tier_choice=choice,
        attempts=attempts,
        response=resp,
        spans=list(ctx.spans),
        config_sha=info.config_sha,
        git_sha=info.git_sha,
        version=info.version,
    )
    return resp, trace
