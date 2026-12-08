"""Plain-English "What happened" steps for one request (D-027, the UI's story-first view).

Built only from the Trace, so it explains what actually ran; it never re-derives a decision.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from neuroroute.core.contracts.enums import RouterVersion, SpanKind, Status
from neuroroute.core.contracts.trace import Trace

Tone = Literal["ok", "info", "warn", "bad"]

_RULE_WHY = {
    1: "high or unknown risk, so it goes straight to the most capable model",
    2: "it contains an image or video, so a vision-capable model answers",
    3: "a tool looks useful, so the tool-using tier answers",
    4: "the router is confident the small model is good enough",
    5: "the router is confident the mid-size model is good enough",
    6: "the router is not confident a cheaper model is enough",
}
_TIER_NAME = {
    "T0": "instant reply",
    "T1": "small model",
    "T2": "mid-size model",
    "T3": "large model",
}


class Step(BaseModel):
    label: str
    text: str
    detail: str | None = None
    tone: Tone = "info"


def _t(tier: object) -> str:
    """Tier as "T0".."T3" (Tier is an IntEnum, so str() would give "3")."""
    return f"T{int(tier)}" if isinstance(tier, int) else str(tier)


def _model(name: str) -> str:
    return name.split("/", 1)[-1]


def _secs(ms: float) -> str:
    return f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.0f} ms"


def explain(trace: Trace) -> list[Step]:
    steps: list[Step] = []
    req = trace.request

    if req.attachments:
        kinds = sorted({a.mime.split("/")[0] for a in req.attachments if a.mime})
        steps.append(Step(label="Media", text=f"{', '.join(kinds) or 'media'} converted to text"))

    gate = trace.gate
    if gate is not None and gate.hit == "template":
        steps.append(
            Step(
                label="Instant reply",
                text=(
                    f"Recognised as a {gate.intent or 'common'} message: "
                    "answered from a template, no model call"
                ),
                tone="ok",
            )
        )
    elif gate is not None and gate.hit == "cache":
        src = " → ".join(_t(t) for t in gate.source_tier_path) or "an earlier run"
        steps.append(
            Step(
                label="Cache",
                text=f"Same question answered before ({src}): reused, no model call",
                tone="ok",
            )
        )
    else:
        steps.append(Step(label="Cache", text="Not asked before, so it goes through the pipeline"))

    # D-036: in V2 Jev makes the routing call, so the step names it (D-046).
    router = "Router (Jev)" if trace.version is RouterVersion.V2 else "Router"
    v = trace.verdict
    if v is not None:
        if v.risk is None:
            steps.append(
                Step(
                    label="Risk",
                    text="Risk check failed, so it is treated as high risk",
                    tone="warn",
                )
            )
        else:
            level = v.risk.value.value
            tone: Tone = "warn" if level in ("high", "critical") else "info"
            steps.append(
                Step(
                    label="Risk",
                    text=f"{level.capitalize()} risk",
                    detail=f"confidence {v.risk.confidence:.0%}",
                    tone=tone,
                )
            )
        if v.tier_odds is not None:
            o = v.tier_odds
            steps.append(
                Step(
                    label=router,
                    text=(
                        f"{o.p_t1_good:.0%} sure the small model is good enough, "
                        f"{o.p_t2_good:.0%} sure the mid-size model is"
                    ),
                )
            )
        else:
            steps.append(
                Step(label=router, text="Router unavailable, so it routes up", tone="warn")
            )

    tc = trace.tier_choice
    if tc is not None:
        tools = ""
        if tc.prefetch:
            probs = ", ".join(
                f"{t.value} ({v.needs_tools.get(t, 0):.0%})" if v else t.value for t in tc.prefetch
            )
            tools = f"; tools fetched in advance: {probs}"
        steps.append(
            Step(
                label="Decision",
                text=(
                    f"Use the {_TIER_NAME.get(_t(tc.tier), _t(tc.tier))} ({_t(tc.tier)}): "
                    f"{_RULE_WHY.get(tc.rule, '')}{tools}"
                ),
                detail=tc.rationale,
            )
        )

    for i, a in enumerate(trace.attempts):
        spans = [s for s in trace.spans if s.attempt == a.draft.attempt]
        gen_ms = sum(s.duration_ms for s in spans if s.kind is SpanKind.MODEL)
        gen_usd = sum(s.usd for s in spans if s.kind in (SpanKind.MODEL, SpanKind.TOOL))
        used = [f"{r.tool.value} {'✓' if r.ok else '✗'}" for r in a.draft.tool_results]
        steps.append(
            Step(
                label=f"Answer {i + 1}" if len(trace.attempts) > 1 else "Answer",
                text=(
                    f"{_model(a.draft.model)} ({_t(a.tier)}) answered in "
                    f"{_secs(gen_ms)}, ${gen_usd:.4f}"
                ),
                detail=("tools used: " + ", ".join(used)) if used else None,
                tone="bad" if a.draft.error else "info",
            )
        )
        verdict = a.confidence.verdict
        if verdict is not None:
            who = "stand-in (stored score)" if verdict.stand_in else _model(verdict.verifier_model)
            steps.append(
                Step(
                    label="Check",
                    text=f"{who} says {verdict.label.value}",
                    detail=verdict.reason,
                    tone="ok" if verdict.passed else "warn",
                )
            )
        d = a.decision
        if d.action == "escalate":
            steps.append(
                Step(
                    label="Escalate",
                    text=f"Not good enough: try the next tier ({_t(d.next_tier)})",
                    detail=d.reason,
                    tone="warn",
                )
            )
        elif d.status is Status.UNVERIFIED:
            steps.append(
                Step(
                    label="Flagged",
                    text=(
                        "The check failed and there is no higher tier: the answer is returned, "
                        "marked as not verified"
                    ),
                    detail=d.reason,
                    tone="warn",
                )
            )
        elif d.action == "abstain":
            steps.append(
                Step(
                    label="Abstain",
                    text=(
                        "No tier passed the check: the answer is returned flagged as low confidence"
                    ),
                    detail=d.reason,
                    tone="bad",
                )
            )

    r = trace.response
    ok = r.status is Status.OK
    steps.append(
        Step(
            label="Result",
            text=(
                f"{'Answered' if ok else r.status.value.replace('_', ' ').capitalize()} via "
                f"{' → '.join(_t(t) for t in r.tier_path)}: "
                f"${r.total_usd:.4f}, {_secs(r.total_ms)}"
                + (" (estimated)" if r.latency_estimated else "")
            ),
            tone="ok" if ok else ("warn" if r.status is Status.UNVERIFIED else "bad"),
        )
    )
    return steps
