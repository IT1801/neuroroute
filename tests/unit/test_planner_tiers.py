"""Tier selection invariants (docs/06 Rule 8; the user's planner order)."""

from __future__ import annotations

from neuroroute.core.contracts import (
    ComplexityVerdict,
    Graded,
    Risk,
    Tier,
    TierOdds,
    ToolName,
    VisionChoice,
)
from neuroroute.pipeline.planner.tiers import select_tier
from tests.pipeline_fakes import cfg

TH = cfg().thresholds.planner


def verdict(
    risk: Risk | None = Risk.NONE,
    p1: float | None = 0.5,
    p2: float = 0.5,
    tools: dict[ToolName, float] | None = None,
) -> ComplexityVerdict:
    return ComplexityVerdict(
        risk=None if risk is None else Graded[Risk](value=risk, confidence=0.9),
        needs_tools=tools or {},
        tier_odds=None
        if p1 is None
        else TierOdds(p_t1_good=p1, p_t2_good=p2, estimator="t", latency_ms=0),
        estimator="t",
        latency_ms=0,
    )


def test_high_risk_trivial_goes_to_t3() -> None:
    # Risk dominates: a question the router is sure T1 can answer still goes to T3.
    c = select_tier(verdict(Risk.HIGH, p1=1.0, p2=1.0), None, TH)
    assert c.tier is Tier.T3 and c.rule == 1


def test_critical_risk_goes_to_t3() -> None:
    assert select_tier(verdict(Risk.CRITICAL, p1=1.0), None, TH).tier is Tier.T3


def test_unknown_risk_routes_up() -> None:
    c = select_tier(verdict(None, p1=1.0, p2=1.0), None, TH)
    assert c.tier is Tier.T3 and c.rule == 1


def test_risk_checked_before_vision_and_tools() -> None:
    v = VisionChoice(tier=Tier.T2, detail="low", reason="x")
    c = select_tier(verdict(Risk.HIGH, tools={ToolName.CALCULATOR: 0.99}), v, TH)
    assert c.tier is Tier.T3
    assert c.vision == v and c.prefetch == [ToolName.CALCULATOR]


def test_medium_risk_does_not_force_t3() -> None:
    assert select_tier(verdict(Risk.MEDIUM, p1=0.995), None, TH).tier is Tier.T1


def test_vision_uses_vision_router_tier() -> None:
    v = VisionChoice(tier=Tier.T3, detail="high", reason="dense chart")
    c = select_tier(verdict(p1=1.0), v, TH)
    assert c.tier is Tier.T3 and c.rule == 2 and c.vision == v


def test_vision_never_below_t2() -> None:
    v = VisionChoice(tier=Tier.T1, detail="low", reason="bad router")
    assert select_tier(verdict(p1=1.0), v, TH).tier is Tier.T2


def test_tool_need_is_prefetched_but_router_picks_tier() -> None:
    # D-026: a predicted tool no longer forces T2; the router picks the tier.
    tools = {ToolName.CLOCK: 0.9, ToolName.CALCULATOR: 0.6}
    c = select_tier(verdict(p1=1.0, tools=tools), None, TH)
    assert c.tier is Tier.T1 and c.rule == 4
    assert c.prefetch == [ToolName.CLOCK, ToolName.CALCULATOR]  # most likely first
    c = select_tier(verdict(p1=0.0, p2=0.0, tools=tools), None, TH)
    assert c.tier is Tier.T3 and c.prefetch == [ToolName.CLOCK, ToolName.CALCULATOR]


def test_tool_need_goes_to_t2_when_forced() -> None:
    th = TH.model_copy(update={"tools_force_t2": True})
    c = select_tier(
        verdict(p1=1.0, tools={ToolName.CLOCK: 0.9, ToolName.CALCULATOR: 0.6}), None, th
    )
    assert c.tier is Tier.T2 and c.rule == 3
    assert c.prefetch == [ToolName.CLOCK, ToolName.CALCULATOR]


def test_tool_at_threshold_is_not_a_need() -> None:
    t = TH.tool_probability_threshold
    c = select_tier(verdict(p1=1.0, tools={ToolName.CLOCK: t}), None, TH)
    assert c.tier is Tier.T1


def test_two_step_rule() -> None:
    assert select_tier(verdict(p1=0.99, p2=0.0), None, TH).tier is Tier.T1
    assert select_tier(verdict(p1=0.98, p2=0.85), None, TH).tier is Tier.T2
    c = select_tier(verdict(p1=0.98, p2=0.84), None, TH)
    assert c.tier is Tier.T3 and c.rule == 6


def test_estimator_unavailable_routes_up() -> None:
    c = select_tier(verdict(p1=None), None, TH)
    assert c.tier is Tier.T3 and "unavailable" in c.rationale


def test_uncertainty_never_routes_down() -> None:
    # Lowering either probability can only keep or raise the tier.
    grid = [x / 20 for x in range(21)]
    for p1 in grid:
        for p2 in grid:
            base = select_tier(verdict(p1=p1, p2=p2), None, TH).tier
            for q1 in (x for x in grid if x <= p1):
                assert select_tier(verdict(p1=q1, p2=p2), None, TH).tier >= base
