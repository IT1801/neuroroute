"""Tier selection table (docs/03 § Tier selection, as amended by the user's planner order).

First match wins:
  1. risk in `risk_to_t3` (HIGH, CRITICAL) or risk unknown        -> T3
  2. vision input                                                -> VisionRouter's tier
  3. any tool probability > `tool_probability_threshold`        -> T2 + tools,
     only when `tools_force_t2` is true (off since D-026: the router picks the tier)
  4. P(T1 good) >= a                                             -> T1
  5. P(T2 good) >= b                                             -> T2
  6. otherwise, or the estimator is unavailable                  -> T3

Invariants (each has a unit test): risk is checked before difficulty; uncertainty routes
up, never down. Predicted tools above the threshold are prefetched at any tier that
allows tools, whichever rule fired.
"""

from __future__ import annotations

from neuroroute.core.config import PlannerThresholds
from neuroroute.core.contracts.enums import Tier, ToolName
from neuroroute.core.contracts.plan import TierChoice, VisionChoice
from neuroroute.core.contracts.verdict import ComplexityVerdict

RULE_RISK = 1
RULE_VISION = 2
RULE_TOOLS = 3
RULE_T1 = 4
RULE_T2 = 5
RULE_FALLBACK = 6


def predicted_tools(verdict: ComplexityVerdict, th: PlannerThresholds) -> list[ToolName]:
    return sorted(
        (t for t, p in verdict.needs_tools.items() if p > th.tool_probability_threshold),
        key=lambda t: -verdict.needs_tools[t],
    )


def select_tier(
    verdict: ComplexityVerdict, vision: VisionChoice | None, th: PlannerThresholds
) -> TierChoice:
    tools = predicted_tools(verdict, th)

    # 1. Risk dominates. Unknown risk (assessor failed) is treated as high.
    if verdict.risk is None:
        return TierChoice(
            tier=Tier.T3,
            rule=RULE_RISK,
            rationale="risk unknown (risk assessor failed); uncertainty routes up -> T3",
            prefetch=tools,
            vision=vision,
        )
    if verdict.risk.value in th.risk_to_t3:
        return TierChoice(
            tier=Tier.T3,
            rule=RULE_RISK,
            rationale=(
                f"risk={verdict.risk.value} (conf {verdict.risk.confidence:.2f}) "
                "-> T3; risk is checked before difficulty"
            ),
            prefetch=tools,
            vision=vision,
        )

    # 2. Vision input: the VisionRouter picks T2 or T3 (never below T2).
    if vision is not None:
        tier = max(Tier(vision.tier), Tier.T2)
        return TierChoice(
            tier=tier,
            rule=RULE_VISION,
            rationale=f"vision input -> {tier.name} (detail={vision.detail}): {vision.reason}",
            prefetch=tools,
            vision=vision,
        )

    # 3. A predicted tool need (only when configured to force a tier; D-026).
    if tools and th.tools_force_t2:
        probs = ", ".join(f"{t.value}={verdict.needs_tools[t]:.2f}" for t in tools)
        return TierChoice(
            tier=Tier.T2,
            rule=RULE_TOOLS,
            rationale=(f"tool need above {th.tool_probability_threshold} ({probs}) -> T2 + tools"),
            prefetch=tools,
        )

    # 4-6. The trained router's two-step rule.
    odds, knob = verdict.tier_odds, th.router_knob
    if odds is None or knob is None:
        return TierChoice(
            tier=Tier.T3,
            rule=RULE_FALLBACK,
            rationale="estimator unavailable; uncertainty routes up -> T3",
            prefetch=tools,
        )
    if odds.p_t1_good >= knob.a:
        return TierChoice(
            tier=Tier.T1,
            rule=RULE_T1,
            rationale=f"P(T1 good)={odds.p_t1_good:.3f} >= a={knob.a} -> T1",
            prefetch=tools,
        )
    if odds.p_t2_good >= knob.b:
        return TierChoice(
            tier=Tier.T2,
            rule=RULE_T2,
            rationale=(
                f"P(T1 good)={odds.p_t1_good:.3f} < a={knob.a}; "
                f"P(T2 good)={odds.p_t2_good:.3f} >= b={knob.b} -> T2"
            ),
            prefetch=tools,
        )
    return TierChoice(
        tier=Tier.T3,
        rule=RULE_FALLBACK,
        rationale=(
            f"P(T1 good)={odds.p_t1_good:.3f} < a={knob.a}; "
            f"P(T2 good)={odds.p_t2_good:.3f} < b={knob.b} -> T3"
        ),
        prefetch=tools,
    )
