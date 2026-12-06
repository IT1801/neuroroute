"""Stage 7: stop, escalate or abstain (docs/04, amended by the user's PASS/FAIL design).

    PASS                                  -> terminate (ok)
    FAIL at T3, top_tier_fail = flag      -> terminate (unverified): T3's answer, flagged (D-032)
    FAIL at T3, top_tier_fail = abstain   -> abstain (low_confidence): T3's answer, flagged (D-010)
    FAIL, escalations used up             -> terminate (escalation_limit)
    FAIL, next tier would exceed budget   -> terminate (budget_exhausted)
    FAIL otherwise                        -> escalate one tier (T1 -> T2 -> T3)

The diminishing-returns rule of docs/04 needs a numeric score and does not apply to a
binary verdict. Budget is cumulative: the check uses the next tier's ceilings, not a sum.
"""

from __future__ import annotations

from neuroroute.core.config import TiersConfig
from neuroroute.core.contracts.confidence import ConfidenceReport
from neuroroute.core.contracts.decision import Decision
from neuroroute.core.contracts.enums import Status, Tier
from neuroroute.core.contracts.plan import Budget, CostEstimate


def decide(
    report: ConfidenceReport,
    tier: Tier,
    escalations_so_far: int,
    budget: Budget,
    next_estimate: CostEstimate | None,
    tiers: TiersConfig,
) -> Decision:
    if report.passed:
        return Decision(action="terminate", status=Status.OK, reason=f"PASS: {report.reason}")

    why = "; ".join([*report.hard_fails, report.reason]) if report.hard_fails else report.reason
    if tier >= Tier.T3 and tiers.top_tier_fail == "flag":
        return Decision(
            action="terminate",
            status=Status.UNVERIFIED,
            reason=f"FAIL at T3, nothing left to escalate to; answer returned unverified: {why}",
        )
    if tier >= Tier.T3:
        return Decision(
            action="abstain",
            status=Status.LOW_CONFIDENCE,
            reason=f"FAIL at T3, nothing left to escalate to: {why}",
        )
    if escalations_so_far >= budget.max_escalations:
        return Decision(
            action="terminate",
            status=Status.ESCALATION_LIMIT,
            reason=f"FAIL and max_escalations={budget.max_escalations} reached: {why}",
        )
    nxt = Tier(tier + 1)
    if next_estimate is not None:
        projected = budget.model_copy()
        t = tiers.tier(nxt).budget
        projected.raise_to(t.max_ms, t.max_usd, t.max_tokens)
        if not projected.allows(next_estimate):
            return Decision(
                action="terminate",
                status=Status.BUDGET_EXHAUSTED,
                reason=f"FAIL but {nxt.name} would exceed the request budget: {why}",
            )
    return Decision(action="escalate", next_tier=nxt, reason=f"FAIL -> {nxt.name}: {why}")
