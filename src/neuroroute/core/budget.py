"""Budget construction and enforcement helpers (docs/03 § Budget allocation, docs/05).

`Budget` itself is a contract (core/contracts/plan.py). Rules enforced here:
- the budget is cumulative across escalations: escalating lifts the ceilings to the new
  tier's values, never adds them;
- exhaustion is a normal outcome (Status.BUDGET_EXHAUSTED), not an exception.
"""

from __future__ import annotations

from neuroroute.core.config import TiersConfig
from neuroroute.core.contracts.enums import Tier
from neuroroute.core.contracts.plan import Budget


def budget_for(tier: Tier, tiers: TiersConfig) -> Budget:
    t = tiers.tier(tier)
    return Budget(
        max_ms=t.budget.max_ms,
        max_usd=t.budget.max_usd,
        max_tokens=t.budget.max_tokens,
        max_escalations=t.max_escalations,
        enforce_latency=tiers.enforce_latency_budget,
    )


def escalate_budget(budget: Budget, tier: Tier, tiers: TiersConfig) -> None:
    t = tiers.tier(tier)
    budget.raise_to(t.budget.max_ms, t.budget.max_usd, t.budget.max_tokens)


def initial_budget(tiers: TiersConfig) -> Budget:
    """Before routing, the request runs under the cheapest model tier's ceilings."""
    return budget_for(Tier.T1, tiers)


def start_at(budget: Budget, tier: Tier, tiers: TiersConfig) -> None:
    """Planner picked the starting tier: lift ceilings to it and take its escalation limit."""
    escalate_budget(budget, tier, tiers)
    budget.max_escalations = tiers.tier(tier).max_escalations
