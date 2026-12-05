"""Stage 4 contracts: ExecutionPlan, PlanNode, Budget (docs/09 § Stage 4), VisionChoice.

Additions beyond docs/09:
- `VisionChoice`: the VisionRouter's answer (contract agreed with Agent 3).
- `TierChoice`: which planner rule fired, for the trace.
- `PlanNode.graph_node`: the DAG-UI node id (docs/14) the node's spans carry.
- `ExecutionPlan.vision`, `.prefetch`, `.offer_tools`, `.max_tool_rounds`.
- `Budget.enforce_latency`: latency budgets are reported but only enforced when set.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from neuroroute.core.contracts.enums import SpanKind, TierField, ToolName


class VisionChoice(BaseModel):
    model_config = ConfigDict(frozen=True)

    tier: TierField  # T2 or T3
    detail: Literal["low", "high"]
    reason: str


class TierChoice(BaseModel):
    """The planner's tier decision and the rule (1-6) that produced it."""

    model_config = ConfigDict(frozen=True)

    tier: TierField
    rule: int
    rationale: str
    prefetch: list[ToolName] = Field(default_factory=list)
    vision: VisionChoice | None = None


class CostEstimate(BaseModel):
    model_config = ConfigDict(frozen=True)

    usd: float = 0.0
    ms: float = 0.0


class PlanNode(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    kind: SpanKind
    name: str  # model id or tool name
    graph_node: str  # docs/14 node id: small, medium, tools, verifier, ...
    depends_on: list[str] = Field(default_factory=list)
    args: dict[str, Any] = Field(default_factory=dict)
    timeout_ms: int
    est_usd: float
    est_ms: float
    optional: bool = False


class ExecutionPlan(BaseModel):
    model_config = ConfigDict(frozen=True)

    tier: TierField
    nodes: list[PlanNode]
    output_node: str
    verifier_node: str | None = None
    self_consistency_k: int = 1
    rationale: str
    attempt: int = 0
    vision: VisionChoice | None = None
    prefetch: list[ToolName] = Field(default_factory=list)
    offer_tools: bool = False
    max_tool_rounds: int = 0

    @model_validator(mode="after")
    def _invariants(self) -> ExecutionPlan:
        ids = {n.id for n in self.nodes}
        if len(ids) != len(self.nodes):
            raise ValueError("plan node ids must be unique")
        if self.output_node not in ids:
            raise ValueError(f"output_node {self.output_node!r} not in plan")
        if self.verifier_node is not None and self.verifier_node not in ids:
            raise ValueError(f"verifier_node {self.verifier_node!r} not in plan")
        deps = {n.id: n.depends_on for n in self.nodes}
        for d in deps.values():
            missing = set(d) - ids
            if missing:
                raise ValueError(f"unknown dependencies {sorted(missing)}")
        _assert_acyclic(deps)
        return self

    def node(self, node_id: str) -> PlanNode:
        return next(n for n in self.nodes if n.id == node_id)

    def estimate(self) -> CostEstimate:
        return CostEstimate(usd=sum(n.est_usd for n in self.nodes), ms=_critical_ms(self))


def _assert_acyclic(deps: dict[str, list[str]]) -> None:
    state: dict[str, int] = {}

    def visit(n: str) -> None:
        if state.get(n) == 1:
            raise ValueError(f"plan has a cycle through {n!r}")
        if state.get(n) == 2:
            return
        state[n] = 1
        for d in deps[n]:
            visit(d)
        state[n] = 2

    for n in deps:
        visit(n)


def _critical_ms(plan: ExecutionPlan) -> float:
    memo: dict[str, float] = {}

    def finish(n: str) -> float:
        if n not in memo:
            node = plan.node(n)
            memo[n] = node.est_ms + max((finish(d) for d in node.depends_on), default=0.0)
        return memo[n]

    return max((finish(n.id) for n in plan.nodes), default=0.0)


class Budget(BaseModel):
    """Per-request budget, cumulative across escalations (docs/03 § Budget allocation).

    Escalation raises the ceilings to the new tier's budget; it never adds them up.
    `spent_ms` is wall-clock since the request started (set by Context), not a span sum.
    """

    model_config = ConfigDict(frozen=False)

    max_ms: float
    max_usd: float
    max_tokens: int
    max_escalations: int
    enforce_latency: bool = False
    spent_ms: float = 0.0
    spent_usd: float = 0.0
    spent_tokens: int = 0

    def remaining_ms(self) -> float:
        return self.max_ms - self.spent_ms

    def remaining_usd(self) -> float:
        return self.max_usd - self.spent_usd

    def allows(self, est: CostEstimate) -> bool:
        ms_ok = (not self.enforce_latency) or est.ms <= self.remaining_ms()
        return ms_ok and est.usd <= self.remaining_usd()

    def debit(self, usd: float, tokens: int) -> None:
        self.spent_usd += usd
        self.spent_tokens += tokens

    def raise_to(self, max_ms: float, max_usd: float, max_tokens: int) -> None:
        """Escalation: lift each ceiling to the new tier's value (never lowers, never sums)."""
        self.max_ms = max(self.max_ms, max_ms)
        self.max_usd = max(self.max_usd, max_usd)
        self.max_tokens = max(self.max_tokens, max_tokens)
