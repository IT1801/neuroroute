"""Stage 4: turn a tier into an ExecutionPlan DAG (docs/03).

Shape for every model tier:

    [tool:<name> ...]  (parallel prefetch, T2/T3 only)  ->  generate  ->  verify

The verifier runs at every tier (user decision), cross-family per models.yaml
`verification.by_generator_role` (vision answers: `verification.vision_role`).
Per-node cost/latency estimates come from config (pre-flight budget checks only).

Prefetch arguments (Q-A1-4) come from a `PrefetchPlanner` (Agent 2's argument builder when
wired). Only tools it returns arguments for are prefetched; the arguments ride on the tool
node as `args["tool_args"]`. Unwired, `QueryPrefetchPlanner` applies the user's rule:
doc_search / web_search get the raw query, nothing else is prefetched.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from neuroroute.core.config import Config, RoleConfig
from neuroroute.core.contracts.enums import SpanKind, Tier, ToolName
from neuroroute.core.contracts.model import Usage
from neuroroute.core.contracts.plan import ExecutionPlan, PlanNode, TierChoice
from neuroroute.core.pricing import usd_for
from neuroroute.pipeline.executor.base import ToolCatalogue

GENERATE = "generate"
VERIFY = "verify"
TOOL_PREFIX = "tool:"
TOOL_ARGS = "tool_args"  # PlanNode.args key holding a prefetched tool's arguments

PrefetchArgs = Mapping[ToolName, Mapping[str, Any]]

# User decision (Q-A1-4): these tools are prefetched with the raw query as {"query": ...}.
RAW_QUERY_TOOLS = (ToolName.DOC_SEARCH, ToolName.WEB_SEARCH)


class QueryPrefetchPlanner:
    """Default PrefetchPlanner when none is wired: raw query for search tools only."""

    def plan_prefetch(self, query: str, tools: Sequence[ToolName]) -> PrefetchArgs:
        return {t: {"query": query} for t in tools if t in RAW_QUERY_TOOLS}


def verifier_role(cfg: Config, generator_role: str, vision: bool) -> str:
    v = cfg.models.verification
    return v.vision_role if vision else v.by_generator_role[generator_role]


def _model_estimate(cfg: Config, role: RoleConfig) -> tuple[float, float]:
    est = cfg.tiers.plan_estimate
    usage = Usage(prompt_tokens=est.tokens_in, completion_tokens=est.tokens_out)
    usd = usd_for(usage, role.price_in_per_mtok, role.price_out_per_mtok)
    return usd, role.latency.estimate_ms(est.tokens_out)


def plan(
    tier: Tier,
    attempt: int,
    choice: TierChoice,
    cfg: Config,
    tools: ToolCatalogue,
    rationale: str,
    prefetch_args: PrefetchArgs | None = None,
) -> ExecutionPlan:
    """`prefetch_args`: from PrefetchPlanner; a wanted tool without arguments is not prefetched."""
    tcfg = cfg.tiers.tier(tier)
    vision = choice.vision is not None
    nodes: list[PlanNode] = []

    prefetch: list[ToolName] = []
    if tcfg.tools.prefetch:
        pargs = prefetch_args or {}
        prefetch = [t for t in choice.prefetch if t in tools and t in pargs]
    for name in prefetch:
        tool = tools[name]
        nodes.append(
            PlanNode(
                id=f"{TOOL_PREFIX}{name.value}",
                kind=SpanKind.TOOL,
                name=name.value,
                graph_node="tools",
                args={TOOL_ARGS: dict(pargs[name])},
                timeout_ms=tool.timeout_ms,
                est_usd=tool.cost_usd,
                est_ms=cfg.tiers.plan_estimate.tool_ms,
                optional=True,
            )
        )

    role = cfg.models.role(tcfg.role)
    g_usd, g_ms = _model_estimate(cfg, role)
    graph_node = tcfg.vision_graph_node if vision and tcfg.vision_graph_node else tcfg.graph_node
    nodes.append(
        PlanNode(
            id=GENERATE,
            kind=SpanKind.MODEL,
            name=role.model,
            graph_node=graph_node,
            depends_on=[n.id for n in nodes],
            args={"role": tcfg.role},
            timeout_ms=role.timeout_ms,
            est_usd=g_usd,
            est_ms=g_ms,
        )
    )

    v_role_name = verifier_role(cfg, tcfg.role, vision)
    v_role = cfg.models.role(v_role_name)
    v_usd, v_ms = _model_estimate(cfg, v_role)
    nodes.append(
        PlanNode(
            id=VERIFY,
            kind=SpanKind.VERIFIER,
            name=v_role.model,
            graph_node="verifier",
            depends_on=[GENERATE],
            args={"role": v_role_name},
            timeout_ms=v_role.timeout_ms,
            est_usd=v_usd,
            est_ms=v_ms,
        )
    )

    return ExecutionPlan(
        tier=tier,
        nodes=nodes,
        output_node=GENERATE,
        verifier_node=VERIFY,
        rationale=rationale,
        attempt=attempt,
        vision=choice.vision,
        prefetch=prefetch,
        # D-032: with offer_only_when_predicted, tools are offered only when the estimator
        # predicted one (choice.prefetch); otherwise the model answers in one call.
        offer_tools=tcfg.tools.offer_native
        and (bool(choice.prefetch) or not tcfg.tools.offer_only_when_predicted),
        max_tool_rounds=tcfg.tools.max_rounds,
    )
