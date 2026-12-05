"""Planner-declared tool prefetch (docs/03, "The honest cost of this choice").

The estimator predicts tool needs before any model runs. The planner calls
`plan_prefetch` to turn those predictions into concrete calls, then `prefetch` runs them
all concurrently in an `asyncio.TaskGroup` and returns their results for the first prompt.

Contract:
- `prefetch` never raises for a tool problem: every call yields exactly one ToolResult,
  in the same order as `calls`; a failed or unregistered tool is `ok=False`.
- Results that the model ends up not using are still returned and their spans kept
  (discarded work is never hidden, CLAUDE.md).
- Latency: max of the tool latencies, not their sum.

Imports only the Tool protocol (providers/tools/base.py), never the registry or impls.

Runtime use (merge): the orchestrator's executor runs the prefetch itself (Agent 1's
runner, tool nodes in a TaskGroup); what it needs from here is the argument builder,
through Agent 1's `PrefetchPlanner` protocol (pipeline/estimator/base.py). That adapter is
`ArgumentPrefetchPlanner` below; `plan_prefetch` / `prefetch` remain for direct callers.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.core.context import Context
from neuroroute.core.contracts.draft import ToolResult
from neuroroute.core.contracts.enums import SpanKind, ToolName
from neuroroute.providers.tools.base import SPAN_NODE, Tool, load_yaml


class PrefetchConfig(BaseModel):
    """The `prefetch:` section of config/base/tools.yaml."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_probability: float = Field(ge=0.0, le=1.0)
    # Regexes that find an arithmetic span in the request text for calculator prefetch;
    # the longest match over all patterns is used (user decision Q-A2-6 (b)).
    calculator_patterns: list[str] = Field(min_length=1)

    @classmethod
    def from_yaml(cls, path: Path) -> PrefetchConfig:
        return cls.model_validate(load_yaml(path)["prefetch"])


class ToolCall(BaseModel):
    model_config = ConfigDict(frozen=True)

    tool: ToolName
    args: dict[str, Any]
    probability: float = Field(ge=0.0, le=1.0)


def _query_args(text: str, cfg: PrefetchConfig) -> dict[str, Any] | None:
    # User decision Q-A2-6 (a): the request text is the query, unmodified.
    return {"query": text}


def extract_arithmetic(text: str, patterns: list[str]) -> str | None:
    """Longest span matched by any pattern, stripped; None when nothing matches."""
    best = ""
    for p in patterns:
        for m in re.finditer(p, text, re.IGNORECASE):
            span = m.group(0).strip()
            if len(span) > len(best):
                best = span
    return best or None


_PERCENT_WORD = re.compile(r"\s*\bpercent\b", re.IGNORECASE)  # the parser knows only "%"


def _calculator_args(text: str, cfg: PrefetchConfig) -> dict[str, Any] | None:
    # User decision Q-A2-6 (b): prefetch only when an arithmetic span is found.
    expr = extract_arithmetic(text, cfg.calculator_patterns)
    if expr is None:
        return None
    return {"expression": _PERCENT_WORD.sub("%", expr)}


# How to build arguments from the request text, per tool; a builder returning None means
# "nothing to prefetch". Tools without a builder (clock) are never prefetched; the model
# can still call them reactively through native function calling.
_ARG_BUILDERS: Mapping[ToolName, Callable[[str, PrefetchConfig], dict[str, Any] | None]] = {
    ToolName.DOC_SEARCH: _query_args,
    ToolName.WEB_SEARCH: _query_args,
    ToolName.CALCULATOR: _calculator_args,
}


def plan_prefetch(
    predictions: Mapping[ToolName, float],
    text: str,
    tools: Mapping[ToolName, Tool],
    cfg: PrefetchConfig,
) -> list[ToolCall]:
    """Calls to prefetch: predicted at ≥ min_probability, registered, prefetch-safe, and with
    an argument builder that found arguments. Highest probability first."""
    calls: list[ToolCall] = []
    for name, p in sorted(predictions.items(), key=lambda kv: (-kv[1], kv[0])):
        tool = tools.get(name)
        builder = _ARG_BUILDERS.get(name)
        if p < cfg.min_probability or tool is None or not tool.prefetch_safe or builder is None:
            continue
        args = builder(text, cfg)
        if args is not None:
            calls.append(ToolCall(tool=name, args=args, probability=p))
    return calls


async def prefetch(
    calls: list[ToolCall], tools: Mapping[ToolName, Tool], ctx: Context
) -> list[ToolResult]:
    """Run every call concurrently; one ToolResult per call, in order."""
    if not calls:
        return []
    async with asyncio.TaskGroup() as tg:
        tasks = [tg.create_task(_run_one(c, tools, ctx.child())) for c in calls]
    return [t.result() for t in tasks]


async def _run_one(call: ToolCall, tools: Mapping[ToolName, Tool], ctx: Context) -> ToolResult:
    tool = tools.get(call.tool)
    if tool is not None:
        return await tool.run(call.args, ctx)
    error = f"tool {call.tool} is not registered"
    meta = {"node": SPAN_NODE, "tool": str(call.tool), "prefetch": True}
    async with ctx.span(SpanKind.TOOL, str(call.tool), meta=meta) as span:
        span.ok = False
        span.error = error
    return ToolResult(tool=call.tool, ok=False, error=error, latency_ms=0.0)


class ArgumentPrefetchPlanner:
    """Agent 1's `PrefetchPlanner` protocol over this module's argument builders.

    `plan_prefetch(query, tools)` gets the tools the tier planner already chose to prefetch
    (P(needed) above thresholds.yaml `tool_probability_threshold`), so `min_probability`
    is not applied again. A tool is returned only if it is in the catalogue (when one is
    given), prefetch-safe, and its builder found arguments (calculator: an arithmetic span,
    user decision Q-A2-6 (b); search tools: the raw query, Q-A2-6 (a)). Pure and fast.
    """

    def __init__(self, cfg: PrefetchConfig, tools: Mapping[ToolName, Tool] | None = None) -> None:
        self._cfg = cfg
        self._tools = tools

    def plan_prefetch(
        self, query: str, tools: Sequence[ToolName]
    ) -> Mapping[ToolName, Mapping[str, Any]]:
        out: dict[ToolName, Mapping[str, Any]] = {}
        for name in tools:
            builder = _ARG_BUILDERS.get(name)
            if builder is None:
                continue
            if self._tools is not None:
                tool = self._tools.get(name)
                if tool is None or not tool.prefetch_safe:
                    continue
            args = builder(query, self._cfg)
            if args is not None:
                out[name] = args
        return out
