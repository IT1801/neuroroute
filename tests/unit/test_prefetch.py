from __future__ import annotations

import time
from collections.abc import Mapping

import pytest

from neuroroute.core.contracts.enums import ToolName
from neuroroute.pipeline.planner.prefetch import (
    ArgumentPrefetchPlanner,
    PrefetchConfig,
    ToolCall,
    extract_arithmetic,
    plan_prefetch,
    prefetch,
)
from neuroroute.providers.tools.base import Tool
from tests.fakes_detection import CONFIG, SleepTool, make_ctx

CFG = PrefetchConfig.from_yaml(CONFIG / "tools.yaml").model_copy(update={"min_probability": 0.5})


def _tools(delay_s: float = 0.0) -> Mapping[ToolName, Tool]:
    return {
        ToolName.DOC_SEARCH: SleepTool(ToolName.DOC_SEARCH, delay_s),
        ToolName.WEB_SEARCH: SleepTool(ToolName.WEB_SEARCH, delay_s),
        ToolName.CALCULATOR: SleepTool(ToolName.CALCULATOR, delay_s),
        ToolName.CLOCK: SleepTool(ToolName.CLOCK, delay_s),
    }


def test_config_loads() -> None:
    assert 0.0 <= PrefetchConfig.from_yaml(CONFIG / "tools.yaml").min_probability <= 1.0


def test_plan_filters_and_orders() -> None:
    preds = {
        ToolName.DOC_SEARCH: 0.6,
        ToolName.WEB_SEARCH: 0.9,
        ToolName.CALCULATOR: 0.99,  # no arithmetic span in the text -> skipped
        ToolName.CLOCK: 0.95,  # no argument builder
        ToolName.HTTP_GET: 0.2,  # below threshold
    }
    calls = plan_prefetch(preds, "who won", _tools(), CFG)
    assert [c.tool for c in calls] == [ToolName.WEB_SEARCH, ToolName.DOC_SEARCH]
    assert calls[0].args == {"query": "who won"}


async def test_prefetch_runs_in_parallel_and_keeps_order() -> None:
    tools = _tools(delay_s=0.2)
    calls = [
        ToolCall(tool=ToolName.WEB_SEARCH, args={"query": "a"}, probability=0.9),
        ToolCall(tool=ToolName.DOC_SEARCH, args={"query": "b"}, probability=0.8),
    ]
    t0 = time.monotonic()
    results = await prefetch(calls, tools, make_ctx())
    elapsed = time.monotonic() - t0
    assert elapsed < 0.35  # concurrent: ~max, not sum (0.4)
    assert [r.tool for r in results] == [ToolName.WEB_SEARCH, ToolName.DOC_SEARCH]
    assert [r.value for r in results] == [{"query": "a"}, {"query": "b"}]


async def test_unregistered_tool_is_failed_result_with_span() -> None:
    ctx = make_ctx()
    calls = [ToolCall(tool=ToolName.HTTP_GET, args={}, probability=0.9)]
    (res,) = await prefetch(calls, _tools(), ctx)
    assert not res.ok and "not registered" in (res.error or "")
    assert ctx.spans[-1].ok is False and ctx.spans[-1].meta["node"] == "tools"


async def test_empty() -> None:
    assert await prefetch([], _tools(), make_ctx()) == []


@pytest.mark.parametrize(
    ("text", "expr"),
    [
        ("what's 15% of $240 for the tip", "15% of $240"),
        ("my rent is 1800 + 10% now", "1800 + 10%"),
        ("compute (1200 * 1.08) / 12 please", "(1200 * 1.08) / 12"),
        ("what is 18.5 percent of 3,420", "18.5% of 3,420"),
        ("is 2^20 bigger than a million", "2^20"),
        ("I owe 345 - 278 dollars", "345 - 278"),
    ],
)
def test_calculator_prefetch_extracts_span(text: str, expr: str) -> None:
    calls = plan_prefetch({ToolName.CALCULATOR: 0.9}, text, _tools(), CFG)
    assert [c.args for c in calls] == [{"expression": expr}]


@pytest.mark.parametrize(
    "text", ["my appointment is on 2026-12-05", "pages 3-4 please", "how tall is Everest"]
)
def test_calculator_not_prefetched_without_arithmetic(text: str) -> None:
    assert extract_arithmetic(text, CFG.calculator_patterns) is None
    assert plan_prefetch({ToolName.CALCULATOR: 0.9}, text, _tools(), CFG) == []


async def test_extracted_spans_parse_in_the_real_calculator() -> None:
    from neuroroute.providers.tools.impls.calculator import CalculatorTool
    from neuroroute.providers.tools.registry import ToolsConfig

    calc = CalculatorTool(ToolsConfig.from_yaml(CONFIG / "tools.yaml").calculator)
    for text, want in [("what's 15% of $240", 36), ("rent 1800 + 10% now", 1980)]:
        (call,) = plan_prefetch({ToolName.CALCULATOR: 0.9}, text, {ToolName.CALCULATOR: calc}, CFG)
        res = await calc.run(call.args, make_ctx())
        assert res.ok and res.value["result"] == want


def test_argument_planner_adapts_to_agent1_protocol() -> None:
    """Agent 1's PrefetchPlanner: plan_prefetch(query, tools) -> {tool: args}."""
    tools = _tools()
    unsafe = SleepTool(ToolName.WEB_SEARCH, 0.0, safe=False)
    planner = ArgumentPrefetchPlanner(CFG, {**tools, ToolName.WEB_SEARCH: unsafe})
    out = planner.plan_prefetch(
        "what is 15% of 240 per our docs",
        [ToolName.CALCULATOR, ToolName.DOC_SEARCH, ToolName.WEB_SEARCH, ToolName.CLOCK],
    )
    assert out == {
        ToolName.CALCULATOR: {"expression": "15% of 240"},
        ToolName.DOC_SEARCH: {"query": "what is 15% of 240 per our docs"},
    }  # web_search not prefetch-safe here; clock has no argument builder
    assert ArgumentPrefetchPlanner(CFG).plan_prefetch("no maths", [ToolName.CALCULATOR]) == {}
