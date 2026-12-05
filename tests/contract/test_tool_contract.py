"""Contract suite for every registered Tool (docs/06 Rule 8): same checks for each impl."""

from __future__ import annotations

from typing import Any

import pytest

from neuroroute.core.contracts.draft import ToolResult
from neuroroute.core.contracts.enums import SpanKind, ToolName
from neuroroute.providers.tools.base import Tool
from neuroroute.providers.tools.impls.web_search import WebHit
from neuroroute.providers.tools.registry import ToolRegistry, ToolsConfig, build_registry
from tests.fakes_detection import CONFIG, ROOT, FakeWebBackend, make_ctx

CFG = ToolsConfig.from_yaml(CONFIG / "tools.yaml")
VALID_ARGS: dict[ToolName, dict[str, Any]] = {
    ToolName.CALCULATOR: {"expression": "15% of 240"},
    ToolName.CLOCK: {"operation": "now", "timezone": "Asia/Kolkata"},
    ToolName.DOC_SEARCH: {"query": "escalation"},
    ToolName.WEB_SEARCH: {"query": "anything"},
}


def _registry() -> ToolRegistry:
    hits = [WebHit(title="t", url="https://example.com", snippet="s")]
    return build_registry(CFG, ROOT, web_backend=FakeWebBackend(hits=hits))


REGISTRY = _registry()
TOOLS = list(REGISTRY.tools.values())
IDS = [str(t.name) for t in TOOLS]


def test_all_four_tools_registered() -> None:
    assert set(REGISTRY.tools) == set(VALID_ARGS)


@pytest.mark.parametrize("tool", TOOLS, ids=IDS)
def test_schema_is_function_declaration(tool: Tool) -> None:
    s = tool.schema
    assert s["name"] == str(tool.name)
    assert isinstance(s["description"], str) and s["description"]
    params = s["parameters"]
    assert params["type"] == "object"
    assert set(params["required"]) <= set(params["properties"])


@pytest.mark.parametrize("tool", TOOLS, ids=IDS)
def test_settings_come_from_config(tool: Tool) -> None:
    section = getattr(CFG, str(tool.name))
    assert tool.timeout_ms == section.timeout_ms
    assert tool.cost_usd == section.cost_usd
    assert tool.prefetch_safe == section.prefetch_safe


@pytest.mark.parametrize("tool", TOOLS, ids=IDS)
async def test_valid_call_succeeds_with_one_span(tool: Tool) -> None:
    ctx = make_ctx()
    res = await tool.run(VALID_ARGS[tool.name], ctx)
    assert isinstance(res, ToolResult) and res.ok, res.error
    assert res.tool is tool.name and res.latency_ms >= 0.0
    (span,) = ctx.spans
    assert span.kind is SpanKind.TOOL and span.name == str(tool.name) and span.ok
    assert span.meta["node"] == "tools" and span.meta["tool"] == str(tool.name)


@pytest.mark.parametrize("tool", TOOLS, ids=IDS)
@pytest.mark.parametrize("args", [{}, {"bogus": 1}, {"query": 3, "expression": None}])
async def test_bad_args_return_failed_result(tool: Tool, args: dict[str, Any]) -> None:
    ctx = make_ctx()
    res = await tool.run(args, ctx)
    assert not res.ok and res.error
    assert ctx.spans[-1].ok is False and ctx.spans[-1].error == res.error


@pytest.mark.parametrize("tool", TOOLS, ids=IDS)
async def test_past_deadline_fails_without_running(tool: Tool) -> None:
    ctx = make_ctx(deadline_in_s=-1.0)
    res = await tool.run(VALID_ARGS[tool.name], ctx)
    assert not res.ok and "deadline" in (res.error or "")


def test_function_schemas() -> None:
    schemas = REGISTRY.function_schemas([ToolName.CALCULATOR])
    assert [s["name"] for s in schemas] == ["calculator"]
    assert len(REGISTRY.function_schemas()) == len(TOOLS)


def test_disabled_tools_are_not_registered() -> None:
    cfg = CFG.model_copy(
        update={"web_search": CFG.web_search.model_copy(update={"enabled": False})}
    )
    reg = build_registry(cfg, ROOT, web_backend=FakeWebBackend())
    assert ToolName.WEB_SEARCH not in reg.tools
