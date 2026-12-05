"""Tool node: run one tool in a span. Never raises: failures become ToolResult(ok=False).

docs/06 Rule 5: the model must be told the tool failed and the request continues.
Agent 2's tools open their own `tool` span; it is then the only span for the call. A tool
that raises (breaking its own contract) or times out is converted here, and the span
records the error, so nothing is swallowed silently.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from typing import Any

from neuroroute.core.context import Context
from neuroroute.core.contracts.draft import ToolResult
from neuroroute.core.contracts.enums import RunMode, SpanKind, ToolName
from neuroroute.core.errors import NeuroRouteError
from neuroroute.pipeline.executor.base import Tool

REPLAY_SKIP_REASON = "replay mode: not a free local tool (runtime.yaml replay.run_tools)"


def _args_sha(args: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(args, sort_keys=True, default=str).encode()).hexdigest()[:12]


async def run_tool(
    tool: Tool, args: dict[str, Any], ctx: Context, *, from_: list[str], phase: str
) -> ToolResult | None:
    """Run `tool`. In replay mode only `replay.run_tools` run (their result is shown but the
    stored answer ignores it, meta.replay_answer_ignores_tool); others are skipped and return
    None (span still emitted).

    One span per tool call. A tool that opens its own span (`emits_span`, Agent 2's
    BaseTool: tool-specific meta, its usd) gets this node's edge and phase through
    ctx.span_defaults and no wrapper span is added; otherwise this function opens it."""
    name = tool.name.value
    replay = ctx.mode is RunMode.REPLAY
    if replay and tool.name not in ctx.cfg.runtime.replay.run_tools:
        async with ctx.span(
            SpanKind.TOOL, name, node="tools", from_=from_, tool=name, phase=phase
        ) as sp:
            sp.meta["args_sha"] = _args_sha(args)
            sp.meta["skipped"] = REPLAY_SKIP_REASON
        return None
    extra: dict[str, Any] = {"replay_answer_ignores_tool": True} if replay else {}
    if getattr(tool, "emits_span", False):
        tctx = ctx.child(span_defaults={"from": from_, "phase": phase, **extra})
        return await _call(tool, args, tctx, ctx)
    async with ctx.span(
        SpanKind.TOOL, name, node="tools", from_=from_, tool=name, phase=phase, **extra
    ) as sp:
        sp.meta["args_sha"] = _args_sha(args)
        res = await _call(tool, args, ctx.child(parent=sp.span_id), ctx)
        sp.usd = res.usd
        sp.ok = res.ok
        sp.error = res.error
        return res


async def _call(tool: Tool, args: dict[str, Any], tctx: Context, ctx: Context) -> ToolResult:
    """Never raises: timeouts and contract breaches become ToolResult(ok=False)."""
    t0 = ctx.clock.monotonic_ms()
    try:
        async with asyncio.timeout(ctx.timeout_s(tool.timeout_ms)):
            return await tool.run(args, tctx)
    except TimeoutError:
        return _failed(tool.name, f"timeout after {tool.timeout_ms} ms", ctx, t0)
    except NeuroRouteError as e:
        return _failed(tool.name, f"{type(e).__name__}: {e}", ctx, t0)
    except Exception as e:  # noqa: BLE001 — contract breach by a tool; recorded, not hidden
        return _failed(tool.name, f"tool raised {type(e).__name__}: {e}", ctx, t0)


def _failed(name: ToolName, error: str, ctx: Context, t0: float) -> ToolResult:
    return ToolResult(tool=name, ok=False, error=error, latency_ms=ctx.clock.monotonic_ms() - t0)
