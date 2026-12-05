"""Tool node: run one tool in a span. Never raises: failures become ToolResult(ok=False).

docs/06 Rule 5: the model must be told the tool failed and the request continues.
Agent 2's tools also open their own `tool` span (child of this one, tool-specific meta);
its usd is not billed twice. A tool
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
    None (span still emitted)."""
    name = tool.name.value
    async with ctx.span(
        SpanKind.TOOL, name, node="tools", from_=from_, tool=name, phase=phase
    ) as sp:
        sp.meta["args_sha"] = _args_sha(args)
        if ctx.mode is RunMode.REPLAY:
            if tool.name not in ctx.cfg.runtime.replay.run_tools:
                sp.meta["skipped"] = REPLAY_SKIP_REASON
                return None
            sp.meta["replay_answer_ignores_tool"] = True
        t0 = ctx.clock.monotonic_ms()
        try:
            async with asyncio.timeout(ctx.timeout_s(tool.timeout_ms)):
                res = await tool.run(args, ctx.child(parent=sp.span_id))
        except TimeoutError:
            res = _failed(tool.name, f"timeout after {tool.timeout_ms} ms", ctx, t0)
        except NeuroRouteError as e:
            res = _failed(tool.name, f"{type(e).__name__}: {e}", ctx, t0)
        except Exception as e:  # noqa: BLE001 — contract breach by a tool; recorded, not hidden
            res = _failed(tool.name, f"tool raised {type(e).__name__}: {e}", ctx, t0)
        # Agent 2's tools emit their own child span carrying the call's usd (BaseTool.run);
        # bill here only what no child span billed, so the request total counts it once.
        billed = sum(s.usd for s in ctx.spans if s.parent_id == sp.span_id)
        sp.usd = max(0.0, res.usd - billed)
        sp.ok = res.ok
        sp.error = res.error
        return res


def _failed(name: ToolName, error: str, ctx: Context, t0: float) -> ToolResult:
    return ToolResult(tool=name, ok=False, error=error, latency_ms=ctx.clock.monotonic_ms() - t0)
