"""The Tool protocol (docs/03, docs/09) and the shared run wrapper every tool uses.

Contract for callers of `Tool.run`:

- Never raises for a tool-level problem. Bad arguments, a timeout, a provider error or a
  bug inside the tool all come back as `ToolResult(ok=False, error=...)` (docs/06 Rule 5),
  so the model can be told the tool failed and the request continues. Only cancellation
  (`asyncio.CancelledError`, e.g. from a TaskGroup) propagates.
- Emits exactly one span per call: kind=tool, name=<tool>, meta.node="tools",
  meta.tool=<tool>, meta.args_sha=<hash of the arguments>, ok/error set on failure.
- The timeout is `min(timeout_ms, ctx.remaining_ms())` (the request deadline, core/context.py).
  A call made after the deadline fails immediately without running.

Deviation from docs/09: `cost_usd` and `timeout_ms` are instance attributes read from
config/base/tools.yaml, not ClassVars, because docs/06 Rule 6 requires timeouts to come
from config.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar, Protocol

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from neuroroute.core.context import Context
from neuroroute.core.contracts.draft import ToolResult
from neuroroute.core.contracts.enums import SpanKind, ToolName
from neuroroute.core.errors import ConfigError, ToolFailure

_MS_PER_S = 1000.0
_ARGS_SHA_CHARS = 16  # display length of the args hash in span meta, not a tunable
SPAN_NODE = "tools"  # UI node id agreed with Agent 4 (docs/14)


class Tool(Protocol):
    name: ClassVar[ToolName]
    schema: ClassVar[dict[str, Any]]  # {"name", "description", "parameters": JSON schema}

    @property
    def cost_usd(self) -> float: ...

    @property
    def timeout_ms(self) -> int: ...

    @property
    def prefetch_safe(self) -> bool: ...

    async def run(self, args: dict[str, Any], ctx: Context) -> ToolResult: ...


class ToolSettings(BaseModel):
    """Per-tool keys shared by every entry in config/base/tools.yaml."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool
    timeout_ms: int = Field(gt=0)
    cost_usd: float = Field(ge=0.0)
    prefetch_safe: bool


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a config YAML file into a dict; malformed or missing files fail at boot."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    return data


def args_sha(args: dict[str, Any]) -> str:
    blob = json.dumps(args, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:_ARGS_SHA_CHARS]


def remaining_ms(ctx: Context) -> float:
    """Milliseconds left before the request deadline (thin helper over ctx.remaining_ms())."""
    return ctx.remaining_ms()


class BaseTool(ABC):
    """Shared `run`: validation, span, timeout, and error → ToolResult conversion.

    Subclasses set `name`, `schema`, `args_model` and implement `_execute`, raising
    `ToolFailure` for expected failures.
    """

    name: ClassVar[ToolName]
    schema: ClassVar[dict[str, Any]]
    args_model: ClassVar[type[BaseModel]]
    # `run` opens the call's one span; the executor adds none (pipeline/executor/nodes/tool.py).
    emits_span: ClassVar[bool] = True

    def __init__(self, settings: ToolSettings) -> None:
        self._settings = settings

    @property
    def cost_usd(self) -> float:
        return self._settings.cost_usd

    @property
    def timeout_ms(self) -> int:
        return self._settings.timeout_ms

    @property
    def prefetch_safe(self) -> bool:
        return self._settings.prefetch_safe

    @abstractmethod
    async def _execute(self, args: Any, ctx: Context) -> Any: ...

    def _span_meta(self, value: Any) -> dict[str, Any]:
        """Extra span meta derived from a successful value (override per tool)."""
        return {}

    async def run(self, args: dict[str, Any], ctx: Context) -> ToolResult:
        meta = {"node": SPAN_NODE, "tool": str(self.name), "args_sha": args_sha(args)}
        start = ctx.clock.monotonic_ms()
        async with ctx.span(SpanKind.TOOL, str(self.name), meta=meta) as span:
            span.usd = self.cost_usd
            value: Any = None
            error: str | None = None
            budget_ms = float(self.timeout_ms)
            budget_ms = min(budget_ms, remaining_ms(ctx))
            try:
                if budget_ms <= 0:
                    raise ToolFailure("request deadline already passed")
                parsed = self.args_model.model_validate(args)
                async with asyncio.timeout(budget_ms / _MS_PER_S):
                    value = await self._execute(parsed, ctx)
            except ValidationError as exc:
                error = f"invalid arguments: {_validation_summary(exc)}"
            except TimeoutError:
                error = f"timed out after {budget_ms:.0f} ms"
            except ToolFailure as exc:
                error = str(exc)
            except Exception as exc:  # a tool bug must still reach the model as data
                error = f"internal error: {type(exc).__name__}: {exc}"
            latency_ms = ctx.clock.monotonic_ms() - start
            if error is not None:
                span.ok = False
                span.error = error
                return ToolResult(
                    tool=self.name, ok=False, error=error, latency_ms=latency_ms, usd=self.cost_usd
                )
            span.meta.update(self._span_meta(value))
            return ToolResult(
                tool=self.name, ok=True, value=value, latency_ms=latency_ms, usd=self.cost_usd
            )


def _validation_summary(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"]) or "<args>"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)
