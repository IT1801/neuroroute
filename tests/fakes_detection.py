"""Test fakes for Agent 2's modules: clock, context factory, encoders, tools, web backend."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

from neuroroute.core.context import Context
from neuroroute.core.contracts.draft import ToolResult
from neuroroute.core.contracts.enums import ToolName
from neuroroute.core.contracts.request import Request
from neuroroute.core.errors import ToolFailure
from neuroroute.pipeline.estimator.heuristic import LoadedEncoder
from neuroroute.providers.tools.impls.web_search import WebHit
from tests.pipeline_fakes import ctx_for

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "base"
FIXED_NOW = datetime(2026, 12, 5, 9, 30, 0, tzinfo=UTC)


class FakeClock:
    """core/clock.py Clock: wall time is fixed (FIXED_NOW); monotonic time is real, so
    measured latencies stay meaningful."""

    def __init__(self, now: datetime = FIXED_NOW) -> None:
        self._now = now

    def monotonic_ms(self) -> float:
        return time.monotonic() * 1e3

    def wall_ms(self) -> float:
        return self._now.timestamp() * 1e3


def make_ctx(
    deadline_in_s: float | None = None, client_hints: dict[str, str] | None = None
) -> Context:
    req = Request(id="r_test", text="", received_at=0.0, client_hints=client_hints or {})
    deadline_ms = None if deadline_in_s is None else deadline_in_s * 1e3
    return ctx_for(req, deadline_ms=deadline_ms, clock=FakeClock())


def loaded(encoder: object | None, reason: str = "") -> LoadedEncoder:
    """Wrap a fake encoder the way the composition root wraps the shared one."""
    return LoadedEncoder(encoder, 100, reason)


class AxisEncoder:
    """Deterministic encoder: one dimension per axis word (counted when present) plus a
    constant bias dimension, L2-normalized. Lets tests control cosine similarity."""

    def __init__(self, axes: Sequence[str], bias: float = 0.1) -> None:
        self.axes = list(axes)
        self.bias = bias
        self.calls = 0

    def encode(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        out = []
        for t in texts:
            words = t.lower().split()
            v = [float(words.count(a)) for a in self.axes] + [self.bias]
            n = math.sqrt(sum(x * x for x in v))
            out.append([x / n for x in v])
        return out


class BrokenEncoder(AxisEncoder):
    """Works while indexing examples, then fails on every request."""

    def __init__(self, axes: Sequence[str], fail_after: int = 1) -> None:
        super().__init__(axes)
        self.fail_after = fail_after

    def encode(self, texts: list[str]) -> list[list[float]]:
        if self.calls >= self.fail_after:
            raise RuntimeError("encoder exploded")
        return super().encode(texts)


class SlowEncoder(AxisEncoder):
    def __init__(self, axes: Sequence[str], delay_s: float) -> None:
        super().__init__(axes)
        self.delay_s = delay_s

    def encode(self, texts: list[str]) -> list[list[float]]:
        if self.calls >= 1:
            time.sleep(self.delay_s)
        return super().encode(texts)


class FakeWebBackend:
    """Same answer for every ddgs backend, unless `per_backend` overrides one: a list of hits,
    or a string to raise as ToolFailure."""

    def __init__(
        self,
        hits: list[WebHit] | None = None,
        error: str | None = None,
        delay_s: float = 0.0,
        per_backend: dict[str, list[WebHit] | str] | None = None,
    ) -> None:
        self.hits = hits or []
        self.error = error
        self.delay_s = delay_s
        self.per_backend = per_backend or {}
        self.calls: list[tuple[str, str]] = []  # (backend, query)

    def search(self, query: str, max_results: int, timeout_s: float, backend: str) -> list[WebHit]:
        self.calls.append((backend, query))
        if self.delay_s:
            time.sleep(self.delay_s)
        answer = self.per_backend.get(backend)
        if isinstance(answer, str):
            raise ToolFailure(answer)
        if answer is not None:
            return answer[:max_results]
        if self.error:
            raise ToolFailure(self.error)
        return self.hits[:max_results]


class SleepTool:
    """A Tool that sleeps, for prefetch concurrency tests."""

    name: ClassVar[ToolName] = ToolName.DOC_SEARCH
    schema: ClassVar[dict[str, Any]] = {"name": "doc_search", "parameters": {"type": "object"}}

    def __init__(self, name: ToolName, delay_s: float, safe: bool = True) -> None:
        self._name = name
        self.delay_s = delay_s
        self._safe = safe
        self.calls: list[dict[str, Any]] = []

    @property
    def cost_usd(self) -> float:
        return 0.0

    @property
    def timeout_ms(self) -> int:
        return 10_000

    @property
    def prefetch_safe(self) -> bool:
        return self._safe

    async def run(self, args: dict[str, Any], ctx: Context) -> ToolResult:
        self.calls.append(args)
        await asyncio.sleep(self.delay_s)
        return ToolResult(tool=self._name, ok=True, value=args, latency_ms=self.delay_s * 1000)
