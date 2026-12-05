"""Per-request state (docs/06 Rule 4). No globals: everything a stage needs arrives here.

`ctx.span()` is the only way to record work. On exit the span gets its duration, is appended
to `ctx.spans`, debits the budget and is written to the sink immediately (docs/14: the UI
tails spans as they finish). An exception marks the span `ok=False` and re-raises.

Replay latency: a span whose work has no real latency (a replayed model answer) is given an
ESTIMATED duration with `ctx.set_estimated_latency(span, ms)`. Its `duration_ms` is then the
estimate, `meta.latency_source` is "estimated" and `meta.measured_ms` keeps the real time.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from neuroroute.core.clock import Clock
from neuroroute.core.config import Config
from neuroroute.core.contracts.enums import LatencySource, RunMode, SpanKind, Tier
from neuroroute.core.contracts.plan import Budget
from neuroroute.core.contracts.request import Request
from neuroroute.core.contracts.trace import Span
from neuroroute.core.errors import TimeoutError_
from neuroroute.core.ids import span_id
from neuroroute.core.sink import TelemetrySink

_EST_KEY = "_estimated_ms"


@dataclass
class _Shared:
    """State shared by a request's context and all its children."""

    spans: list[Span] = field(default_factory=list)
    estimated_extra_ms: float = 0.0  # Σ(estimate - measured) over estimated spans


class Context:
    def __init__(
        self,
        *,
        request_id: str,
        cfg: Config,
        mode: RunMode,
        budget: Budget,
        clock: Clock,
        sink: TelemetrySink,
        attempt: int = 0,
        tier: Tier | None = None,
        parent_span_id: str | None = None,
        request: Request | None = None,
        _shared: _Shared | None = None,
        _started_mono: float | None = None,
        _started_wall: float | None = None,
    ) -> None:
        self.request_id = request_id
        self.cfg = cfg
        self.mode = mode
        self.budget = budget
        self.clock = clock
        self.sink = sink
        self.attempt = attempt
        self.tier = tier
        self.parent_span_id = parent_span_id
        self.request = request  # set by the runtime; Agent 3's ingest reads ctx.request.id
        self._shared = _shared or _Shared()
        self.started_mono = clock.monotonic_ms() if _started_mono is None else _started_mono
        self.started_wall = clock.wall_ms() if _started_wall is None else _started_wall

    # ------------------------------------------------------------------ state

    @property
    def spans(self) -> list[Span]:
        return self._shared.spans

    @property
    def estimated_extra_ms(self) -> float:
        return self._shared.estimated_extra_ms

    def elapsed_ms(self) -> float:
        return self.clock.monotonic_ms() - self.started_mono

    def remaining_ms(self) -> float:
        return self.cfg.tiers.request_deadline_ms - self.elapsed_ms()

    def timeout_s(self, limit_ms: float) -> float:
        """A call's timeout: its own limit, bounded by the request's remaining deadline."""
        remaining = self.remaining_ms()
        if remaining <= 0:
            raise TimeoutError_("request deadline exhausted", retryable=False)
        return min(limit_ms, remaining) / 1e3

    def child(
        self, *, attempt: int | None = None, tier: Tier | None = None, parent: str | None = None
    ) -> Context:
        """A context for a sub-stage or parallel branch; spans and budget are shared."""
        return Context(
            request_id=self.request_id,
            cfg=self.cfg,
            mode=self.mode,
            budget=self.budget,
            clock=self.clock,
            sink=self.sink,
            attempt=self.attempt if attempt is None else attempt,
            tier=self.tier if tier is None else tier,
            parent_span_id=self.parent_span_id if parent is None else parent,
            request=self.request,
            _shared=self._shared,
            _started_mono=self.started_mono,
            _started_wall=self.started_wall,
        )

    # ------------------------------------------------------------------ spans

    @asynccontextmanager
    async def span(
        self,
        kind: SpanKind,
        name: str,
        *,
        node: str | None = None,
        from_: list[str] | None = None,
        tier: Tier | None = None,
        meta: dict[str, Any] | None = None,
        **extra: Any,
    ) -> AsyncIterator[Span]:
        """Open a span. `node` defaults to the kind's value and `from_` to [] (the UI then
        infers the edge); pass both for a correct DAG. `meta` and keyword extras are merged."""
        s = Span(
            span_id=span_id(),
            request_id=self.request_id,
            parent_id=self.parent_span_id,
            kind=kind,
            name=name,
            tier=self.tier if tier is None else tier,
            attempt=self.attempt,
            started_at=self.clock.wall_ms(),
            meta={
                "node": node or kind.value,
                "from": list(from_ or []),
                "mode": self.mode.value,
                **(meta or {}),
                **extra,
            },
        )
        t0 = self.clock.monotonic_ms()
        try:
            yield s
        except BaseException as e:
            s.ok = False
            s.error = s.error or f"{type(e).__name__}: {e}"
            raise
        finally:
            measured = self.clock.monotonic_ms() - t0
            estimated = s.meta.pop(_EST_KEY, None)
            if estimated is None:
                s.duration_ms = measured
                s.meta["latency_source"] = LatencySource.MEASURED.value
            else:
                s.duration_ms = float(estimated)
                s.meta["latency_source"] = LatencySource.ESTIMATED.value
                s.meta["measured_ms"] = measured
                self._shared.estimated_extra_ms += max(0.0, float(estimated) - measured)
            self.spans.append(s)
            self.budget.spent_ms = self.elapsed_ms()
            self.budget.debit(s.usd, s.tokens_in + s.tokens_out)
            await asyncio.shield(self.sink.write_span(s))

    @staticmethod
    def set_estimated_latency(span: Span, ms: float) -> None:
        span.meta[_EST_KEY] = ms
