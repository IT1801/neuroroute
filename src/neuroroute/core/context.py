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
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, TypeVar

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
T = TypeVar("T")


@dataclass
class _Shared:
    """State shared by a request's context and all its children."""

    spans: list[Span] = field(default_factory=list)
    estimated_extra_ms: float = 0.0  # Σ(estimate - measured) over estimated spans
    # Request-scoped results computed once and shared by several components (`once`).
    memo: dict[str, asyncio.Future[Any]] = field(default_factory=dict)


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
        span_defaults: dict[str, Any] | None = None,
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
        # Meta for spans opened on THIS context (not its children), e.g. {"from": [...]}:
        # lets the caller of a component that opens its own single span (Agent 2's
        # detectors and tools, the signal extractor) set the DAG edge on that span, so the
        # stage has one span, not a wrapper plus the component's own (merge, 2026-12-05).
        self.span_defaults: dict[str, Any] = dict(span_defaults or {})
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

    async def once(self, key: str, compute: Callable[[], Awaitable[T]]) -> T:
        """Run `compute` once per request for `key`; concurrent and later callers get the
        same result (or the same exception). E.g. V2's three estimator components share
        one Jev call."""
        fut = self._shared.memo.get(key)
        if fut is not None:
            return await asyncio.shield(fut)
        fut = asyncio.get_running_loop().create_future()
        self._shared.memo[key] = fut
        try:
            out = await compute()
        except asyncio.CancelledError:
            fut.cancel()  # waiters must not hang on a computation that will never finish
            raise
        except Exception as e:
            fut.set_exception(e)
            fut.exception()  # marks it retrieved; every caller re-raises it
            raise
        fut.set_result(out)
        return out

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
        self,
        *,
        attempt: int | None = None,
        tier: Tier | None = None,
        parent: str | None = None,
        span_defaults: dict[str, Any] | None = None,
    ) -> Context:
        """A context for a sub-stage or parallel branch; spans and budget are shared.
        `span_defaults` is not inherited: pass it for the child that needs it."""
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
            span_defaults=span_defaults,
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
        infers the edge); pass both for a correct DAG. `meta` and keyword extras are merged.
        `span_defaults` fill in `from` (when `from_` is None) and other meta keys; explicit
        `meta` / extras win."""
        d = self.span_defaults
        base_from = from_ if from_ is not None else d.get("from", [])
        rest = {k: v for k, v in d.items() if k != "from"}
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
                "from": list(base_from),
                "mode": self.mode.value,
                **rest,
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
