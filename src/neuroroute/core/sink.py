"""TelemetrySink protocol (docs/09 § Protocols). Lives in core so Context can hold one.

`storage/` implements it; `storage/base.py` re-exports it under the docs/11 name.
"""

from __future__ import annotations

from typing import Protocol

from neuroroute.core.contracts.trace import RequestStart, Span, Trace


class TelemetrySink(Protocol):
    async def write_span(self, span: Span) -> None: ...
    async def write_request(self, start: RequestStart) -> None: ...
    async def write_trace(self, trace: Trace) -> None: ...


class NullSink:
    """Discards everything. For unit tests that only inspect ctx.spans."""

    async def write_span(self, span: Span) -> None:
        return None

    async def write_request(self, start: RequestStart) -> None:
        return None

    async def write_trace(self, trace: Trace) -> None:
        return None
