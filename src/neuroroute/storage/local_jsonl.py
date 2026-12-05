"""Append-only JSONL sink: spans, request-start records and traces in one file (docs/14).

Each record is written as soon as it is produced, so the DAG UI can tail the file live.
Writes go through `asyncio.to_thread` (no blocking I/O on the event loop) and are
serialised by a lock so concurrent requests never interleave partial lines.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from pydantic import BaseModel

from neuroroute.core.contracts.trace import RequestStart, Span, Trace


class JsonlSink:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = asyncio.Lock()

    async def write_span(self, span: Span) -> None:
        await self._append(span)

    async def write_request(self, start: RequestStart) -> None:
        await self._append(start)

    async def write_trace(self, trace: Trace) -> None:
        await self._append(trace)

    async def _append(self, record: BaseModel) -> None:
        line = record.model_dump_json() + "\n"
        async with self._lock:
            await asyncio.to_thread(self._write, line)

    def _write(self, line: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line)
