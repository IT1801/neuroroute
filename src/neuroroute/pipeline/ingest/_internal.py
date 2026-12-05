"""Helpers shared by the ingest modality steps."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Coroutine, Iterable
from typing import Any, TypeVar

from neuroroute.core.context import Context
from neuroroute.pipeline.ingest.errors import IngestTimeoutError, MediaProcessingError

_MS_PER_S = 1000.0
T = TypeVar("T")


def now_ms(ctx: Context) -> float:
    """Monotonic time in ms. The ONLY place ingest reads the clock (core/clock.py)."""
    return ctx.clock.monotonic_ms()


def bounded_timeout_s(timeout_ms: float, ctx: Context) -> float:
    """Configured timeout, capped by the request's remaining budget (docs/06 rule 6)."""
    return min(float(timeout_ms), max(0.0, ctx.remaining_ms())) / _MS_PER_S


async def with_timeout(aw: Awaitable[T], timeout_ms: float, ctx: Context, what: str) -> T:
    """Await with a bounded timeout, converting asyncio's TimeoutError to a typed one.

    Note: for work running in `asyncio.to_thread`, a timeout abandons the thread rather
    than stopping it; the result is discarded when it finishes.
    """
    limit_s = bounded_timeout_s(timeout_ms, ctx)
    try:
        async with asyncio.timeout(limit_s):
            return await aw
    except TimeoutError as exc:
        raise IngestTimeoutError(f"{what} exceeded {limit_s * _MS_PER_S:.0f} ms") from exc


async def gather_all(coros: Iterable[Coroutine[Any, Any, T]]) -> list[T]:
    """Run concurrently in a TaskGroup (docs/06 rule 6); results in input order.

    On failure the remaining tasks are cancelled and the first error is re-raised
    unwrapped, so callers see the typed IngestError rather than an ExceptionGroup.
    """
    try:
        async with asyncio.TaskGroup() as tg:
            tasks = [tg.create_task(c) for c in coros]
    except ExceptionGroup as eg:
        raise eg.exceptions[0] from eg
    return [t.result() for t in tasks]


async def run_subprocess(
    args: list[str], timeout_ms: float, ctx: Context, what: str
) -> tuple[bytes, bytes]:
    """Run a local binary; kill it on timeout. Non-zero exit -> MediaProcessingError.

    With no budget left the process is never started.
    """
    if bounded_timeout_s(timeout_ms, ctx) <= 0:
        raise IngestTimeoutError(f"{what}: no time left in the request budget")
    try:
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        raise MediaProcessingError(f"{what}: cannot start {args[0]!r}: {exc}") from exc
    try:
        stdout, stderr = await with_timeout(proc.communicate(), timeout_ms, ctx, what)
    except IngestTimeoutError:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()
        raise
    if proc.returncode != 0:
        tail = stderr.decode("utf-8", "replace")[-500:]
        raise MediaProcessingError(f"{what}: exit {proc.returncode}: {tail}")
    return stdout, stderr
