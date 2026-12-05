"""Injectable time (docs/05: durations use a monotonic clock tests can control)."""

from __future__ import annotations

import time
from typing import Protocol


class Clock(Protocol):
    def monotonic_ms(self) -> float:
        """Monotonic milliseconds; only differences are meaningful."""
        ...

    def wall_ms(self) -> float:
        """Epoch milliseconds, for span `started_at` (the UI aligns on it)."""
        ...


class SystemClock:
    def monotonic_ms(self) -> float:
        return time.perf_counter() * 1e3

    def wall_ms(self) -> float:
        return time.time() * 1e3


class ManualClock:
    """Deterministic clock for tests: time only moves when `advance` is called."""

    def __init__(self, start_wall_ms: float = 0.0) -> None:
        self._mono = 0.0
        self._wall0 = start_wall_ms

    def advance(self, ms: float) -> None:
        self._mono += ms

    def monotonic_ms(self) -> float:
        return self._mono

    def wall_ms(self) -> float:
        return self._wall0 + self._mono
