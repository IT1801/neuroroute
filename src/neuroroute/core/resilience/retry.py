"""Bounded, jittered retry (docs/06 Rule 5: at most twice, then escalate or abstain).

The caller opens one span per attempt inside `fn`, so failed attempts are visible.
Only `ProviderError`s with `retryable=True` are retried.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

from neuroroute.core.config import RetryConfig
from neuroroute.core.errors import ProviderError

T = TypeVar("T")


async def with_retry(
    fn: Callable[[int], Awaitable[T]],
    cfg: RetryConfig,
    rng: random.Random | None = None,
) -> T:
    """Call fn(attempt_index) until it succeeds or retries are spent; re-raise the last error."""
    jitter = rng or random.Random()  # noqa: S311 — backoff jitter, not cryptography
    attempt = 0
    while True:
        try:
            return await fn(attempt)
        except ProviderError as e:
            if not e.retryable or attempt >= cfg.max_retries:
                raise
            cap = min(cfg.max_backoff_ms, cfg.base_backoff_ms * (2**attempt))
            await asyncio.sleep(jitter.uniform(0, cap) / 1e3)
            attempt += 1
