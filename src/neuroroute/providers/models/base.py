"""ModelClient protocol (docs/09 § Protocols). The pipeline imports only this module.

Contract for implementations:
- `complete()` makes exactly one upstream call (or one replay lookup). It does not retry
  and does not open spans: the calling node owns retries and opens one span per attempt.
- It enforces no timeout itself; the caller wraps it in `asyncio.timeout`.
- Failures raise a `ProviderError` subclass (core/errors.py); `retryable` says whether a
  retry may help. Replay raises `ReplayMiss` when SPROUT has no stored answer.
- `Completion.usd` is computed from the Prompt's models.yaml prices, never hardcoded.
- Replay sets `latency_estimated=True` and an estimated `latency_ms`; live leaves
  `latency_ms=None` so the span measures real wall time.
"""

from __future__ import annotations

from typing import ClassVar, Protocol

from neuroroute.core.context import Context
from neuroroute.core.contracts.model import Completion, Prompt


class ModelClient(Protocol):
    name: ClassVar[str]

    async def complete(self, prompt: Prompt, ctx: Context) -> Completion: ...
