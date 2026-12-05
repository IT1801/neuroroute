"""Error taxonomy (docs/06 Rule 5). Never `except Exception: pass`."""

from __future__ import annotations


class NeuroRouteError(Exception):
    """Base of every error this package raises on purpose."""


class ConfigError(NeuroRouteError):
    """Malformed or missing configuration. Raised at boot, never mid-request."""


class ProviderError(NeuroRouteError):
    """An upstream call failed."""

    retryable: bool = True

    def __init__(self, message: str, *, retryable: bool | None = None) -> None:
        super().__init__(message)
        if retryable is not None:
            self.retryable = retryable


class TimeoutError_(ProviderError):  # noqa: N801 — name fixed by docs/06
    """An upstream call exceeded its timeout."""


class RateLimitError(ProviderError):
    """Upstream returned 429."""


class AuthError(ProviderError):
    """Missing or rejected credentials. Never retried."""

    retryable = False


class ReplayMiss(ProviderError):
    """Replay mode: no stored SPROUT answer for this exact prompt (or this model)."""

    retryable = False


class BudgetExceeded(NeuroRouteError):
    """A node would exceed the request budget. Normally a Status, not an exception."""


class ToolFailure(NeuroRouteError):
    """A tool ran and did not succeed. Converted to ToolResult(ok=False) at the node."""


class NotWired(NeuroRouteError):
    """A component another agent owns is not wired into this build yet."""
