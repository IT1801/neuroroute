"""MediaFetcher protocol, its config, output and typed errors.

`pipeline/` imports only this module; the concrete `HttpMediaFetcher` is wired in
`api/deps.py` (docs/11 import rules).
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from neuroroute.core.context import Context
from neuroroute.core.errors import ConfigError, ProviderError

_SECTION = "media_fetch"


class MediaFetchConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    allowed_schemes: frozenset[str]
    max_bytes: int = Field(gt=0)
    timeout_ms: int = Field(gt=0)
    max_redirects: int = Field(ge=0)
    user_agent: str
    block_non_global_addresses: bool
    max_retries: int = Field(ge=0)
    retry_backoff_base_ms: float = Field(ge=0)


def load_media_fetch_config(path: Path) -> MediaFetchConfig:
    """Read the `media_fetch:` section of a modality YAML. Raises ConfigError."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return MediaFetchConfig.model_validate(raw[_SECTION])
    except (OSError, KeyError, TypeError, yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(f"invalid media_fetch config in {path}: {exc}") from exc


class FetchedMedia(BaseModel):
    model_config = ConfigDict(frozen=True)

    url: str  # as requested
    final_url: str  # after redirects
    ip: str  # the checked address the final hop connected to
    data: bytes
    content_type: str | None
    status: int


class FetchError(ProviderError):
    """The download failed (network, HTTP status, bad response)."""


class FetchRejectedError(FetchError):
    """The URL is not allowed: scheme outside `allowed_schemes` (e.g. file://, a path)."""


class FetchBlockedError(FetchRejectedError):
    """The host resolves to a non-public address (SSRF guard)."""


class FetchTooLargeError(FetchError):
    """The body exceeds `max_bytes` (by Content-Length or while streaming)."""


class FetchTimeoutError(FetchError):
    """The download exceeded its timeout or the request's remaining budget."""


class MediaFetcher(Protocol):
    async def fetch(self, url: str, ctx: Context) -> FetchedMedia:
        """Download one URL. Emits a span; raises FetchError subclasses only."""
        ...
