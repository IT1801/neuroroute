"""web_search: DuckDuckGo text search through the `ddgs` library. No API key.

Backends are tried in the order of `backends` (user decision, Q-A2-8): DuckDuckGo first;
if it errors, is blocked (it answers HTTP 202 to suspected bots) or returns nothing, ddgs
`auto` (multi-engine). The value is {"backend", "results", "fallback_errors"}; the
answering backend and earlier failures also go in span meta. All attempts share the one
tool timeout; each attempt gets the time that is left.

`ddgs` is synchronous, so the backend call runs in a worker thread under the tool's
timeout (BaseTool). On timeout the awaiting coroutine returns at once; the worker thread
finishes on its own within `ddgs`'s own timeout, which is set to the same budget.

Any failure (rate limit, network error, no results, timeout) is a ToolResult(ok=False).
The backend is injectable: tests use a fake, production uses `DdgsBackend`.

Record/replay: `ddgs` does not go through httpx, so `_web_cassette.CassetteWebBackend`
wraps the backend instead (user decision Q-A2-9); build_registry applies it.
"""

from __future__ import annotations

import asyncio
import math
from typing import Any, ClassVar, Protocol

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.core.context import Context
from neuroroute.core.contracts.enums import ToolName
from neuroroute.core.errors import ToolFailure
from neuroroute.providers.tools.base import BaseTool, ToolSettings

_MS_PER_S = 1000.0


class WebSearchConfig(ToolSettings):
    max_results: int = Field(gt=0)
    snippet_max_chars: int = Field(gt=0)
    backends: list[str] = Field(min_length=1)  # ddgs backend names, tried in order
    region: str
    safesearch: str
    cassette_dir: str  # record/replay store, relative to the registry root (Q-A2-9)


class WebHit(BaseModel):
    model_config = ConfigDict(frozen=True)

    title: str
    url: str
    snippet: str


class WebSearchBackend(Protocol):
    def search(self, query: str, max_results: int, timeout_s: float, backend: str) -> list[WebHit]:
        """Blocking search on one ddgs backend. Raises ToolFailure on any provider problem."""
        ...


class DdgsBackend:
    """DuckDuckGo via `ddgs` (imported lazily so the package imports without it)."""

    def __init__(self, cfg: WebSearchConfig) -> None:
        self._cfg = cfg

    def search(self, query: str, max_results: int, timeout_s: float, backend: str) -> list[WebHit]:
        try:
            from ddgs import DDGS
            from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException
        except ImportError as exc:
            raise ToolFailure(
                "web_search unavailable: the `ddgs` package is not installed"
            ) from exc
        try:
            rows = DDGS(timeout=max(1, math.ceil(timeout_s))).text(
                query,
                max_results=max_results,
                backend=backend,
                region=self._cfg.region,
                safesearch=self._cfg.safesearch,
            )
        except RatelimitException as exc:
            raise ToolFailure(f"rate limited by search provider: {exc}") from exc
        except TimeoutException as exc:
            raise ToolFailure(f"search provider timed out: {exc}") from exc
        except DDGSException as exc:
            raise ToolFailure(f"search failed: {exc}") from exc
        return [
            WebHit(
                title=str(r.get("title", "")),
                url=str(r.get("href", r.get("url", ""))),
                snippet=str(r.get("body", "")),
            )
            for r in rows
        ]


class WebSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)


class WebSearchTool(BaseTool):
    name: ClassVar[ToolName] = ToolName.WEB_SEARCH
    args_model: ClassVar[type[BaseModel]] = WebSearchArgs
    schema: ClassVar[dict[str, Any]] = {
        "name": "web_search",
        "description": (
            "Search the public web (DuckDuckGo) for current or external facts: news, prices, "
            "recent events, anything after your knowledge cutoff. Returns titles, URLs and "
            "snippets; snippets may be incomplete, so cite the URL."
        ),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "A web search query."}},
            "required": ["query"],
            "additionalProperties": False,
        },
    }

    def __init__(self, cfg: WebSearchConfig, backend: WebSearchBackend) -> None:
        super().__init__(cfg)
        self._cfg = cfg
        self._backend = backend

    async def _execute(self, args: WebSearchArgs, ctx: Context) -> dict[str, Any]:
        start = ctx.clock.monotonic_ms()
        budget_s = self.timeout_ms / _MS_PER_S
        errors: list[str] = []
        for name in self._cfg.backends:
            left_s = budget_s - (ctx.clock.monotonic_ms() - start) / _MS_PER_S
            if left_s <= 0:
                errors.append(f"{name}: no time left")
                break
            try:
                hits = await asyncio.to_thread(
                    self._backend.search, args.query, self._cfg.max_results, left_s, name
                )
            except ToolFailure as exc:
                errors.append(f"{name}: {exc}")
                continue
            if not hits:
                errors.append(f"{name}: no results")
                continue
            results = [
                {
                    "title": h.title,
                    "url": h.url,
                    "snippet": h.snippet[: self._cfg.snippet_max_chars],
                }
                for h in hits[: self._cfg.max_results]
            ]
            return {"backend": name, "results": results, "fallback_errors": errors}
        raise ToolFailure("all search backends failed: " + "; ".join(errors))

    def _span_meta(self, value: Any) -> dict[str, Any]:
        return {"backend": value["backend"], "fallback_errors": value["fallback_errors"]}
