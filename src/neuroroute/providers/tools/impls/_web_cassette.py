"""Record/replay for web_search (docs/06 Rule 7; user decision Q-A2-9 (a)).

`ddgs` does not go through httpx, so the httpx cassette middleware cannot see it. This
wraps any `WebSearchBackend` instead. Each call is keyed by
sha256(query, max_results, backend, region, safesearch) and stored as one JSON file:

    <dir>/<sha256>.json   {"key": {...}, "hits": [{"title", "url", "snippet"}, ...]}

Modes (NEUROROUTE_CASSETTE, read by the wiring in api/deps.py, not here):
- off     pass through
- record  call the inner backend; store successful answers (failures are not stored, so a
          replay reproduces the same fallback order)
- replay  answer only from disk; a miss is a ToolFailure, never a live call
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from neuroroute.core.errors import ToolFailure
from neuroroute.providers.tools.impls.web_search import WebHit, WebSearchBackend

CassetteMode = Literal["off", "record", "replay"]


class CassetteWebBackend:
    def __init__(
        self,
        inner: WebSearchBackend,
        directory: Path,
        mode: CassetteMode,
        region: str,
        safesearch: str,
    ) -> None:
        self._inner, self._dir, self._mode = inner, directory, mode
        self._region, self._safesearch = region, safesearch

    def _key(self, query: str, max_results: int, backend: str) -> tuple[str, dict[str, Any]]:
        key = {
            "query": query,
            "max_results": max_results,
            "backend": backend,
            "region": self._region,
            "safesearch": self._safesearch,
        }
        blob = json.dumps(key, sort_keys=True, ensure_ascii=False).encode()
        return hashlib.sha256(blob).hexdigest(), key

    def search(self, query: str, max_results: int, timeout_s: float, backend: str) -> list[WebHit]:
        if self._mode == "off":
            return self._inner.search(query, max_results, timeout_s, backend)
        sha, key = self._key(query, max_results, backend)
        path = self._dir / f"{sha}.json"
        if self._mode == "replay":
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError as exc:
                raise ToolFailure(f"cassette miss for web_search ({backend}): {sha}") from exc
            except (OSError, json.JSONDecodeError) as exc:
                raise ToolFailure(f"unreadable cassette {path.name}: {exc}") from exc
            return [WebHit.model_validate(h) for h in data["hits"]]
        hits = self._inner.search(query, max_results, timeout_s, backend)
        self._dir.mkdir(parents=True, exist_ok=True)
        record = {"key": key, "hits": [h.model_dump() for h in hits]}
        path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        return hits
