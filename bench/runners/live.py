"""OpenRouter chat completions for LIVE mode: timeout, bounded retries, cache, spend cap.

Same approach as training/experiments/live_check.py (D-012 diagnostic), reimplemented here because
bench/ must not import training/. Every response is appended to a JSONL cache keyed by
the request body, so a rerun never pays twice.

Never raises on provider failure: returns `CallResult(ok=False, error=...)`. Once actual
spend reaches `live.max_usd`, further uncached calls are refused without being sent.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

from bench.core.settings import REPO_ROOT, BenchConfig

_RETRY_STATUS = frozenset({408, 429, 500, 502, 503, 504})


class CallResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    key: str
    model: str
    ok: bool
    text: str = ""
    latency_ms: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float | None = None
    error: str | None = None
    cached: bool = False


class SpendCapReached(RuntimeError):
    """Raised by `LiveClient.check_cap` when actual spend reaches the configured cap."""


def api_key(names: list[str]) -> str:
    for n in names:
        if os.environ.get(n):
            return os.environ[n].strip()
    env = REPO_ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() in names and v.strip():
                return v.strip().strip("'\"")
    raise SystemExit(f"No OpenRouter API key. Set one of {names} in the environment or {env}.")


class ResponseCache:
    """Append-only JSONL of successful API responses, keyed by request body."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.items: dict[str, CallResult] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                rec = CallResult.model_validate_json(line)
                if rec.ok:
                    self.items[rec.key] = rec

    @staticmethod
    def key(body: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    def put(self, rec: CallResult) -> None:
        if rec.ok:
            self.items[rec.key] = rec
        with self.path.open("a") as f:
            f.write(rec.model_dump_json() + "\n")


class LiveClient:
    """One shared client per run. Tracks real spend (uncached calls + pipeline spend)."""

    def __init__(self, cfg: BenchConfig, http: httpx.AsyncClient, key: str) -> None:
        self.cfg = cfg
        self.http = http
        self.key = key
        self.cache = ResponseCache(cfg.repo_path(cfg.live.cache_dir) / "responses.jsonl")
        self.sem = asyncio.Semaphore(cfg.live.concurrency)
        self.spent_usd = 0.0

    def add_spend(self, usd: float) -> None:
        self.spent_usd += usd

    def check_cap(self) -> None:
        if self.spent_usd >= self.cfg.live.max_usd:
            raise SpendCapReached(
                f"spent ${self.spent_usd:.2f} >= live.max_usd ${self.cfg.live.max_usd:.2f}"
            )

    async def chat(
        self,
        model: str,
        content: str,
        max_tokens: int,
        price: tuple[float, float],
        refresh: bool = False,
    ) -> CallResult:
        """`price` = (USD in, USD out) per 1M tokens, used when the provider omits cost.

        `refresh=True` skips the cache lookup and re-sends; the new reply replaces the cached
        one (the cache file is append-only and the last line for a key wins on load).
        """
        body = {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "usage": {"include": True},
        }
        ck = ResponseCache.key(body)
        if not refresh and ck in self.cache.items:
            return self.cache.items[ck].model_copy(update={"cached": True})
        try:
            self.check_cap()
        except SpendCapReached as e:
            return CallResult(key=ck, model=model, ok=False, error=str(e))
        lc = self.cfg.live
        err: str | None = None
        async with self.sem:
            for attempt in range(lc.max_retries + 1):
                t0 = time.perf_counter()
                try:
                    r = await self.http.post(
                        lc.base_url,
                        json=body,
                        headers={"Authorization": f"Bearer {self.key}", "X-Title": "NeuroRoute"},
                        timeout=lc.timeout_s,
                    )
                    ms = round((time.perf_counter() - t0) * 1000, 1)
                    data = r.json()
                    if r.status_code == 200 and "choices" in data:
                        usage = data.get("usage") or {}
                        tin = usage.get("prompt_tokens", 0)
                        tout = usage.get("completion_tokens", 0)
                        cost = usage.get("cost")
                        if cost is None:
                            cost = (tin * price[0] + tout * price[1]) / 1e6
                        rec = CallResult(
                            key=ck,
                            model=model,
                            ok=True,
                            text=data["choices"][0]["message"].get("content") or "",
                            latency_ms=ms,
                            prompt_tokens=tin,
                            completion_tokens=tout,
                            cost_usd=float(cost),
                        )
                        self.add_spend(rec.cost_usd or 0.0)
                        self.cache.put(rec)
                        return rec
                    err = f"HTTP {r.status_code}: {json.dumps(data)[:300]}"
                    if r.status_code not in _RETRY_STATUS:
                        break
                    if r.status_code == 429 and attempt < lc.max_retries:
                        # Per-minute provider limits reset on a minute window (D-025).
                        await asyncio.sleep(lc.rate_limit_wait_s)
                        continue
                except (httpx.TimeoutException, httpx.TransportError, ValueError) as e:
                    err = f"{type(e).__name__}: {e}"
                await asyncio.sleep((2**attempt) + random.random())  # noqa: S311 - jitter
        rec = CallResult(key=ck, model=model, ok=False, error=err)
        self.cache.put(rec)
        return rec
