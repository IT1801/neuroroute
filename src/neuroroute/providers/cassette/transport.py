"""httpx transport middleware that records and replays exchanges (docs/06 Rule 7).

Mode comes from the environment variable named in runtime.yaml `cassette.env_var`
(NEUROROUTE_CASSETTE=record|replay|off). In replay mode a missing cassette raises
`ProviderError(retryable=False)` instead of touching the network.
"""

from __future__ import annotations

import asyncio

import httpx

from neuroroute.core.errors import ProviderError
from neuroroute.providers.cassette.store import (
    CassetteMode,
    CassetteStore,
    Recording,
    cassette_key,
)


class CassetteTransport(httpx.AsyncBaseTransport):
    def __init__(
        self, inner: httpx.AsyncBaseTransport, store: CassetteStore, mode: CassetteMode
    ) -> None:
        self.inner = inner
        self.store = store
        self.mode = mode

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = await request.aread()
        key = cassette_key(request.method, str(request.url), body)
        if self.mode is CassetteMode.REPLAY:
            rec = await asyncio.to_thread(self.store.load, key)
            if rec is None:
                raise ProviderError(f"cassette replay: no recording {key[:12]}", retryable=False)
            return httpx.Response(
                rec.status,
                headers={"content-type": rec.content_type},
                content=rec.body.encode(),
                request=request,
            )
        resp = await self.inner.handle_async_request(request)
        if self.mode is CassetteMode.OFF:
            return resp
        content = await resp.aread()
        rec = Recording(
            status=resp.status_code,
            content_type=resp.headers.get("content-type", "application/json"),
            body=content.decode("utf-8", errors="replace"),
        )
        await asyncio.to_thread(self.store.save, key, rec)
        # `content` is already decoded: drop headers that describe the wire encoding.
        headers = {
            k: v
            for k, v in resp.headers.items()
            if k.lower() not in ("content-encoding", "content-length", "transfer-encoding")
        }
        return httpx.Response(resp.status_code, headers=headers, content=content, request=request)

    async def aclose(self) -> None:
        await self.inner.aclose()
