"""HttpMediaFetcher over httpx.MockTransport and a fake resolver: no network, no DNS."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import httpx
import pytest

from neuroroute.core.contracts.enums import SpanKind
from neuroroute.providers.fetch.base import (
    FetchBlockedError,
    FetchError,
    FetchRejectedError,
    FetchTimeoutError,
    FetchTooLargeError,
    MediaFetchConfig,
)
from neuroroute.providers.fetch.http_media import HttpMediaFetcher, is_blocked_address
from tests.unit.ingest.conftest import (
    PUBLIC_IP,
    CtxFor,
    fake_resolver,
    make_request,
    mock_fetcher,
)

URL = "https://media.example/a.png"


async def _nosleep(_s: float) -> None:
    return None


def _fetcher(cfg: MediaFetchConfig, transport: httpx.MockTransport) -> HttpMediaFetcher:
    return HttpMediaFetcher(cfg, transport=transport, resolver=fake_resolver(), sleep=_nosleep)


async def test_ok_download_emits_span(fetch_cfg: MediaFetchConfig, ctx_for: CtxFor) -> None:
    f = mock_fetcher(fetch_cfg, {URL: (200, b"abc", {"content-type": "image/png"})})
    ctx = ctx_for(make_request("x"))
    got = await f.fetch(URL, ctx)
    assert (got.data, got.content_type, got.status) == (b"abc", "image/png", 200)
    (span,) = ctx.spans
    assert (span.kind, span.name, span.ok) == (SpanKind.INGEST, "media_fetch", True)
    assert span.meta["host"] == "media.example" and span.meta["n_bytes"] == 3
    assert span.meta["attempts"] == 1


@pytest.mark.parametrize(
    "url", ["file:///etc/passwd", "/etc/passwd", "ftp://x.org/a.png", "data:image/png;base64,AA"]
)
async def test_non_http_schemes_rejected(
    fetch_cfg: MediaFetchConfig, ctx_for: CtxFor, url: str
) -> None:
    f = mock_fetcher(fetch_cfg, {})
    ctx = ctx_for(make_request("x"))
    with pytest.raises(FetchRejectedError):
        await f.fetch(url, ctx)
    assert ctx.spans[0].ok is False


async def test_http_error_status(fetch_cfg: MediaFetchConfig, ctx_for: CtxFor) -> None:
    with pytest.raises(FetchError, match="HTTP 404"):
        await mock_fetcher(fetch_cfg, {}).fetch(URL, ctx_for(make_request("x")))


async def test_size_cap_by_content_length(fetch_cfg: MediaFetchConfig, ctx_for: CtxFor) -> None:
    cfg = fetch_cfg.model_copy(update={"max_bytes": 2})
    f = mock_fetcher(cfg, {URL: (200, b"abc", {})})  # httpx sets Content-Length: 3
    with pytest.raises(FetchTooLargeError):
        await f.fetch(URL, ctx_for(make_request("x")))


async def test_size_cap_while_streaming(fetch_cfg: MediaFetchConfig, ctx_for: CtxFor) -> None:
    async def chunks() -> AsyncIterator[bytes]:
        for _ in range(4):
            yield b"xx"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=chunks())  # no Content-Length

    cfg = fetch_cfg.model_copy(update={"max_bytes": 5})
    with pytest.raises(FetchTooLargeError, match="exceeds"):
        await _fetcher(cfg, httpx.MockTransport(handler)).fetch(URL, ctx_for(make_request("x")))


async def test_redirect_followed(fetch_cfg: MediaFetchConfig, ctx_for: CtxFor) -> None:
    final = "https://cdn.example/b.png"
    routes = {URL: (302, b"", {"location": final}), final: (200, b"img", {})}
    got = await mock_fetcher(fetch_cfg, routes).fetch(URL, ctx_for(make_request("x")))
    assert (got.final_url, got.data) == (final, b"img")


async def test_too_many_redirects(fetch_cfg: MediaFetchConfig, ctx_for: CtxFor) -> None:
    loop = {URL: (302, b"", {"location": URL})}
    with pytest.raises(FetchError, match="redirects"):
        await mock_fetcher(fetch_cfg, loop).fetch(URL, ctx_for(make_request("x")))


async def test_timeout(fetch_cfg: MediaFetchConfig, ctx_for: CtxFor) -> None:
    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1)
        return httpx.Response(200, content=b"late")

    cfg = fetch_cfg.model_copy(update={"timeout_ms": 20})
    with pytest.raises(FetchTimeoutError):
        await _fetcher(cfg, httpx.MockTransport(slow)).fetch(URL, ctx_for(make_request("x")))


# --- SSRF guard (Q-A3-14) ---------------------------------------------------------


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1",
        "10.1.2.3",
        "172.16.0.1",
        "192.168.1.1",
        "169.254.169.254",
        "100.64.0.1",
        "0.0.0.0",  # noqa: S104 - test data
        "224.0.0.1",
        "233.252.0.1",
        "::1",
        "fe80::1",
        "fc00::1",
        "ff02::1",
        "::ffff:127.0.0.1",
        "::ffff:169.254.169.254",
        "not-an-ip",
    ],
)
def test_blocked_addresses(ip: str) -> None:
    assert is_blocked_address(ip)


@pytest.mark.parametrize("ip", ["93.184.216.34", "8.8.8.8", "2606:4700::1111"])
def test_public_addresses_allowed(ip: str) -> None:
    assert not is_blocked_address(ip)


@pytest.mark.parametrize(
    "url",
    [
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1:8080/a.png",
        "http://[::1]/a.png",
        "http://[::ffff:7f00:1]/a.png",
    ],
)
async def test_literal_internal_ips_blocked(
    fetch_cfg: MediaFetchConfig, ctx_for: CtxFor, url: str
) -> None:
    seen: list[httpx.Request] = []
    f = mock_fetcher(fetch_cfg, {url: (200, b"secret", {})}, seen=seen)
    with pytest.raises(FetchBlockedError):
        await f.fetch(url, ctx_for(make_request("x")))
    assert seen == []  # nothing was sent


async def test_hostname_resolving_internal_is_blocked(
    fetch_cfg: MediaFetchConfig, ctx_for: CtxFor
) -> None:
    # One public and one private answer: any private answer blocks the host.
    resolver = fake_resolver({"evil.example": ["93.184.216.34", "10.0.0.5"]})
    seen: list[httpx.Request] = []
    f = mock_fetcher(fetch_cfg, {}, resolver=resolver, seen=seen)
    with pytest.raises(FetchBlockedError):
        await f.fetch("https://evil.example/a.png", ctx_for(make_request("x")))
    assert seen == []


async def test_redirect_to_internal_is_blocked(
    fetch_cfg: MediaFetchConfig, ctx_for: CtxFor
) -> None:
    routes = {URL: (302, b"", {"location": "http://metadata.internal/latest"})}
    resolver = fake_resolver({"metadata.internal": ["169.254.169.254"]})
    seen: list[httpx.Request] = []
    f = mock_fetcher(fetch_cfg, routes, resolver=resolver, seen=seen)
    with pytest.raises(FetchBlockedError):
        await f.fetch(URL, ctx_for(make_request("x")))
    assert len(seen) == 1  # the first hop only


async def test_connection_is_pinned_to_checked_ip(
    fetch_cfg: MediaFetchConfig, ctx_for: CtxFor
) -> None:
    calls: list[str] = []

    async def counting(host: str, port: int) -> list[str]:
        calls.append(host)
        return [PUBLIC_IP]

    seen: list[httpx.Request] = []
    f = mock_fetcher(fetch_cfg, {URL: (200, b"img", {})}, resolver=counting, seen=seen)
    got = await f.fetch(URL, ctx_for(make_request("x")))
    (req,) = seen
    assert req.url.host == PUBLIC_IP  # connects to the checked address...
    assert req.headers["host"] == "media.example"  # ...speaking for the original name
    assert req.extensions["sni_hostname"] == "media.example"  # TLS SNI + cert check
    assert calls == ["media.example"]  # resolved once: no second lookup to rebind
    assert got.ip == PUBLIC_IP


async def test_guard_can_be_disabled_by_config(
    fetch_cfg: MediaFetchConfig, ctx_for: CtxFor
) -> None:
    cfg = fetch_cfg.model_copy(update={"block_non_global_addresses": False})
    url = "http://127.0.0.1/a.png"
    got = await mock_fetcher(cfg, {url: (200, b"x", {})}).fetch(url, ctx_for(make_request("x")))
    assert got.data == b"x"


# --- retries (Q-A3-15) -------------------------------------------------------------


async def test_retries_5xx_then_succeeds(fetch_cfg: MediaFetchConfig, ctx_for: CtxFor) -> None:
    statuses = iter([503, 502, 200])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(next(statuses), content=b"ok")

    sleeps: list[float] = []

    async def record(s: float) -> None:
        sleeps.append(s)

    f = HttpMediaFetcher(
        fetch_cfg, transport=httpx.MockTransport(handler), resolver=fake_resolver(), sleep=record
    )
    ctx = ctx_for(make_request("x"))
    got = await f.fetch(URL, ctx)
    assert got.data == b"ok" and len(sleeps) == 2
    base_s = fetch_cfg.retry_backoff_base_ms / 1000
    assert 0 <= sleeps[0] <= base_s and 0 <= sleeps[1] <= 2 * base_s  # full jitter
    assert ctx.spans[0].meta["attempts"] == 3


async def test_gives_up_after_max_retries(fetch_cfg: MediaFetchConfig, ctx_for: CtxFor) -> None:
    n = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal n
        n += 1
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(FetchError, match="ConnectError"):
        await _fetcher(fetch_cfg, httpx.MockTransport(handler)).fetch(
            URL, ctx_for(make_request("x"))
        )
    assert n == fetch_cfg.max_retries + 1


@pytest.mark.parametrize("status", [404, 403])
async def test_4xx_not_retried(fetch_cfg: MediaFetchConfig, ctx_for: CtxFor, status: int) -> None:
    seen: list[httpx.Request] = []
    f = mock_fetcher(fetch_cfg, {URL: (status, b"", {})}, seen=seen)
    with pytest.raises(FetchError, match=f"HTTP {status}"):
        await f.fetch(URL, ctx_for(make_request("x")))
    assert len(seen) == 1
