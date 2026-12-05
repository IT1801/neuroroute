"""HTTP(S) media downloader for URI attachments and media links in the request text.

SSRF defence (user decision, Q-A3-14):
- Only `allowed_schemes` (http/https).
- The host is resolved by us; if ANY resolved address is non-global (private, loopback,
  link-local incl. 169.254.169.254, shared, reserved, unspecified) or multicast, IPv4 or
  IPv6 (incl. IPv4-mapped IPv6), the URL is rejected.
- The connection goes to the checked IP: the request URL carries the IP, the `Host`
  header and the TLS SNI / certificate hostname (httpcore `sni_hostname` extension)
  carry the original name. DNS is therefore resolved exactly once per hop, so a
  rebinding answer between check and connect cannot redirect us (no TOCTOU).
- Redirects are followed manually, at most `max_redirects`, each hop re-checked.
- `trust_env=False`: an environment proxy would resolve the host itself and bypass the
  pinning.

Retries (Q-A3-15): up to `max_retries` more attempts with full jitter, on connection
errors and HTTP 5xx only; never on timeouts, 4xx, size or policy rejections.

One `httpx.AsyncClient` per instance, built at wiring time and injected. Transport,
resolver, sleep and RNG are injectable for tests (and the transport for the cassette
layer, docs/06 rule 7, once it exists).
"""

from __future__ import annotations

import asyncio
import ipaddress
import random
import socket
from collections.abc import Awaitable, Callable

import httpx

from neuroroute.core.context import Context
from neuroroute.core.contracts.enums import SpanKind
from neuroroute.providers.fetch.base import (
    FetchBlockedError,
    FetchedMedia,
    FetchError,
    FetchRejectedError,
    FetchTimeoutError,
    FetchTooLargeError,
    MediaFetchConfig,
)

Resolver = Callable[[str, int], Awaitable[list[str]]]
Sleep = Callable[[float], Awaitable[None]]

_MS_PER_S = 1000.0
_HTTP_ERROR_FROM = 400
_HTTP_SERVER_ERROR_FROM = 500
_REDIRECT_CODES = frozenset({301, 302, 303, 307, 308})
_DEFAULT_PORTS = {"http": 80, "https": 443}
_SPAN_NAME = "media_fetch"
_SPAN_NODE = "modality"


async def system_resolver(host: str, port: int) -> list[str]:
    """All addresses the OS resolver returns for host (IPv4 and IPv6), de-duplicated."""
    infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    out: list[str] = []
    for info in infos:
        addr = str(info[4][0]).split("%", 1)[0]  # drop an IPv6 scope id
        if addr not in out:
            out.append(addr)
    return out


def is_blocked_address(ip: str) -> bool:
    """True for any address that is not a public unicast address."""
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return True
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return not addr.is_global or addr.is_multicast


class _RetryableError(Exception):
    """Internal: a connection error or 5xx worth another attempt."""


class HttpMediaFetcher:
    def __init__(
        self,
        cfg: MediaFetchConfig,
        transport: httpx.AsyncBaseTransport | None = None,
        resolver: Resolver = system_resolver,
        sleep: Sleep = asyncio.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self._cfg = cfg
        self._resolve = resolver
        self._sleep = sleep
        self._rng = rng or random.Random()  # noqa: S311 - jitter, not crypto
        self._client = httpx.AsyncClient(
            transport=transport,
            follow_redirects=False,
            trust_env=False,
            headers={"User-Agent": cfg.user_agent},
            timeout=cfg.timeout_ms / _MS_PER_S,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def fetch(self, url: str, ctx: Context) -> FetchedMedia:
        """Download `url` into memory, capped at `max_bytes`.

        Latency: network-bound; the whole fetch (all hops and retries) is bounded by
        min(timeout_ms, remaining budget).
        """
        meta: dict[str, object] = {"node": _SPAN_NODE, "host": _host_of(url)}
        async with ctx.span(SpanKind.INGEST, _SPAN_NAME, meta=meta) as span:
            limit_s = min(float(self._cfg.timeout_ms), ctx.remaining_ms()) / _MS_PER_S
            if limit_s <= 0:
                raise FetchTimeoutError("no time left in the request budget")
            errors: list[str] = []
            try:
                async with asyncio.timeout(limit_s):
                    result = await self._with_retries(url, errors)
            except (TimeoutError, httpx.TimeoutException) as exc:
                raise FetchTimeoutError(f"exceeded {limit_s * _MS_PER_S:.0f} ms") from exc
            finally:
                span.meta.update(attempts=len(errors) + 1, retry_errors=errors)
            span.meta.update(
                status=result.status,
                n_bytes=len(result.data),
                content_type=result.content_type,
                redirected=result.final_url != url,
                ip=result.ip,
            )
            return result

    async def _with_retries(self, url: str, errors: list[str]) -> FetchedMedia:
        attempt = 0
        while True:
            try:
                return await self._attempt(url)
            except _RetryableError as exc:
                if attempt >= self._cfg.max_retries:
                    errors.append(str(exc))
                    raise FetchError(f"{exc} (after {attempt + 1} attempts)") from exc
                errors.append(str(exc))
                cap_ms = self._cfg.retry_backoff_base_ms * (2**attempt)
                await self._sleep(self._rng.uniform(0, cap_ms) / _MS_PER_S)
                attempt += 1

    async def _checked_ip(self, url: httpx.URL) -> str:
        if url.scheme not in self._cfg.allowed_schemes:
            raise FetchRejectedError(f"scheme {url.scheme or '(none)'!r} not allowed")
        host = url.host
        if not host:
            raise FetchRejectedError("URL has no host")
        port = url.port or _DEFAULT_PORTS[url.scheme]
        try:
            ipaddress.ip_address(host)
            addrs = [host]
        except ValueError:
            try:
                addrs = await self._resolve(host, port)
            except OSError as exc:
                raise FetchError(f"cannot resolve {host!r}: {exc}") from exc
        if not addrs:
            raise FetchError(f"{host!r} resolved to no address")
        if self._cfg.block_non_global_addresses:
            bad = [a for a in addrs if is_blocked_address(a)]
            if bad:
                raise FetchBlockedError(f"{host!r} resolves to non-public address {bad[0]}")
        return addrs[0]

    async def _attempt(self, original: str) -> FetchedMedia:
        url = _parse(original)
        for _hop in range(self._cfg.max_redirects + 1):
            ip = await self._checked_ip(url)
            request = self._client.build_request(
                "GET",
                url.copy_with(host=ip),
                headers={"Host": url.netloc.decode("ascii")},
                extensions={"sni_hostname": url.host} if url.scheme == "https" else {},
            )
            try:
                resp = await self._client.send(request, stream=True)
            except httpx.TimeoutException:
                raise
            except httpx.TransportError as exc:
                raise _RetryableError(f"{type(exc).__name__}: {exc}") from exc
            try:
                location = resp.headers.get("location")
                if resp.status_code in _REDIRECT_CODES and location:
                    url = _parse(str(url.join(location)))
                    continue
                if resp.status_code >= _HTTP_SERVER_ERROR_FROM:
                    raise _RetryableError(f"HTTP {resp.status_code}")
                if resp.status_code >= _HTTP_ERROR_FROM:
                    raise FetchError(f"HTTP {resp.status_code}")
                data = await self._read_capped(resp)
                return FetchedMedia(
                    url=original,
                    final_url=str(url),
                    ip=ip,
                    data=data,
                    content_type=resp.headers.get("content-type"),
                    status=resp.status_code,
                )
            finally:
                await resp.aclose()
        raise FetchError(f"more than {self._cfg.max_redirects} redirects")

    async def _read_capped(self, resp: httpx.Response) -> bytes:
        cap = self._cfg.max_bytes
        declared = resp.headers.get("content-length")
        if declared is not None and declared.isdigit() and int(declared) > cap:
            raise FetchTooLargeError(f"Content-Length {declared} > {cap}")
        buf = bytearray()
        try:
            async for chunk in resp.aiter_bytes():
                buf.extend(chunk)
                if len(buf) > cap:
                    raise FetchTooLargeError(f"body exceeds {cap} bytes")
        except httpx.TimeoutException:
            raise
        except httpx.TransportError as exc:
            raise _RetryableError(f"{type(exc).__name__}: {exc}") from exc
        return bytes(buf)


def _parse(url: str) -> httpx.URL:
    try:
        return httpx.URL(url)
    except httpx.InvalidURL as exc:
        raise FetchRejectedError(f"invalid URL: {exc}") from exc


def _host_of(url: str) -> str:
    try:
        return httpx.URL(url).host
    except httpx.InvalidURL:
        return ""
