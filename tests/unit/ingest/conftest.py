from __future__ import annotations

import base64
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from neuroroute.core.context import Context
from neuroroute.core.contracts.enums import Modality
from neuroroute.core.contracts.request import Attachment, Request
from neuroroute.pipeline.ingest.config import IngestConfig, load_ingest_config
from neuroroute.providers.fetch.base import MediaFetchConfig, load_media_fetch_config
from neuroroute.providers.fetch.http_media import HttpMediaFetcher, Resolver
from tests.pipeline_fakes import ctx_for as core_ctx

ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = ROOT / "config" / "base" / "modality.yaml"
MEDIA = ROOT / "tests" / "fixtures" / "media"
TEST_DEADLINE_S = 120.0
CtxFor = Callable[[Request], Context]


@pytest.fixture
def cfg() -> IngestConfig:
    return load_ingest_config(CONFIG_PATH)


def make_request(
    text: str,
    attachments: list[Attachment] | None = None,
    hints: dict[str, str] | None = None,
) -> Request:
    return Request(
        id="r_test",
        text=text,
        attachments=attachments or [],
        client_hints=hints or {},
        received_at=time.time(),
        token_count=len(text.split()),
    )


def attach(data: bytes, mime: str, modality: Modality) -> Attachment:
    return Attachment(modality=modality, data_b64=base64.b64encode(data).decode(), mime=mime)


def make_ctx(request: Request, deadline_s: float = TEST_DEADLINE_S) -> Context:
    return core_ctx(request, deadline_ms=deadline_s * 1e3)


@pytest.fixture
def ctx_for() -> CtxFor:
    return make_ctx


@pytest.fixture
def fetch_cfg() -> MediaFetchConfig:
    return load_media_fetch_config(CONFIG_PATH)


MockRoute = tuple[int, bytes, dict[str, str]]  # status, body, headers
PUBLIC_IP = "93.184.216.34"  # a global unicast address; never contacted (mock transport)


def original_url(request: httpx.Request) -> str:
    """The URL as the caller wrote it: the fetcher pins the IP and keeps the name in Host."""
    path = request.url.raw_path.decode("ascii")
    return f"{request.url.scheme}://{request.headers['host']}{path}"


async def _no_sleep(_s: float) -> None:
    return None


def fake_resolver(table: dict[str, list[str]] | None = None) -> Resolver:
    async def resolve(host: str, port: int) -> list[str]:
        return (table or {}).get(host, [PUBLIC_IP])

    return resolve


def mock_fetcher(
    cfg: MediaFetchConfig,
    routes: dict[str, MockRoute],
    resolver: Resolver | None = None,
    seen: list[httpx.Request] | None = None,
) -> HttpMediaFetcher:
    """Real HttpMediaFetcher over an in-memory transport and a fake resolver: no network,
    no DNS. Unknown URLs return 404. `seen` collects the requests actually sent."""

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        status, body, headers = routes.get(original_url(request), (404, b"", {}))
        return httpx.Response(status, content=body, headers=headers)

    return HttpMediaFetcher(
        cfg,
        transport=httpx.MockTransport(handler),
        resolver=resolver or fake_resolver(),
        sleep=_no_sleep,
    )
