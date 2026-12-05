"""LocalIngestor paths that need no local binaries (fetches use an in-memory transport)."""

from __future__ import annotations

import base64

import pytest

from neuroroute.core.contracts.enums import Modality, SpanKind
from neuroroute.core.contracts.request import Attachment
from neuroroute.pipeline.ingest.base import Ingestor, Route
from neuroroute.pipeline.ingest.config import IngestConfig
from neuroroute.pipeline.ingest.errors import NoUsableInputError
from neuroroute.pipeline.ingest.normalize import LocalIngestor
from neuroroute.providers.fetch.base import MediaFetchConfig
from tests.unit.ingest.conftest import (
    CtxFor,
    MockRoute,
    attach,
    make_ctx,
    make_request,
    mock_fetcher,
)
from tests.unit.ingest.fakes import FakeSpeechRecognizer

BAD = b"%PDF-1.7\n..."  # sniffs as unsupported


def _ingestor(
    cfg: IngestConfig, fetch_cfg: MediaFetchConfig, routes: dict[str, MockRoute] | None = None
) -> Ingestor:
    return LocalIngestor(cfg, FakeSpeechRecognizer(), mock_fetcher(fetch_cfg, routes or {}))


async def test_text_only_request(
    cfg: IngestConfig, fetch_cfg: MediaFetchConfig, ctx_for: CtxFor
) -> None:
    req = make_request("what is 2+2?")
    ctx = ctx_for(req)
    res = await _ingestor(cfg, fetch_cfg).ingest(req, ctx)
    assert res.route is Route.TEXT
    assert res.modality == frozenset({Modality.TEXT})
    assert res.extracted_text is None and res.images == [] and res.failures == []
    (span,) = ctx.spans
    assert (span.kind, span.meta["node"], span.meta["route"]) == (SpanKind.INGEST, "ingest", "text")


async def test_bad_attachment_is_dropped_with_note(
    cfg: IngestConfig, fetch_cfg: MediaFetchConfig, ctx_for: CtxFor
) -> None:
    req = make_request("what is this?", [attach(BAD, "application/pdf", Modality.IMAGE)])
    ctx = ctx_for(req)
    res = await _ingestor(cfg, fetch_cfg).ingest(req, ctx)
    assert res.route is Route.TEXT and res.media == []
    (f,) = res.failures
    assert (f.attachment_index, f.source, f.reason_key) == (0, "attachment", "unsupported")
    assert res.extracted_text == "[Attachment 1 could not be used: unsupported file format]"
    spans = {s.name: s for s in ctx.spans}
    assert spans["modality"].ok is False  # the failing step is recorded
    assert spans["ingest"].ok is True and spans["ingest"].meta["dropped"][0]["reason_key"] == (
        "unsupported"
    )


async def test_invalid_base64_dropped(
    cfg: IngestConfig, fetch_cfg: MediaFetchConfig, ctx_for: CtxFor
) -> None:
    att = Attachment(modality=Modality.IMAGE, data_b64="not base64!!", mime="image/png")
    req = make_request("look", [att])
    res = await _ingestor(cfg, fetch_cfg).ingest(req, ctx_for(req))
    assert [f.reason_key for f in res.failures] == ["unsupported"]


async def test_nothing_usable_raises(
    cfg: IngestConfig, fetch_cfg: MediaFetchConfig, ctx_for: CtxFor
) -> None:
    req = make_request("   ", [attach(BAD, "application/pdf", Modality.IMAGE)])
    with pytest.raises(NoUsableInputError):
        await _ingestor(cfg, fetch_cfg).ingest(req, ctx_for(req))


async def test_only_a_failed_link_is_nothing_usable(
    cfg: IngestConfig, fetch_cfg: MediaFetchConfig, ctx_for: CtxFor
) -> None:
    req = make_request("https://media.example/missing.png")  # 404
    with pytest.raises(NoUsableInputError):
        await _ingestor(cfg, fetch_cfg).ingest(req, ctx_for(req))


@pytest.mark.parametrize("uri", ["file:///etc/passwd", "/etc/passwd", "ftp://x.org/a.png"])
async def test_local_and_non_http_uris_rejected(
    cfg: IngestConfig, fetch_cfg: MediaFetchConfig, ctx_for: CtxFor, uri: str
) -> None:
    att = Attachment(modality=Modality.IMAGE, uri=uri, mime="image/png")
    req = make_request("look", [att])
    res = await _ingestor(cfg, fetch_cfg).ingest(req, ctx_for(req))
    (f,) = res.failures
    assert f.reason_key == "rejected" and f.url == uri
    assert "only public http(s) addresses" in (res.extracted_text or "")


async def test_failed_link_download_is_noted(
    cfg: IngestConfig, fetch_cfg: MediaFetchConfig, ctx_for: CtxFor
) -> None:
    url = "https://media.example/cat.png"
    req = make_request(f"what breed is {url} ?")
    res = await _ingestor(cfg, fetch_cfg, {url: (500, b"", {})}).ingest(req, ctx_for(req))
    (f,) = res.failures
    assert (f.source, f.url, f.reason_key, f.attachment_index) == ("link", url, "fetch", 0)
    assert [lk.url for lk in res.linked_media] == [url]


async def test_oversized_download_is_too_large(
    cfg: IngestConfig, fetch_cfg: MediaFetchConfig, ctx_for: CtxFor
) -> None:
    url = "https://media.example/big.png"
    small = fetch_cfg.model_copy(update={"max_bytes": 4})
    req = make_request(f"see {url}")
    ing = LocalIngestor(
        cfg, FakeSpeechRecognizer(), mock_fetcher(small, {url: (200, b"x" * 9, {})})
    )
    res = await ing.ingest(req, ctx_for(req))
    assert [f.reason_key for f in res.failures] == ["too_large"]


async def test_items_over_the_limit_are_dropped(
    cfg: IngestConfig, fetch_cfg: MediaFetchConfig, ctx_for: CtxFor
) -> None:
    n = cfg.limits.max_attachments + 2
    req = make_request("x", [attach(BAD, "application/pdf", Modality.IMAGE)] * n)
    res = await _ingestor(cfg, fetch_cfg).ingest(req, ctx_for(req))
    keys = [f.reason_key for f in res.failures]
    assert keys == ["unsupported"] * cfg.limits.max_attachments + ["too_large"] * 2


async def test_exhausted_budget_drops_with_timeout(
    cfg: IngestConfig, fetch_cfg: MediaFetchConfig
) -> None:
    # No time left: the media step must not start; the item is dropped as timed out.
    data = base64.b64decode(base64.b64encode(b"\0\0\0\x20ftypisom" + b"\0" * 32))
    req = make_request("x", [attach(data, "video/mp4", Modality.IMAGE)])
    res = await _ingestor(cfg, fetch_cfg).ingest(req, make_ctx(req, deadline_s=0.0))
    assert [f.reason_key for f in res.failures] == ["timeout"]
