"""Ingest against the real local tools (tesseract, ffmpeg, faster-whisper) on the media
fixtures. Offline: no network, except faster-whisper's one-time model download on a
machine that has never loaded `base` (those tests carry the `integration` marker).
"""

from __future__ import annotations

import shutil

import pytest

from neuroroute.core.contracts.enums import Modality
from neuroroute.core.contracts.request import Attachment
from neuroroute.pipeline.ingest.base import MediaKind, Route
from neuroroute.pipeline.ingest.config import IngestConfig
from neuroroute.pipeline.ingest.errors import MediaProcessingError
from neuroroute.pipeline.ingest.modality.audio import WhisperSpeechRecognizer
from neuroroute.pipeline.ingest.normalize import LocalIngestor
from neuroroute.providers.fetch.base import MediaFetchConfig, load_media_fetch_config
from tests.unit.ingest.conftest import (
    CONFIG_PATH,
    MEDIA,
    CtxFor,
    attach,
    make_request,
    mock_fetcher,
)
from tests.unit.ingest.fakes import FakeSpeechRecognizer

needs_tools = pytest.mark.skipif(
    not (shutil.which("tesseract") and shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="tesseract/ffmpeg not installed",
)
pytestmark = needs_tools
# Tests that should not touch the network get a fetcher whose every URL is a 404.
NO_NET = mock_fetcher(load_media_fetch_config(CONFIG_PATH), {})


def _media(name: str, mime: str, modality: Modality) -> Attachment:
    return attach((MEDIA / name).read_bytes(), mime, modality)


async def test_text_heavy_image_goes_to_ocr_text_route(cfg: IngestConfig, ctx_for: CtxFor) -> None:
    req = make_request("What was the total?", [_media("receipt.png", "image/png", Modality.IMAGE)])
    ctx = ctx_for(req)
    res = await LocalIngestor(cfg, FakeSpeechRecognizer(), NO_NET).ingest(req, ctx)
    assert res.route is Route.TEXT
    assert res.images == []
    (ocr,) = res.ocr
    assert ocr.mostly_text
    assert ocr.mean_word_conf > 0.5
    assert res.extracted_text is not None
    assert "TOTAL" in res.extracted_text and "16.77" in res.extracted_text
    assert res.extracted_text.startswith("[Text extracted from image 1 (OCR)]")
    assert {"ingest", "modality", "ocr"} <= {s.meta["node"] for s in ctx.spans}


async def test_photo_goes_to_vision_route(cfg: IngestConfig, ctx_for: CtxFor) -> None:
    req = make_request("Describe this.", [_media("photo.jpg", "image/jpeg", Modality.IMAGE)])
    res = await LocalIngestor(cfg, FakeSpeechRecognizer(), NO_NET).ingest(req, ctx_for(req))
    assert res.route is Route.VISION
    assert not res.ocr[0].mostly_text
    assert res.extracted_text is None
    (part,) = res.image_parts("low")
    assert part.image_url.url.startswith("data:image/jpeg;base64,")
    assert res.modality == frozenset({Modality.TEXT, Modality.IMAGE})


async def test_receipt_plus_photo_sends_both_images(cfg: IngestConfig, ctx_for: CtxFor) -> None:
    req = make_request(
        "Compare these",
        [
            _media("receipt.png", "image/png", Modality.IMAGE),
            _media("photo.jpg", "image/jpeg", Modality.IMAGE),
        ],
    )
    res = await LocalIngestor(cfg, FakeSpeechRecognizer(), NO_NET).ingest(req, ctx_for(req))
    assert res.route is Route.VISION
    assert [im.attachment_index for im in res.images] == [0, 1]  # Q-A3-6
    assert res.extracted_text is not None


async def test_video_keyframes_and_asr(cfg: IngestConfig, ctx_for: CtxFor) -> None:
    asr = FakeSpeechRecognizer("a red then yellow then blue screen")
    req = make_request("What happens?", [_media("scenes_speech.mp4", "video/mp4", Modality.IMAGE)])
    ctx = ctx_for(req)
    res = await LocalIngestor(cfg, asr, NO_NET).ingest(req, ctx)
    assert res.route is Route.VISION
    assert res.media[0].kind is MediaKind.VIDEO and res.media[0].has_audio_stream
    (kf,) = res.keyframes
    assert kf.timestamps_s == pytest.approx([0.0, 2.0, 4.0])
    assert len(res.images) == 3 and all(im.source == "keyframe" for im in res.images)
    assert res.extracted_text is not None and "yellow" in res.extracted_text
    assert len(asr.calls) == 1
    assert {"keyframes", "asr"} <= {s.meta["node"] for s in ctx.spans}


async def test_silent_video_skips_asr(cfg: IngestConfig, ctx_for: CtxFor) -> None:
    asr = FakeSpeechRecognizer()
    req = make_request("What is this?", [_media("scenes_silent.mp4", "video/mp4", Modality.IMAGE)])
    res = await LocalIngestor(cfg, asr, NO_NET).ingest(req, ctx_for(req))
    assert res.media[0].has_audio_stream is False
    assert asr.calls == [] and res.asr == [] and res.extracted_text is None
    assert len(res.images) == 3
    assert res.modality == frozenset({Modality.TEXT, Modality.IMAGE})


async def test_keyframe_cap(cfg: IngestConfig, ctx_for: CtxFor) -> None:
    capped = cfg.model_copy(update={"video": cfg.video.model_copy(update={"max_keyframes": 2})})
    req = make_request("?", [_media("scenes_silent.mp4", "video/mp4", Modality.IMAGE)])
    res = await LocalIngestor(capped, FakeSpeechRecognizer(), NO_NET).ingest(req, ctx_for(req))
    assert res.keyframes[0].candidates == 3
    assert res.keyframes[0].timestamps_s == pytest.approx([0.0, 4.0])


async def test_long_video_is_truncated_with_note(cfg: IngestConfig, ctx_for: CtxFor) -> None:
    # Q-A3-8: a 6 s video with a 3 s limit -> frames only from the first 3 s, plus a note.
    short = cfg.model_copy(update={"video": cfg.video.model_copy(update={"max_duration_s": 3})})
    asr = FakeSpeechRecognizer()
    req = make_request("?", [_media("scenes_speech.mp4", "video/mp4", Modality.IMAGE)])
    res = await LocalIngestor(short, asr, NO_NET).ingest(req, ctx_for(req))
    (m,) = res.media
    assert m.truncated and m.processed_s == 3 and m.duration_s == pytest.approx(6.0)
    assert res.keyframes[0].timestamps_s == pytest.approx([0.0, 2.0])
    assert asr.max_s == [3]
    assert [w.kind for w in res.warnings] == ["truncated"]
    assert res.failures == []
    assert "[Media 1 is 6s long; only the first 3s were used]" in (res.extracted_text or "")


async def test_long_audio_is_truncated(cfg: IngestConfig, ctx_for: CtxFor) -> None:
    short = cfg.model_copy(update={"asr": cfg.asr.model_copy(update={"max_audio_duration_s": 2})})
    asr = FakeSpeechRecognizer()
    req = make_request("?", [_media("speech.m4a", "audio/mp4", Modality.AUDIO)])
    res = await LocalIngestor(short, asr, NO_NET).ingest(req, ctx_for(req))
    assert res.media[0].truncated and asr.max_s == [2]


async def test_short_media_not_truncated(cfg: IngestConfig, ctx_for: CtxFor) -> None:
    asr = FakeSpeechRecognizer()
    req = make_request("?", [_media("speech.m4a", "audio/mp4", Modality.AUDIO)])
    res = await LocalIngestor(cfg, asr, NO_NET).ingest(req, ctx_for(req))
    assert not res.media[0].truncated and asr.max_s == [None] and res.warnings == []


async def test_video_keeps_frames_when_asr_fails(cfg: IngestConfig, ctx_for: CtxFor) -> None:
    # Q-A3-16
    asr = FakeSpeechRecognizer()
    asr.fail = MediaProcessingError("decoder exploded")
    req = make_request("?", [_media("scenes_speech.mp4", "video/mp4", Modality.IMAGE)])
    ctx = ctx_for(req)
    res = await LocalIngestor(cfg, asr, NO_NET).ingest(req, ctx)
    assert res.route is Route.VISION and len(res.images) == 3
    assert res.failures == [] and [w.kind for w in res.warnings] == ["asr_failed"]
    assert res.extracted_text == (
        "[The sound track of video 1 could not be transcribed; only its frames were used]"
    )
    assert {s.name: s.ok for s in ctx.spans}["asr"] is False


async def test_bad_item_dropped_good_item_kept(cfg: IngestConfig, ctx_for: CtxFor) -> None:
    req = make_request(
        "What is this?",
        [
            attach(b"%PDF-1.7 nope", "application/pdf", Modality.IMAGE),
            _media("photo.jpg", "image/jpeg", Modality.IMAGE),
        ],
    )
    res = await LocalIngestor(cfg, FakeSpeechRecognizer(), NO_NET).ingest(req, ctx_for(req))
    assert res.route is Route.VISION
    assert [im.attachment_index for im in res.images] == [1]
    assert [f.attachment_index for f in res.failures] == [0]
    assert res.extracted_text == "[Attachment 1 could not be used: unsupported file format]"


async def test_low_ocr_confidence_goes_to_vision(cfg: IngestConfig, ctx_for: CtxFor) -> None:
    # Q-A3-7: raise the bar above the receipt's mean confidence (~0.90).
    strict = cfg.model_copy(
        update={"ocr": cfg.ocr.model_copy(update={"min_mean_conf_for_text": 0.99})}
    )
    req = make_request("Total?", [_media("receipt.png", "image/png", Modality.IMAGE)])
    res = await LocalIngestor(strict, FakeSpeechRecognizer(), NO_NET).ingest(req, ctx_for(req))
    (ocr,) = res.ocr
    assert ocr.mostly_text and not ocr.used_as_text
    assert res.route is Route.VISION and len(res.images) == 1
    assert res.extracted_text is None


async def test_media_link_is_fetched_and_ocrd(
    cfg: IngestConfig, fetch_cfg: MediaFetchConfig, ctx_for: CtxFor
) -> None:
    url = "https://media.example/receipt.png"
    body = (MEDIA / "receipt.png").read_bytes()
    fetcher = mock_fetcher(fetch_cfg, {url: (200, body, {"content-type": "image/png"})})
    req = make_request(f"What was the total on {url} ?")
    ctx = ctx_for(req)
    res = await LocalIngestor(cfg, FakeSpeechRecognizer(), fetcher).ingest(req, ctx)
    (m,) = res.media
    assert (m.source, m.url, m.declared_mime, m.declared_modality) == (
        "link",
        url,
        "image/png",
        None,
    )
    assert res.route is Route.TEXT and "16.77" in (res.extracted_text or "")
    assert "media_fetch" in {s.name for s in ctx.spans}


async def test_uri_attachment_video_is_fetched(
    cfg: IngestConfig, fetch_cfg: MediaFetchConfig, ctx_for: CtxFor
) -> None:
    url = "http://media.example/clip"
    body = (MEDIA / "scenes_silent.mp4").read_bytes()
    fetcher = mock_fetcher(fetch_cfg, {url: (200, body, {})})
    att = Attachment(modality=Modality.IMAGE, uri=url, mime="video/mp4")
    req = make_request("What happens?", [att])
    res = await LocalIngestor(cfg, FakeSpeechRecognizer(), fetcher).ingest(req, ctx_for(req))
    assert res.media[0].kind is MediaKind.VIDEO and len(res.images) == 3


@pytest.mark.integration
async def test_real_whisper_on_spoken_audio(cfg: IngestConfig, ctx_for: CtxFor) -> None:
    asr = WhisperSpeechRecognizer(cfg.asr, cfg.binaries.ffmpeg)
    req = make_request("Summarise", [_media("speech.m4a", "audio/mp4", Modality.AUDIO)])
    res = await LocalIngestor(cfg, asr, NO_NET).ingest(req, ctx_for(req))
    assert res.route is Route.TEXT
    (sig,) = res.asr
    assert sig.has_speech and sig.language == "en"
    assert res.extracted_text is not None
    text = res.extracted_text.lower()
    assert "quarterly" in text and "thursday" in text
    assert res.modality == frozenset({Modality.TEXT, Modality.AUDIO})


@pytest.mark.integration
async def test_real_whisper_on_video_sound_track(cfg: IngestConfig, ctx_for: CtxFor) -> None:
    asr = WhisperSpeechRecognizer(cfg.asr, cfg.binaries.ffmpeg)
    req = make_request("?", [_media("scenes_speech.mp4", "video/mp4", Modality.IMAGE)])
    res = await LocalIngestor(cfg, asr, NO_NET).ingest(req, ctx_for(req))
    assert res.asr[0].source == "video" and res.asr[0].has_speech
    assert res.extracted_text is not None and "yellow" in res.extracted_text.lower()
