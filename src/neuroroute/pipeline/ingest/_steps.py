"""Per-item processing steps of the ingest stage, each in its own span.

Span `meta.node` uses the agreed DAG-UI node ids: modality, ocr, keyframes, asr.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from neuroroute.core.context import Context
from neuroroute.core.contracts.enums import SpanKind
from neuroroute.pipeline.ingest._acquire import Item
from neuroroute.pipeline.ingest._internal import gather_all, now_ms
from neuroroute.pipeline.ingest.base import (
    AsrSignal,
    DetectedMedia,
    ExtractedText,
    KeyframeSignal,
    MediaFailure,
    MediaKind,
    MediaWarning,
    OcrSignal,
    PreparedImage,
    SpeechRecognizer,
)
from neuroroute.pipeline.ingest.config import IngestConfig
from neuroroute.pipeline.ingest.errors import IngestError
from neuroroute.pipeline.ingest.modality.audio import has_speech
from neuroroute.pipeline.ingest.modality.ocr import run_ocr
from neuroroute.pipeline.ingest.modality.video import extract_keyframes
from neuroroute.pipeline.ingest.modality.vision import open_image, prepare_image


class Outcome(BaseModel):
    """What one media item contributed to the IngestResult."""

    model_config = ConfigDict(frozen=True)

    media: DetectedMedia | None = None  # None when the item failed before detection ended
    failure: MediaFailure | None = None  # set when the item was dropped
    vision_images: list[PreparedImage] = []  # sent to a vision model
    text_images: list[PreparedImage] = []  # OCR'd; sent only if the route is VISION
    extracted: list[ExtractedText] = []
    ocr: list[OcrSignal] = []
    keyframes: list[KeyframeSignal] = []
    asr: list[AsrSignal] = []
    warnings: list[MediaWarning] = []


def _label(cfg: IngestConfig, source: str, index: int, text: str) -> str:
    template = getattr(cfg.text_labels, source)
    return str(template.format(n=index + 1, text=text))


async def process_image(item: Item, workdir: Path, cfg: IngestConfig, ctx: Context) -> Outcome:
    img = await asyncio.to_thread(open_image, item.data, cfg.limits.max_image_pixels)
    meta = {"node": "ocr", "attachment_index": item.index}
    async with ctx.span(SpanKind.INGEST, "ocr", meta=meta) as span:
        t0 = now_ms(ctx)
        ocr = await run_ocr(img, workdir, f"ocr_{item.index}", cfg.binaries.tesseract, cfg.ocr, ctx)
        # Q-A3-7: low-confidence OCR of a text image is not trusted; the image goes to VISION.
        used_as_text = ocr.mostly_text and ocr.mean_word_conf >= cfg.ocr.min_mean_conf_for_text
        sig = OcrSignal(
            attachment_index=item.index,
            word_count=ocr.word_count,
            confident_word_count=ocr.confident_word_count,
            mean_word_conf=ocr.mean_word_conf,
            text_coverage=ocr.text_coverage,
            mostly_text=ocr.mostly_text,
            used_as_text=used_as_text,
            ms=now_ms(ctx) - t0,
        )
        span.meta.update(sig.model_dump(exclude={"attachment_index"}))
    meta = {"node": "modality", "attachment_index": item.index}
    async with ctx.span(SpanKind.INGEST, "image_prep", meta=meta) as span:
        prepared = await asyncio.to_thread(
            prepare_image,
            img,
            max_side_px=cfg.image.max_side_px,
            jpeg_quality=cfg.image.jpeg_quality,
            source="attachment",
            attachment_index=item.index,
        )
        span.meta.update(width=prepared.width, height=prepared.height, n_bytes=prepared.n_bytes)
    if used_as_text:
        text = ExtractedText(attachment_index=item.index, source="ocr", text=ocr.text)
        return Outcome(text_images=[prepared], extracted=[text], ocr=[sig])
    return Outcome(vision_images=[prepared], ocr=[sig])


async def transcribe(
    item: Item, source: MediaKind, asr: SpeechRecognizer, cfg: IngestConfig, ctx: Context
) -> Outcome:
    meta = {"node": "asr", "attachment_index": item.index, "source": source.value}
    async with ctx.span(SpanKind.INGEST, "asr", meta=meta) as span:
        t0 = now_ms(ctx)
        tr = await asr.transcribe(item.path, ctx, _limit(item))
        speech = has_speech(tr, cfg.asr)
        sig = AsrSignal(
            attachment_index=item.index,
            source="video" if source is MediaKind.VIDEO else "audio",
            language=tr.language,
            language_prob=tr.language_prob,
            duration_s=tr.duration_s,
            speech_s=tr.speech_s,
            word_count=tr.word_count,
            mean_no_speech_prob=tr.mean_no_speech_prob,
            confidence=tr.confidence,
            has_speech=speech,
            model_load_ms=tr.model_load_ms,
            ms=now_ms(ctx) - t0,
        )
        span.meta.update(sig.model_dump(exclude={"attachment_index", "source"}))
    extracted = (
        [ExtractedText(attachment_index=item.index, source=sig.source, text=tr.text)]
        if speech
        else []
    )
    return Outcome(extracted=extracted, asr=[sig])


async def process_audio(
    item: Item, asr: SpeechRecognizer, cfg: IngestConfig, ctx: Context
) -> Outcome:
    return await transcribe(item, MediaKind.AUDIO, asr, cfg, ctx)


async def _keyframes(item: Item, workdir: Path, cfg: IngestConfig, ctx: Context) -> Outcome:
    meta = {"node": "keyframes", "attachment_index": item.index}
    async with ctx.span(SpanKind.INGEST, "keyframes", meta=meta) as span:
        t0 = now_ms(ctx)
        kf = await extract_keyframes(
            item.path,
            workdir,
            item.index,
            cfg.binaries.ffmpeg,
            cfg.video,
            cfg.image,
            ctx,
            _limit(item),
        )
        sig = KeyframeSignal(
            attachment_index=item.index,
            duration_s=item.media.duration_s or 0.0,
            candidates=kf.candidates,
            selected=len(kf.images),
            timestamps_s=kf.timestamps_s,
            ms=now_ms(ctx) - t0,
        )
        span.meta.update(candidates=sig.candidates, selected=sig.selected)
    return Outcome(vision_images=kf.images, keyframes=[sig])


async def process_video(
    item: Item, workdir: Path, asr: SpeechRecognizer, cfg: IngestConfig, ctx: Context
) -> Outcome:
    """Keyframes and (when there is a sound track) ASR run concurrently."""
    if not item.media.has_audio_stream:
        return await _keyframes(item, workdir, cfg, ctx)
    frames, speech = await gather_all(
        [_keyframes(item, workdir, cfg, ctx), _soundtrack(item, asr, cfg, ctx)]
    )
    return Outcome(
        vision_images=frames.vision_images,
        keyframes=frames.keyframes,
        extracted=speech.extracted,
        asr=speech.asr,
        warnings=speech.warnings,
    )


async def _soundtrack(
    item: Item, asr: SpeechRecognizer, cfg: IngestConfig, ctx: Context
) -> Outcome:
    """Q-A3-16: a failed sound-track transcript keeps the video's frames, with a note.
    The asr span is already ok=False with the error."""
    try:
        return await transcribe(item, MediaKind.VIDEO, asr, cfg, ctx)
    except IngestError as exc:
        warning = MediaWarning(
            attachment_index=item.index,
            kind="asr_failed",
            detail=f"{type(exc).__name__}: {exc}",
        )
        return Outcome(warnings=[warning])


def _limit(item: Item) -> float | None:
    """Seconds to process: only set when the item is truncated (Q-A3-8)."""
    return item.media.processed_s if item.media.truncated else None


def truncation_warning(media: DetectedMedia) -> MediaWarning | None:
    if not media.truncated:
        return None
    return MediaWarning(
        attachment_index=media.attachment_index,
        kind="truncated",
        detail=f"duration {media.duration_s}s, processed first {media.processed_s}s",
    )


def failure_note(f: MediaFailure, cfg: IngestConfig) -> str:
    reason = cfg.text_labels.failure_reasons.get(f.reason_key, f.reason_key)
    return cfg.text_labels.failed.format(n=f.attachment_index + 1, reason=reason)


def warning_note(w: MediaWarning, media: DetectedMedia | None, cfg: IngestConfig) -> str:
    n = w.attachment_index + 1
    if w.kind == "asr_failed":
        return cfg.text_labels.asr_failed.format(n=n)
    duration = f"{media.duration_s:.0f}" if media and media.duration_s is not None else "?"
    limit = f"{media.processed_s:.0f}" if media and media.processed_s is not None else "?"
    return cfg.text_labels.truncated.format(n=n, duration=duration, limit=limit)


def prompt_text(
    extracted: list[ExtractedText],
    failures: list[MediaFailure],
    warnings: list[MediaWarning],
    media: list[DetectedMedia],
    cfg: IngestConfig,
) -> str | None:
    """Labelled extracted text, then a note per dropped item, then a note per partly
    used item; None if there is nothing."""
    by_index = {m.attachment_index: m for m in media}
    blocks = [_label(cfg, e.source, e.attachment_index, e.text) for e in extracted if e.text]
    blocks += [failure_note(f, cfg) for f in failures]
    blocks += [warning_note(w, by_index.get(w.attachment_index), cfg) for w in warnings]
    return cfg.text_labels.separator.join(blocks) if blocks else None
