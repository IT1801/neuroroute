"""INGEST stage: turn a Request's attachments and media links into text and/or
vision-ready images.

Routing rules (user decisions):
- image that is mostly text, OCR'd confidently -> OCR text joins the TEXT route (T1 allowed)
- other image, or a mostly-text image with low OCR confidence -> VISION route (T2/T3 only)
- video -> scene keyframes to the VISION route + transcript of the sound track if speech
- audio -> transcript joins the TEXT route
- uri attachments and image/video links in the text are downloaded (http/https only)
- a failing item is dropped with a note; NoUsableInputError only if nothing usable is left
- over-long audio/video: only the first N seconds are used, with a note
- a video whose transcript fails keeps its frames, with a note
"""

from __future__ import annotations

import asyncio
import shutil
import tempfile
from pathlib import Path

from neuroroute.core.context import Context
from neuroroute.core.contracts.enums import Modality, SpanKind
from neuroroute.core.contracts.request import Request
from neuroroute.pipeline.ingest import _acquire, _steps
from neuroroute.pipeline.ingest._internal import gather_all, now_ms
from neuroroute.pipeline.ingest.base import (
    IngestResult,
    MediaFailure,
    MediaKind,
    MediaLink,
    Route,
    SpeechRecognizer,
)
from neuroroute.pipeline.ingest.config import IngestConfig
from neuroroute.pipeline.ingest.errors import (
    IngestError,
    MediaTooLargeError,
    NoUsableInputError,
)
from neuroroute.pipeline.ingest.modality.detect import find_media_links
from neuroroute.providers.fetch.base import MediaFetcher

_TMP_PREFIX = "nr_ingest_"


def _sources(request: Request, links: list[MediaLink]) -> list[_acquire.Source]:
    out = [
        _acquire.Source(index=i, source="attachment", attachment=att, url=att.uri)
        for i, att in enumerate(request.attachments)
    ]
    base = len(out)
    out += [
        _acquire.Source(index=base + j, source="link", url=lk.url) for j, lk in enumerate(links)
    ]
    return out


def _failure(src: _acquire.Source, exc: IngestError) -> MediaFailure:
    return MediaFailure(
        attachment_index=src.index,
        source=src.source,
        url=src.url,
        reason_key=exc.reason_key,
        error=f"{type(exc).__name__}: {exc}",
    )


def _nothing_usable(request: Request, links: list[MediaLink]) -> bool:
    """True when the request text is empty once the media links are removed."""
    text = request.text
    for lk in links:
        text = text.replace(lk.url, "")
    return not text.strip()


class LocalIngestor:
    """Ingestor running every media step on the local machine. Network use: downloads
    through the injected MediaFetcher, and faster-whisper's one-time model download.

    Never raises for a single bad item: it is dropped, recorded in `failures`, noted in
    `extracted_text`, and its span is ok=False. Raises NoUsableInputError when every
    item failed and the request has no other text.
    """

    def __init__(self, cfg: IngestConfig, asr: SpeechRecognizer, fetcher: MediaFetcher) -> None:
        self._cfg = cfg
        self._asr = asr
        self._fetcher = fetcher

    async def ingest(self, request: Request, ctx: Context) -> IngestResult:
        # The stage's one `ingest` span (the orchestrator adds none when this runs).
        meta = {"node": "ingest", "attachments": [a.modality.value for a in request.attachments]}
        async with ctx.span(SpanKind.INGEST, "ingest", from_=["input"], meta=meta) as span:
            t0 = now_ms(ctx)
            result = await self._ingest(request, ctx, t0)
            span.meta.update(
                route=result.route.value,
                n_media=len(result.media),
                kinds=[m.kind.value for m in result.media],
                n_images=len(result.images),
                n_linked_media=len(result.linked_media),
                dropped=[f.model_dump() for f in result.failures],
                warnings=[w.model_dump() for w in result.warnings],
                has_extracted_text=result.extracted_text is not None,
            )
            return result

    async def _ingest(self, request: Request, ctx: Context, t0: float) -> IngestResult:
        cfg = self._cfg
        links = find_media_links(request.text, cfg.detection)
        sources = _sources(request, links)
        if not sources:
            return IngestResult(
                route=Route.TEXT,
                modality=frozenset({Modality.TEXT}),
                ms=now_ms(ctx) - t0,
            )
        limit = cfg.limits.max_attachments
        over = [
            _steps.Outcome(failure=_failure(s, MediaTooLargeError(f"more than {limit} media")))
            for s in sources[limit:]
        ]
        workdir = Path(await asyncio.to_thread(tempfile.mkdtemp, prefix=_TMP_PREFIX))
        try:
            outcomes = await gather_all([self._one(s, workdir, ctx) for s in sources[:limit]])
        finally:
            await asyncio.to_thread(shutil.rmtree, workdir, True)
        outcomes += over

        failures = sorted(
            (o.failure for o in outcomes if o.failure is not None),
            key=lambda f: f.attachment_index,
        )
        media = [o.media for o in outcomes if o.media is not None and o.failure is None]
        if not media and _nothing_usable(request, links):
            raise NoUsableInputError(
                "no attachment or link could be used and the request has no other text: "
                + "; ".join(f.error for f in failures)
            )
        kept = [o for o in outcomes if o.failure is None]
        vision = [img for o in kept for img in o.vision_images]
        route = Route.VISION if vision else Route.TEXT
        # Q-A3-6 (user decision): on the VISION route, OCR'd images are also shown to the
        # vision model, and their OCR text is still added.
        images = (
            sorted(
                vision + [img for o in kept for img in o.text_images],
                key=lambda im: (im.attachment_index, im.timestamp_s or 0.0),
            )
            if route is Route.VISION
            else []
        )
        extracted = sorted((e for o in kept for e in o.extracted), key=lambda e: e.attachment_index)
        warnings = sorted(
            [w for m in media if (w := _steps.truncation_warning(m)) is not None]
            + [w for o in kept for w in o.warnings],
            key=lambda w: (w.attachment_index, w.kind),
        )
        kinds = {m.kind for m in media}
        modality = {Modality.TEXT}
        if kinds & {MediaKind.IMAGE, MediaKind.VIDEO}:
            modality.add(Modality.IMAGE)
        if MediaKind.AUDIO in kinds or any(m.has_audio_stream for m in media):
            modality.add(Modality.AUDIO)
        return IngestResult(
            route=route,
            modality=frozenset(modality),
            media=sorted(media, key=lambda m: m.attachment_index),
            linked_media=links,
            extracted=extracted,
            failures=failures,
            warnings=warnings,
            extracted_text=_steps.prompt_text(extracted, failures, warnings, media, cfg),
            images=images,
            ocr=[s for o in kept for s in o.ocr],
            keyframes=[s for o in kept for s in o.keyframes],
            asr=[s for o in kept for s in o.asr],
            ms=now_ms(ctx) - t0,
        )

    async def _one(self, src: _acquire.Source, workdir: Path, ctx: Context) -> _steps.Outcome:
        """Acquire, detect and process one item; an IngestError drops it (Q-A3-5)."""
        try:
            meta = {"node": "modality", "attachment_index": src.index, "source": src.source}
            async with ctx.span(SpanKind.INGEST, "modality", meta=meta) as span:
                item = await _acquire.detect(src, self._fetcher, workdir, self._cfg, ctx)
                span.meta.update(
                    kind=item.media.kind.value, declared_mismatch=item.media.declared_mismatch
                )
            outcome = await self._process(item, workdir, ctx)
            return outcome.model_copy(update={"media": item.media})
        except IngestError as exc:
            return _steps.Outcome(failure=_failure(src, exc))

    async def _process(self, item: _acquire.Item, workdir: Path, ctx: Context) -> _steps.Outcome:
        kind = item.media.kind
        if kind is MediaKind.IMAGE:
            return await _steps.process_image(item, workdir, self._cfg, ctx)
        if kind is MediaKind.AUDIO:
            return await _steps.process_audio(item, self._asr, self._cfg, ctx)
        return await _steps.process_video(item, workdir, self._asr, self._cfg, ctx)
