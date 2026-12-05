"""Getting the bytes of one media item (inline base64, or a download for a uri
attachment / media link) and detecting what it is."""

from __future__ import annotations

import asyncio
import base64
import binascii
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from neuroroute.core.context import Context
from neuroroute.core.contracts.enums import Modality
from neuroroute.core.contracts.request import Attachment
from neuroroute.pipeline.ingest.base import DetectedMedia, MediaKind, MediaSource
from neuroroute.pipeline.ingest.config import IngestConfig
from neuroroute.pipeline.ingest.errors import (
    IngestTimeoutError,
    MediaFetchError,
    MediaRejectedError,
    MediaTooLargeError,
    UnsupportedMediaError,
)
from neuroroute.pipeline.ingest.modality.detect import classify_container, probe, sniff
from neuroroute.providers.fetch.base import (
    FetchError,
    FetchRejectedError,
    FetchTimeoutError,
    FetchTooLargeError,
    MediaFetcher,
)

_DECLARED_FOR_KIND = {MediaKind.IMAGE: Modality.IMAGE, MediaKind.AUDIO: Modality.AUDIO}


class Source(BaseModel):
    """One media item to ingest: an attachment, or a link found in the request text."""

    model_config = ConfigDict(frozen=True)

    index: int
    source: MediaSource
    attachment: Attachment | None = None
    url: str | None = None  # the uri of a uri attachment, or the link


class Item(BaseModel):
    """One acquired, detected media item."""

    model_config = ConfigDict(frozen=True)

    index: int
    data: bytes
    path: Path
    media: DetectedMedia


def _decode(b64: str, index: int, cfg: IngestConfig) -> bytes:
    try:
        data = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise UnsupportedMediaError(f"media {index}: invalid base64: {exc}") from exc
    _check_size(data, index, cfg)
    return data


def _check_size(data: bytes, index: int, cfg: IngestConfig) -> None:
    if len(data) > cfg.limits.max_attachment_bytes:
        raise MediaTooLargeError(
            f"media {index}: {len(data)} bytes > {cfg.limits.max_attachment_bytes}"
        )


async def _download(
    url: str, index: int, fetcher: MediaFetcher, ctx: Context
) -> tuple[bytes, str | None]:
    """Fetch through the provider; map its errors onto the ingest taxonomy."""
    try:
        fetched = await fetcher.fetch(url, ctx)
    except FetchRejectedError as exc:
        raise MediaRejectedError(f"media {index}: {exc}") from exc
    except FetchTooLargeError as exc:
        raise MediaTooLargeError(f"media {index}: {exc}") from exc
    except FetchTimeoutError as exc:
        raise IngestTimeoutError(f"media {index}: {exc}") from exc
    except FetchError as exc:
        raise MediaFetchError(f"media {index}: {exc}") from exc
    return fetched.data, fetched.content_type


async def acquire(
    src: Source, fetcher: MediaFetcher, cfg: IngestConfig, ctx: Context
) -> tuple[bytes, str | None]:
    """Bytes and declared mime. Inline data wins over `uri`; non-http(s) uris
    (file://, local paths) are rejected by the fetcher's scheme allow-list."""
    att = src.attachment
    if att is not None and att.data_b64 is not None:
        return _decode(att.data_b64, src.index, cfg), att.mime
    url = att.uri if att is not None else src.url
    if not url:
        raise UnsupportedMediaError(f"media {src.index}: neither data_b64 nor uri")
    data, content_type = await _download(url, src.index, fetcher, ctx)
    _check_size(data, src.index, cfg)
    return data, att.mime if att is not None else content_type


def _mismatch(declared_mime: str | None, declared: Modality | None, kind: MediaKind) -> bool:
    if declared_mime is not None:
        top = declared_mime.split(";", 1)[0].split("/", 1)[0].strip().lower()
        if top != kind.value:
            return True
    expected = _DECLARED_FOR_KIND.get(kind)
    return declared is not None and expected is not None and declared is not expected


async def detect(
    src: Source, fetcher: MediaFetcher, workdir: Path, cfg: IngestConfig, ctx: Context
) -> Item:
    data, declared_mime = await acquire(src, fetcher, cfg, ctx)
    sniffed = sniff(data, cfg.detection)
    path = workdir / f"media_{src.index}"
    duration: float | None = None
    has_audio: bool | None = None
    truncated = False
    processed_s: float | None = None
    kind = sniffed.kind
    if kind is not MediaKind.IMAGE:
        await asyncio.to_thread(path.write_bytes, data)
        p = await probe(path, cfg.binaries.ffprobe, cfg.video, ctx)
        kind = classify_container(sniffed, p)
        duration = p.duration_s
        limit = (
            cfg.video.max_duration_s if kind is MediaKind.VIDEO else cfg.asr.max_audio_duration_s
        )
        truncated = duration > limit  # Q-A3-8: use the first `limit` seconds
        processed_s = min(duration, limit)
        has_audio = p.has_audio if kind is MediaKind.VIDEO else None
    declared_modality = src.attachment.modality if src.attachment is not None else None
    media = DetectedMedia(
        attachment_index=src.index,
        source=src.source,
        url=src.url,
        kind=kind,
        sniffed_mime=sniffed.mime,
        declared_mime=declared_mime,
        declared_modality=declared_modality,
        declared_mismatch=_mismatch(declared_mime, declared_modality, kind),
        n_bytes=len(data),
        duration_s=duration,
        has_audio_stream=has_audio,
        truncated=truncated,
        processed_s=processed_s,
    )
    return Item(index=src.index, data=data, path=path, media=media)
