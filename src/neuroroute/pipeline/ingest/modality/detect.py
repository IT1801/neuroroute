"""Deterministic modality detection: magic-number sniffing, ffprobe for containers,
and media-link detection in the request text. No ML (user decision)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from neuroroute.core.context import Context
from neuroroute.pipeline.ingest._internal import run_subprocess
from neuroroute.pipeline.ingest.base import MediaKind, MediaLink
from neuroroute.pipeline.ingest.config import DetectionConfig, VideoConfig
from neuroroute.pipeline.ingest.errors import MediaProcessingError, UnsupportedMediaError


class Sniffed(BaseModel):
    model_config = ConfigDict(frozen=True)

    mime: str
    # None: a container (mp4/mov/webm/mkv/ogg) whose kind ffprobe decides.
    kind: MediaKind | None


class Probe(BaseModel):
    model_config = ConfigDict(frozen=True)

    duration_s: float
    has_video: bool
    has_audio: bool


# (offset, magic, mime, kind). Order matters: the first match wins.
_MAGIC: list[tuple[int, bytes, str, MediaKind | None]] = [
    (0, b"\x89PNG\r\n\x1a\n", "image/png", MediaKind.IMAGE),
    (0, b"\xff\xd8\xff", "image/jpeg", MediaKind.IMAGE),
    (0, b"GIF87a", "image/gif", MediaKind.IMAGE),
    (0, b"GIF89a", "image/gif", MediaKind.IMAGE),
    (0, b"BM", "image/bmp", MediaKind.IMAGE),
    (0, b"II*\x00", "image/tiff", MediaKind.IMAGE),
    (0, b"MM\x00*", "image/tiff", MediaKind.IMAGE),
    (0, b"fLaC", "audio/flac", MediaKind.AUDIO),
    (0, b"ID3", "audio/mpeg", MediaKind.AUDIO),
    (0, b"\xff\xfb", "audio/mpeg", MediaKind.AUDIO),
    (0, b"\xff\xf3", "audio/mpeg", MediaKind.AUDIO),
    (0, b"\xff\xf2", "audio/mpeg", MediaKind.AUDIO),
    (0, b"OggS", "application/ogg", None),
    (0, b"\x1a\x45\xdf\xa3", "video/webm", None),  # EBML: webm / mkv
]
_RIFF = b"RIFF"
_RIFF_TYPES: dict[bytes, tuple[str, MediaKind]] = {
    b"WEBP": ("image/webp", MediaKind.IMAGE),
    b"WAVE": ("audio/wav", MediaKind.AUDIO),
    b"AVI ": ("video/x-msvideo", MediaKind.VIDEO),
}
_FTYP = b"ftyp"
_FTYP_AUDIO_BRANDS = {b"M4A ", b"M4B ", b"M4P "}
_FTYP_IMAGE_BRANDS = {b"heic", b"heix", b"mif1", b"avif"}
_FTYP_QT_BRAND = b"qt  "


def sniff(data: bytes, cfg: DetectionConfig) -> Sniffed:
    """Identify a format from its leading bytes. Raises UnsupportedMediaError."""
    head = data[: cfg.sniff_bytes]
    if head[:4] == _RIFF and len(head) >= 12 and head[8:12] in _RIFF_TYPES:
        mime, kind = _RIFF_TYPES[head[8:12]]
        return Sniffed(mime=mime, kind=kind)
    if head[4:8] == _FTYP:
        brand = head[8:12]
        if brand in _FTYP_IMAGE_BRANDS:
            raise UnsupportedMediaError(f"unsupported image format (ftyp brand {brand!r})")
        if brand in _FTYP_AUDIO_BRANDS:
            return Sniffed(mime="audio/mp4", kind=MediaKind.AUDIO)
        mime = "video/quicktime" if brand == _FTYP_QT_BRAND else "video/mp4"
        return Sniffed(mime=mime, kind=None)
    for offset, magic, magic_mime, magic_kind in _MAGIC:
        if head[offset : offset + len(magic)] == magic:
            return Sniffed(mime=magic_mime, kind=magic_kind)
    raise UnsupportedMediaError("attachment matches no supported image/audio/video format")


async def probe(path: Path, binary: str, cfg: VideoConfig, ctx: Context) -> Probe:
    """ffprobe duration and stream types. Cover art in audio files is not video."""
    out, _ = await run_subprocess(
        [
            binary,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        cfg.ffprobe_timeout_ms,
        ctx,
        "ffprobe",
    )
    try:
        info = json.loads(out)
        streams = info.get("streams", [])
        has_video = any(
            s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
            for s in streams
        )
        has_audio = any(s.get("codec_type") == "audio" for s in streams)
        duration_s = float(info.get("format", {}).get("duration", 0.0))
    except (ValueError, TypeError, AttributeError) as exc:
        raise MediaProcessingError(f"ffprobe: unreadable output: {exc}") from exc
    return Probe(duration_s=duration_s, has_video=has_video, has_audio=has_audio)


def classify_container(sniffed: Sniffed, p: Probe) -> MediaKind:
    """Kind of a sniffed file after probing: a video stream makes it VIDEO."""
    if sniffed.kind is not None and sniffed.kind is not MediaKind.VIDEO:
        return sniffed.kind
    if p.has_video:
        return MediaKind.VIDEO
    if p.has_audio:
        return MediaKind.AUDIO
    raise UnsupportedMediaError(f"{sniffed.mime} has no audio or video stream")


def find_media_links(text: str, cfg: DetectionConfig) -> list[MediaLink]:
    """Image / video URLs in the text, by file extension. Order of appearance."""
    exts = {e.lower(): MediaKind.IMAGE for e in cfg.link_image_extensions}
    exts.update({e.lower(): MediaKind.VIDEO for e in cfg.link_video_extensions})
    if not exts:
        return []
    alt = "|".join(re.escape(e) for e in sorted(exts, key=len, reverse=True))
    pattern = re.compile(
        rf"https?://[^\s<>\"']+?\.({alt})(?:[?#][^\s<>\"'()]*?)?(?=[),.;!]*(?:[\s<>\"']|$))",
        re.IGNORECASE,
    )
    return [
        MediaLink(url=m.group(0), kind=exts[m.group(1).lower()]) for m in pattern.finditer(text)
    ]
