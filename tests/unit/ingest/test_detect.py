from __future__ import annotations

import pytest

from neuroroute.pipeline.ingest.base import MediaKind
from neuroroute.pipeline.ingest.config import IngestConfig
from neuroroute.pipeline.ingest.errors import UnsupportedMediaError
from neuroroute.pipeline.ingest.modality.detect import (
    Probe,
    Sniffed,
    classify_container,
    find_media_links,
    sniff,
)


@pytest.mark.parametrize(
    ("head", "mime", "kind"),
    [
        (b"\x89PNG\r\n\x1a\n" + b"\0" * 8, "image/png", MediaKind.IMAGE),
        (b"\xff\xd8\xff\xe0" + b"\0" * 8, "image/jpeg", MediaKind.IMAGE),
        (b"GIF89a" + b"\0" * 8, "image/gif", MediaKind.IMAGE),
        (b"RIFF\0\0\0\0WEBPVP8 ", "image/webp", MediaKind.IMAGE),
        (b"RIFF\0\0\0\0WAVEfmt ", "audio/wav", MediaKind.AUDIO),
        (b"ID3\x04" + b"\0" * 8, "audio/mpeg", MediaKind.AUDIO),
        (b"fLaC" + b"\0" * 8, "audio/flac", MediaKind.AUDIO),
        (b"\0\0\0\x20ftypM4A \0\0\0\0", "audio/mp4", MediaKind.AUDIO),
        (b"\0\0\0\x20ftypisom\0\0\0\0", "video/mp4", None),
        (b"\0\0\0\x14ftypqt  \0\0\0\0", "video/quicktime", None),
        (b"\x1a\x45\xdf\xa3" + b"\0" * 8, "video/webm", None),
        (b"OggS" + b"\0" * 8, "application/ogg", None),
    ],
)
def test_sniff_known_formats(
    cfg: IngestConfig, head: bytes, mime: str, kind: MediaKind | None
) -> None:
    s = sniff(head, cfg.detection)
    assert (s.mime, s.kind) == (mime, kind)


def test_sniff_ignores_declared_type(cfg: IngestConfig) -> None:
    # Detection is by bytes only; a PNG is a PNG whatever the caller claims.
    assert sniff(b"\x89PNG\r\n\x1a\n" + b"\0" * 8, cfg.detection).kind is MediaKind.IMAGE


@pytest.mark.parametrize(
    "head", [b"hello world, plain text", b"%PDF-1.7\n", b"\0\0\0\x20ftypheic\0\0\0\0"]
)
def test_sniff_rejects_unsupported(cfg: IngestConfig, head: bytes) -> None:
    with pytest.raises(UnsupportedMediaError):
        sniff(head, cfg.detection)


def test_container_with_video_stream_is_video() -> None:
    s = Sniffed(mime="video/mp4", kind=None)
    assert (
        classify_container(s, Probe(duration_s=3, has_video=True, has_audio=True))
        is MediaKind.VIDEO
    )


def test_container_with_only_audio_is_audio() -> None:
    s = Sniffed(mime="video/mp4", kind=None)
    assert (
        classify_container(s, Probe(duration_s=3, has_video=False, has_audio=True))
        is MediaKind.AUDIO
    )


def test_container_with_no_streams_is_unsupported() -> None:
    s = Sniffed(mime="video/webm", kind=None)
    with pytest.raises(UnsupportedMediaError):
        classify_container(s, Probe(duration_s=0, has_video=False, has_audio=False))


def test_audio_file_stays_audio_even_with_cover_art_probe() -> None:
    s = Sniffed(mime="audio/mpeg", kind=MediaKind.AUDIO)
    assert (
        classify_container(s, Probe(duration_s=3, has_video=True, has_audio=True))
        is MediaKind.AUDIO
    )


def test_find_media_links(cfg: IngestConfig) -> None:
    text = (
        "see https://x.org/a/cat.JPG and (https://cdn.io/v/clip.mp4?t=3), "
        "but not https://x.org/page.html or https://x.org/png"
    )
    links = find_media_links(text, cfg.detection)
    assert [(lk.url, lk.kind) for lk in links] == [
        ("https://x.org/a/cat.JPG", MediaKind.IMAGE),
        ("https://cdn.io/v/clip.mp4?t=3", MediaKind.VIDEO),
    ]


def test_no_links_in_plain_text(cfg: IngestConfig) -> None:
    assert find_media_links("what is 2+2? see image.png", cfg.detection) == []
