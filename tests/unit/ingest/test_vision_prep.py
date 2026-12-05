from __future__ import annotations

import base64
import io

import pytest
from PIL import Image

from neuroroute.pipeline.ingest.errors import MediaTooLargeError, UnsupportedMediaError
from neuroroute.pipeline.ingest.modality.vision import open_image, prepare_image

MAX_SIDE = 256
QUALITY = 80


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_prepare_downscales_flattens_and_encodes_jpeg() -> None:
    src = Image.new("RGBA", (1024, 512), (255, 0, 0, 0))  # fully transparent
    img = open_image(_png(src), max_pixels=10**7)
    p = prepare_image(
        img, max_side_px=MAX_SIDE, jpeg_quality=QUALITY, source="attachment", attachment_index=2
    )
    assert (p.width, p.height) == (256, 128)
    assert p.data_url.startswith("data:image/jpeg;base64,")
    decoded = Image.open(io.BytesIO(base64.b64decode(p.data_url.split(",", 1)[1])))
    assert decoded.format == "JPEG"
    assert decoded.getpixel((10, 10)) == pytest.approx((255, 255, 255), abs=3)  # alpha -> white
    assert p.attachment_index == 2


def test_prepare_never_upscales() -> None:
    img = Image.new("RGB", (100, 50), "blue")
    p = prepare_image(
        img, max_side_px=MAX_SIDE, jpeg_quality=QUALITY, source="keyframe", attachment_index=0
    )
    assert (p.width, p.height) == (100, 50)


def test_part_is_openai_wire_format() -> None:
    img = Image.new("RGB", (8, 8), "blue")
    p = prepare_image(
        img, max_side_px=8, jpeg_quality=QUALITY, source="attachment", attachment_index=0
    )
    assert p.to_part("high").model_dump() == {
        "type": "image_url",
        "image_url": {"url": p.data_url, "detail": "high"},
    }


def test_pixel_limit() -> None:
    with pytest.raises(MediaTooLargeError):
        open_image(_png(Image.new("RGB", (200, 200))), max_pixels=100)


def test_corrupt_image() -> None:
    with pytest.raises(UnsupportedMediaError):
        open_image(b"\x89PNG\r\n\x1a\n" + b"garbage" * 10, max_pixels=10**7)
