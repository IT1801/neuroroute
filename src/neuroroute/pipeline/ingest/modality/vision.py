"""Image decoding and re-encoding for the vision path. Pure CPU; callers run it in a
thread (docs/06 rule 6)."""

from __future__ import annotations

import base64
import io
from typing import Literal

from PIL import Image, ImageOps, UnidentifiedImageError

from neuroroute.pipeline.ingest.base import PreparedImage
from neuroroute.pipeline.ingest.errors import MediaTooLargeError, UnsupportedMediaError

_JPEG_MIME = "image/jpeg"
_RGB = "RGB"
_WHITE = (255, 255, 255)


def open_image(data: bytes, max_pixels: int) -> Image.Image:
    """Decode, apply EXIF orientation, and check the pixel limit before full decode.

    Animated formats yield their first frame.
    """
    try:
        img = Image.open(io.BytesIO(data))
        if img.width * img.height > max_pixels:
            raise MediaTooLargeError(f"image {img.width}x{img.height} exceeds {max_pixels} pixels")
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise UnsupportedMediaError(f"cannot decode image: {exc}") from exc
    return ImageOps.exif_transpose(img)


def to_rgb(img: Image.Image) -> Image.Image:
    """Flatten alpha onto white; convert palette/greyscale/CMYK to RGB."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new(_RGB, rgba.size, _WHITE)
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    return img.convert(_RGB) if img.mode != _RGB else img


def downscale(img: Image.Image, max_side_px: int) -> Image.Image:
    """Shrink so the long side is at most max_side_px. Never upscales."""
    if max(img.size) <= max_side_px:
        return img
    out = img.copy()
    out.thumbnail((max_side_px, max_side_px), Image.Resampling.LANCZOS)
    return out


def prepare_image(
    img: Image.Image,
    *,
    max_side_px: int,
    jpeg_quality: int,
    source: Literal["attachment", "keyframe"],
    attachment_index: int,
    timestamp_s: float | None = None,
) -> PreparedImage:
    """Re-encode as a JPEG data URL. Re-encoding also strips EXIF metadata."""
    rgb = downscale(to_rgb(img), max_side_px)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=jpeg_quality)
    raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode("ascii")
    return PreparedImage(
        data_url=f"data:{_JPEG_MIME};base64,{b64}",
        mime=_JPEG_MIME,
        width=rgb.width,
        height=rgb.height,
        n_bytes=len(raw),
        source=source,
        attachment_index=attachment_index,
        timestamp_s=timestamp_s,
    )
