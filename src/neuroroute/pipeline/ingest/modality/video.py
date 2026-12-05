"""Scene-change keyframe sampling with ffmpeg.

The first frame is always a candidate, so a static video still yields one frame. When
there are more candidates than `max_keyframes`, an evenly spaced subset is kept, so the
whole video is covered rather than its first scenes.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, ConfigDict

from neuroroute.core.context import Context
from neuroroute.pipeline.ingest._internal import run_subprocess
from neuroroute.pipeline.ingest.base import PreparedImage
from neuroroute.pipeline.ingest.config import ImageConfig, VideoConfig
from neuroroute.pipeline.ingest.modality.vision import prepare_image

_PTS_TIME = re.compile(r"pts_time:\s*([0-9.]+)")
_FRAME_GLOB = "kf_*.png"


class Keyframes(BaseModel):
    model_config = ConfigDict(frozen=True)

    candidates: int
    images: list[PreparedImage]
    timestamps_s: list[float]


def evenly_spaced(n: int, k: int) -> list[int]:
    """k indices spread over range(n), first and last included when k > 1."""
    if n <= k:
        return list(range(n))
    if k == 1:
        return [0]
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


def _load_frames(
    paths: list[Path],
    stamps: list[float],
    attachment_index: int,
    image_cfg: ImageConfig,
    max_side_px: int,
) -> list[PreparedImage]:
    out: list[PreparedImage] = []
    for path, ts in zip(paths, stamps, strict=True):
        with Image.open(path) as img:
            img.load()
            out.append(
                prepare_image(
                    img,
                    max_side_px=max_side_px,
                    jpeg_quality=image_cfg.jpeg_quality,
                    source="keyframe",
                    attachment_index=attachment_index,
                    timestamp_s=ts,
                )
            )
    return out


async def extract_keyframes(
    video: Path,
    workdir: Path,
    attachment_index: int,
    binary: str,
    cfg: VideoConfig,
    image_cfg: ImageConfig,
    ctx: Context,
    max_s: float | None = None,
) -> Keyframes:
    """Sample keyframes from the first `max_s` seconds (all if None).
    Raises MediaProcessingError / IngestTimeoutError."""
    outdir = workdir / f"frames_{attachment_index}"
    await asyncio.to_thread(outdir.mkdir)
    select = f"select=eq(n\\,0)+gt(scene\\,{cfg.scene_threshold}),showinfo"
    limit = ["-t", f"{max_s:.3f}"] if max_s is not None else []
    _, stderr = await run_subprocess(
        [
            binary,
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "info",
            *limit,
            "-i",
            str(video),
            "-an",
            "-vf",
            select,
            "-fps_mode",
            "vfr",
            "-frames:v",
            str(cfg.max_candidates),
            str(outdir / "kf_%04d.png"),
        ],
        cfg.ffmpeg_timeout_ms,
        ctx,
        "ffmpeg keyframes",
    )
    stamps = [float(m) for m in _PTS_TIME.findall(stderr.decode("utf-8", "replace"))]
    paths = sorted(await asyncio.to_thread(lambda: list(outdir.glob(_FRAME_GLOB))))
    n = min(len(paths), len(stamps))
    keep = evenly_spaced(n, cfg.max_keyframes)
    images = await asyncio.to_thread(
        _load_frames,
        [paths[i] for i in keep],
        [stamps[i] for i in keep],
        attachment_index,
        image_cfg,
        cfg.keyframe_max_side_px,
    )
    return Keyframes(candidates=n, images=images, timestamps_s=[stamps[i] for i in keep])
