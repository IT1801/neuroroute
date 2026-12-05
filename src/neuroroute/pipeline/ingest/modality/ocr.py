"""Local OCR with the Tesseract CLI (TSV output) and the "mostly text" test.

One tesseract run gives both the text and the word boxes the test is computed from, so
a text-heavy image is never OCR'd twice.
"""

from __future__ import annotations

import asyncio
import csv
import io
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, ConfigDict

from neuroroute.core.context import Context
from neuroroute.pipeline.ingest._internal import run_subprocess
from neuroroute.pipeline.ingest.config import OcrConfig
from neuroroute.pipeline.ingest.errors import MediaProcessingError
from neuroroute.pipeline.ingest.modality.vision import downscale

_WORD_LEVEL = "5"  # tesseract TSV `level` for a word row
_CONF_SCALE = 100.0  # tesseract reports 0-100
_GREY = "L"


class OcrOutput(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    word_count: int
    confident_word_count: int
    mean_word_conf: float  # 0-1
    text_coverage: float
    mostly_text: bool


def _write_ocr_input(img: Image.Image, path: Path, max_side_px: int) -> tuple[int, int]:
    grey = downscale(img.convert(_GREY), max_side_px)
    grey.save(path, format="PNG")
    return grey.size


def parse_tsv(tsv: str, width: int, height: int, cfg: OcrConfig) -> OcrOutput:
    """Rebuild text line by line and compute the mostly-text statistics."""
    lines: dict[tuple[str, str, str], list[str]] = {}
    confs: list[float] = []
    confident = 0
    box_area = 0
    for row in csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row.get("level") != _WORD_LEVEL:
            continue
        word = (row.get("text") or "").strip()
        conf = float(row.get("conf") or -1)
        if not word or conf < 0:
            continue
        confs.append(conf)
        lines.setdefault((row["block_num"], row["par_num"], row["line_num"]), []).append(word)
        if conf >= cfg.min_word_conf:
            confident += 1
            box_area += int(row["width"]) * int(row["height"])
    text_lines: list[str] = []
    prev_block: str | None = None
    for (block, _par, _line), words in lines.items():
        if prev_block is not None and block != prev_block:
            text_lines.append("")
        text_lines.append(" ".join(words))
        prev_block = block
    area = max(width * height, 1)
    coverage = box_area / area
    return OcrOutput(
        text="\n".join(text_lines).strip(),
        word_count=len(confs),
        confident_word_count=confident,
        mean_word_conf=(sum(confs) / len(confs) / _CONF_SCALE) if confs else 0.0,
        text_coverage=coverage,
        mostly_text=(
            confident >= cfg.mostly_text_min_words and coverage >= cfg.mostly_text_min_coverage
        ),
    )


async def run_ocr(
    img: Image.Image, workdir: Path, name: str, binary: str, cfg: OcrConfig, ctx: Context
) -> OcrOutput:
    """OCR one image. Raises MediaProcessingError / IngestTimeoutError."""
    path = workdir / f"{name}.png"
    width, height = await asyncio.to_thread(_write_ocr_input, img, path, cfg.max_side_px)
    out, _ = await run_subprocess(
        [binary, str(path), "stdout", "-l", cfg.lang, "--psm", str(cfg.psm), "tsv"],
        cfg.timeout_ms,
        ctx,
        "tesseract",
    )
    try:
        return parse_tsv(out.decode("utf-8", "replace"), width, height, cfg)
    except (KeyError, ValueError) as exc:
        raise MediaProcessingError(f"tesseract: unreadable TSV: {exc}") from exc
