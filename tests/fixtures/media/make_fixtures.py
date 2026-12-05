"""Regenerate the media fixtures in this directory (macOS: needs `say` and ffmpeg).

    PYTHONPATH=src:. python tests/fixtures/media/make_fixtures.py

All content is synthetic: rendered text, a procedurally drawn "photo", tones and
macOS text-to-speech. Nothing here is real user data.
"""

from __future__ import annotations

import random
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
SEED = 7

RECEIPT_LINES = [
    "CORNER GROCERY STORE",
    "123 Market Street, Springfield",
    "Date: 2026-11-30   Time: 14:32",
    "",
    "Whole milk 1L              2.49",
    "Brown bread loaf           3.10",
    "Free range eggs x12        4.75",
    "Bananas 1.2kg              1.68",
    "Cheddar cheese 200g        3.95",
    "",
    "SUBTOTAL                  15.97",
    "TAX 5%                     0.80",
    "TOTAL                     16.77",
    "",
    "Paid by card ending 4421",
    "Thank you for shopping with us",
]

SPEECH = "The quarterly review meeting has moved to Thursday at three in the afternoon."
VIDEO_SPEECH = "This video shows a red screen, then a yellow screen, then a blue screen."


def make_receipt(path: Path) -> None:
    font = ImageFont.load_default(size=30)
    img = Image.new("RGB", (760, 40 + 44 * len(RECEIPT_LINES)), "white")
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(RECEIPT_LINES):
        draw.text((30, 20 + 44 * i), line, fill="black", font=font)
    img.save(path)


def make_photo(path: Path) -> None:
    rng = random.Random(SEED)
    w, h = 800, 600
    img = Image.new("RGB", (w, h))
    px = img.load()
    assert px is not None
    for y in range(h):  # sky-to-grass gradient
        for x in range(w):
            if y < h * 0.6:
                px[x, y] = (90 + y // 6, 150 + y // 8, 235)
            else:
                px[x, y] = (40 + x // 20, 120 + (y - 360) // 4, 40)
    draw = ImageDraw.Draw(img)
    draw.ellipse((600, 60, 700, 160), fill=(255, 220, 80))  # sun
    for _ in range(3):  # three trees, for counting questions
        x = rng.randint(80, 520)
        draw.rectangle((x, 300, x + 20, 380), fill=(90, 60, 30))
        draw.ellipse((x - 40, 220, x + 60, 320), fill=(30, 110, 40))
    img = img.filter(ImageFilter.GaussianBlur(1.2))
    img.save(path, quality=88)


def _run(args: list[str]) -> None:
    subprocess.run(args, check=True, capture_output=True)  # noqa: S603 - fixed local tools


def make_speech(path: Path, text: str, tmp: Path) -> None:
    aiff = tmp / "speech.aiff"
    _run(["say", "-v", "Samantha", "-o", str(aiff), text])
    _run(["ffmpeg", "-y", "-i", str(aiff), "-ac", "1", "-ar", "16000", "-b:a", "48k", str(path)])


def make_video(path: Path, tmp: Path, with_speech: bool) -> None:
    """Three 2-second scenes (red / yellow / blue) at 320x240, optional narration."""
    scenes = []
    for i, colour in enumerate(
        ["red", "yellow", "blue"]
    ):  # distinct luma: scene score is luma-based
        seg = tmp / f"scene_{i}.mp4"
        _run(
            [
                "ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c={colour}:s=320x240:d=2:r=10",
                "-pix_fmt", "yuv420p", str(seg),
            ]
        )  # fmt: skip
        scenes.append(seg)
    listing = tmp / "scenes.txt"
    listing.write_text("".join(f"file '{s}'\n" for s in scenes))
    silent = tmp / "silent.mp4"
    _run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy",
          str(silent)])  # fmt: skip
    if not with_speech:
        _run(["ffmpeg", "-y", "-i", str(silent), "-c", "copy", str(path)])
        return
    narration = tmp / "narration.aiff"
    _run(["say", "-v", "Samantha", "-o", str(narration), VIDEO_SPEECH])
    _run(
        [
            "ffmpeg", "-y", "-i", str(silent), "-i", str(narration), "-c:v", "copy",
            "-c:a", "aac", "-b:a", "48k", "-ac", "1", str(path),
        ]
    )  # fmt: skip


def main() -> None:
    make_receipt(HERE / "receipt.png")
    make_photo(HERE / "photo.jpg")
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        make_speech(HERE / "speech.m4a", SPEECH, tmp)
        make_video(HERE / "scenes_speech.mp4", tmp, with_speech=True)
        make_video(HERE / "scenes_silent.mp4", tmp, with_speech=False)
    for p in sorted(HERE.iterdir()):
        if p.suffix != ".py":
            print(f"{p.name}: {p.stat().st_size} bytes")


if __name__ == "__main__":
    main()
