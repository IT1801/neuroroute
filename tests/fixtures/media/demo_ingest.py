"""Demo: run the real ingest stage on each media fixture and print what came out,
with per-step local CPU timings taken from the spans.

    PYTHONPATH=src:. python tests/fixtures/media/demo_ingest.py [--runs N]

Run 1 includes faster-whisper's model load (and, on a fresh machine, its one-time
download). Timings are local CPU measurements on this machine, not benchmark results.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import statistics
import time
from pathlib import Path

from tests.pipeline_fakes import ctx_for

from neuroroute.core.contracts.enums import Modality, Risk
from neuroroute.core.contracts.graded import Graded
from neuroroute.core.contracts.request import Attachment, Request
from neuroroute.pipeline.ingest.config import load_ingest_config
from neuroroute.pipeline.ingest.modality.audio import WhisperSpeechRecognizer
from neuroroute.pipeline.ingest.normalize import LocalIngestor
from neuroroute.pipeline.planner.vision import RuleVisionRouter, load_vision_router_config
from neuroroute.providers.fetch.base import load_media_fetch_config
from neuroroute.providers.fetch.http_media import HttpMediaFetcher

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
CONFIG = ROOT / "config" / "base" / "modality.yaml"
DEADLINE_S = 600.0  # demo only: generous so per-step config timeouts govern

CASES = [
    ("text-heavy image", "receipt.png", "image/png", Modality.IMAGE, "What was the total?"),
    ("photo", "photo.jpg", "image/jpeg", Modality.IMAGE, "Describe this picture."),
    ("photo + counting", "photo.jpg", "image/jpeg", Modality.IMAGE, "How many trees are there?"),
    ("video", "scenes_speech.mp4", "video/mp4", Modality.IMAGE, "What happens in this video?"),
    ("spoken audio", "speech.m4a", "audio/mp4", Modality.AUDIO, "Summarise this voice note."),
]


def _request(i: int, name: str, mime: str, modality: Modality, text: str) -> Request:
    data = base64.b64encode((HERE / name).read_bytes()).decode()
    return Request(
        id=f"r_demo_{i}",
        text=text,
        attachments=[Attachment(modality=modality, data_b64=data, mime=mime)],
        received_at=time.time(),
        token_count=len(text.split()),
    )


async def main(runs: int) -> None:
    cfg = load_ingest_config(CONFIG)
    # Demo makes no downloads: links/uris are not used by the cases below.
    fetcher = HttpMediaFetcher(load_media_fetch_config(CONFIG))
    ingestor = LocalIngestor(cfg, WhisperSpeechRecognizer(cfg.asr, cfg.binaries.ffmpeg), fetcher)
    router = RuleVisionRouter(load_vision_router_config(CONFIG))
    timings: dict[tuple[str, str], list[float]] = {}
    for run in range(runs):
        for i, (label, name, mime, modality, text) in enumerate(CASES):
            req = _request(i, name, mime, modality, text)
            ctx = ctx_for(req, deadline_ms=DEADLINE_S * 1e3)
            res = await ingestor.ingest(req, ctx)
            choice = None
            if res.route.value == "vision":
                choice = await router.choose(req, Graded(value=Risk.LOW, confidence=0.9), ctx)
            for span in ctx.spans:
                timings.setdefault((label, span.name), []).append(span.duration_ms)
            if run == 0:
                print(f"\n=== {label}: {name} | question: {text!r}")
                print(f"route={res.route.value} modality={sorted(m.value for m in res.modality)}")
                for o in res.ocr:
                    print(
                        f"ocr: words={o.word_count} confident={o.confident_word_count} "
                        f"mean_conf={o.mean_word_conf:.2f} coverage={o.text_coverage:.3f} "
                        f"mostly_text={o.mostly_text}"
                    )
                for k in res.keyframes:
                    print(f"keyframes: {k.selected}/{k.candidates} at {k.timestamps_s}")
                for a in res.asr:
                    print(
                        f"asr: lang={a.language} speech_s={a.speech_s:.1f} words={a.word_count} "
                        f"conf={a.confidence:.2f} no_speech={a.mean_no_speech_prob:.2f} "
                        f"has_speech={a.has_speech} model_load_ms={a.model_load_ms:.0f}"
                    )
                if res.extracted_text:
                    print("extracted_text:\n  " + res.extracted_text.replace("\n", "\n  "))
                if choice:
                    parts = res.image_parts(choice.detail)
                    print(f"vision: {choice.tier.name}/{choice.detail} ({choice.reason})")
                    print(
                        f"image_parts: {len(parts)} x "
                        f"{parts[0].model_dump()['image_url']['url'][:40]}... "
                        f"sizes={[(im.width, im.height, im.n_bytes) for im in res.images]}"
                    )
    print(f"\n=== local CPU timings (ms), {runs} run(s); run 1 includes whisper model load")
    print(f"{'case':<18} {'span':<12} {'first':>8} {'median(rest)':>13}")
    for (label, span_name), vals in timings.items():
        rest = statistics.median(vals[1:]) if len(vals) > 1 else float("nan")
        print(f"{label:<18} {span_name:<12} {vals[0]:>8.1f} {rest:>13.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    asyncio.run(main(ap.parse_args().runs))
