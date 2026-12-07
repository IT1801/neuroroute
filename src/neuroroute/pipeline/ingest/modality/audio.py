"""Speech-to-text with faster-whisper (local CPU), and the "has speech" rule.

`WhisperSpeechRecognizer` is constructed once at wiring time and injected; it holds the
loaded model on the instance (no module globals). The model loads on first use; on a
fresh machine that first use downloads it (~150 MB for `base`). Calls are serialised
with a lock: one model, CPU-bound, so concurrency would only add contention. Audio is
decoded first with the ffmpeg CLI (outside the lock).
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Any

import numpy as np

from neuroroute.core.clock import Clock, SystemClock
from neuroroute.core.context import Context
from neuroroute.pipeline.ingest._internal import run_subprocess, with_timeout
from neuroroute.pipeline.ingest.base import Transcript
from neuroroute.pipeline.ingest.config import AsrConfig
from neuroroute.pipeline.ingest.errors import MediaProcessingError

WHISPER_SAMPLE_RATE = 16000  # fixed by the Whisper model family, not a tuning knob


def has_speech(t: Transcript, cfg: AsrConfig) -> bool:
    """All three conditions of the configured speech rule must hold."""
    return (
        t.speech_s >= cfg.speech_min_seconds
        and t.word_count >= cfg.speech_min_words
        and t.mean_no_speech_prob <= cfg.speech_max_no_speech_prob
    )


def summarise(segments: list[Any], info: Any, model_load_ms: float) -> Transcript:
    """Fold faster-whisper segments into a Transcript."""
    text = " ".join(s.text.strip() for s in segments).strip()
    durations = [max(s.end - s.start, 0.0) for s in segments]
    total = sum(durations)
    if segments and total > 0:
        conf = sum(math.exp(s.avg_logprob) * d for s, d in zip(segments, durations, strict=True))
        confidence = conf / total
        no_speech = sum(s.no_speech_prob * d for s, d in zip(segments, durations, strict=True))
        mean_no_speech = no_speech / total
    else:
        confidence, mean_no_speech = 0.0, 1.0
    speech_s = info.duration_after_vad if info.duration_after_vad is not None else total
    return Transcript(
        text=text,
        language=info.language,
        language_prob=float(info.language_probability),
        duration_s=float(info.duration),
        speech_s=float(speech_s),
        word_count=len(text.split()),
        mean_no_speech_prob=mean_no_speech,
        confidence=confidence,
        model_load_ms=model_load_ms,
    )


async def decode_pcm(
    path: Path, ffmpeg: str, timeout_ms: float, ctx: Context, max_s: float | None = None
) -> np.ndarray:
    """Decode any audio/video file to mono float32 PCM at Whisper's sample rate.

    Uses the ffmpeg CLI rather than faster-whisper's PyAV decoder: the CLI is killable on
    timeout, and faster-whisper 1.2.1's decoder is incompatible with PyAV >= 15.
    """
    out, _ = await run_subprocess(
        [
            ffmpeg,
            "-nostdin",
            "-loglevel",
            "error",
            *(["-t", f"{max_s:.3f}"] if max_s is not None else []),
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(WHISPER_SAMPLE_RATE),
            "-f",
            "f32le",
            "-",
        ],
        timeout_ms,
        ctx,
        "ffmpeg audio decode",
    )
    return np.frombuffer(out, dtype=np.float32)


class WhisperSpeechRecognizer:
    def __init__(self, cfg: AsrConfig, ffmpeg: str, clock: Clock | None = None) -> None:
        self._cfg = cfg
        self._ffmpeg = ffmpeg
        self._clock = clock or SystemClock()
        self._model: Any = None
        self._lock = asyncio.Lock()

    def _load(self) -> float:
        if self._model is not None:
            return 0.0
        from faster_whisper import WhisperModel  # heavy; lazy

        t0 = self._clock.monotonic_ms()
        self._model = WhisperModel(
            self._cfg.model_size,
            device=self._cfg.device,
            compute_type=self._cfg.compute_type,
            cpu_threads=self._cfg.cpu_threads,
        )
        return self._clock.monotonic_ms() - t0

    def _run(self, pcm: np.ndarray) -> Transcript:
        load_ms = self._load()
        segments, info = self._model.transcribe(
            pcm, beam_size=self._cfg.beam_size, vad_filter=self._cfg.vad_filter
        )
        return summarise(list(segments), info, load_ms)

    async def transcribe(self, audio: Path, ctx: Context, max_s: float | None = None) -> Transcript:
        pcm = await decode_pcm(audio, self._ffmpeg, self._cfg.decode_timeout_ms, ctx, max_s)
        async with self._lock:
            try:
                return await with_timeout(
                    asyncio.to_thread(self._run, pcm), self._cfg.timeout_ms, ctx, "whisper asr"
                )
            except (RuntimeError, ValueError, OSError) as exc:
                # ctranslate2 inference and model load/download failures surface as these.
                raise MediaProcessingError(f"whisper asr: {exc}") from exc
