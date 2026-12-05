from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from neuroroute.pipeline.ingest.base import Transcript
from neuroroute.pipeline.ingest.config import IngestConfig
from neuroroute.pipeline.ingest.modality.audio import has_speech, summarise
from neuroroute.pipeline.ingest.modality.video import evenly_spaced


def _transcript(speech_s: float, words: int, no_speech: float) -> Transcript:
    return Transcript(
        text=" ".join(["w"] * words),
        language="en",
        language_prob=0.9,
        duration_s=10.0,
        speech_s=speech_s,
        word_count=words,
        mean_no_speech_prob=no_speech,
        confidence=0.8,
        model_load_ms=0.0,
    )


def test_has_speech_requires_all_three(cfg: IngestConfig) -> None:
    a = cfg.asr
    ok = _transcript(a.speech_min_seconds, a.speech_min_words, a.speech_max_no_speech_prob)
    assert has_speech(ok, a)
    short = _transcript(a.speech_min_seconds / 2, a.speech_min_words, 0.0)
    few = _transcript(a.speech_min_seconds, a.speech_min_words - 1, 0.0)
    noisy = _transcript(a.speech_min_seconds, a.speech_min_words, 0.99)
    assert not any(has_speech(t, a) for t in (short, few, noisy))


def test_summarise_weights_by_duration() -> None:
    segs = [
        SimpleNamespace(start=0.0, end=1.0, text=" hello ", avg_logprob=-0.1, no_speech_prob=0.1),
        SimpleNamespace(start=1.0, end=4.0, text="world", avg_logprob=-0.5, no_speech_prob=0.3),
    ]
    info = SimpleNamespace(
        language="en", language_probability=0.97, duration=5.0, duration_after_vad=4.0
    )
    t = summarise(segs, info, model_load_ms=12.0)
    assert t.text == "hello world"
    assert t.word_count == 2
    assert t.confidence == pytest.approx((math.exp(-0.1) * 1 + math.exp(-0.5) * 3) / 4)
    assert t.mean_no_speech_prob == pytest.approx((0.1 + 0.9) / 4)
    assert (t.speech_s, t.model_load_ms) == (4.0, 12.0)


def test_summarise_no_segments_is_no_speech() -> None:
    info = SimpleNamespace(
        language="en", language_probability=0.5, duration=3.0, duration_after_vad=0.0
    )
    t = summarise([], info, model_load_ms=0.0)
    assert (t.text, t.confidence, t.mean_no_speech_prob, t.speech_s) == ("", 0.0, 1.0, 0.0)


@pytest.mark.parametrize(
    ("n", "k", "expected"),
    [
        (0, 6, []),
        (3, 6, [0, 1, 2]),
        (10, 1, [0]),
        (10, 4, [0, 3, 6, 9]),
        (60, 6, [0, 12, 24, 35, 47, 59]),
    ],
)
def test_evenly_spaced(n: int, k: int, expected: list[int]) -> None:
    assert evenly_spaced(n, k) == expected
