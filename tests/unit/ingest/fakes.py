from __future__ import annotations

from pathlib import Path

from neuroroute.core.context import Context
from neuroroute.pipeline.ingest.base import Transcript
from neuroroute.pipeline.ingest.errors import IngestError


class FakeSpeechRecognizer:
    """SpeechRecognizer returning a fixed transcript; records the files it was given."""

    def __init__(self, text: str = "hello there general kenobi", speech_s: float = 3.0) -> None:
        self.text = text
        self.speech_s = speech_s
        self.calls: list[Path] = []
        self.max_s: list[float | None] = []
        self.fail: IngestError | None = None

    async def transcribe(self, audio: Path, ctx: Context, max_s: float | None = None) -> Transcript:
        self.calls.append(audio)
        self.max_s.append(max_s)
        if self.fail is not None:
            raise self.fail
        words = len(self.text.split())
        return Transcript(
            text=self.text,
            language="en",
            language_prob=0.99,
            duration_s=self.speech_s,
            speech_s=self.speech_s if words else 0.0,
            word_count=words,
            mean_no_speech_prob=0.05 if words else 1.0,
            confidence=0.8 if words else 0.0,
            model_load_ms=0.0,
        )
