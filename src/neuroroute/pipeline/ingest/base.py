"""Ingest stage protocol and its typed output.

`IngestResult` is what the orchestrator consumes: which route the request takes
(TEXT or VISION), any text extracted from media (OCR / transcripts), the prepared images
for the vision path, and per-step signals for the trace and the confidence check.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict

from neuroroute.core.context import Context
from neuroroute.core.contracts.enums import Modality
from neuroroute.core.contracts.request import Request

Detail = Literal["low", "high"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class MediaKind(StrEnum):
    """What one attachment was detected as, by byte sniffing (+ ffprobe for containers)."""

    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"


class Route(StrEnum):
    """TEXT: no images reach a model, extracted text joins the normal text route
    (can go to T1). VISION: at least one image goes to a vision model (T2/T3 only)."""

    TEXT = "text"
    VISION = "vision"


class ImageUrl(_Frozen):
    url: str  # data URL: "data:image/jpeg;base64,..."
    detail: Detail


class ImagePart(_Frozen):
    """One OpenAI-style content part. `model_dump()` is the wire dict."""

    type: Literal["image_url"] = "image_url"
    image_url: ImageUrl


class PreparedImage(_Frozen):
    """An image re-encoded for the vision path. Detail is chosen later by the
    VisionRouter, so parts are built on demand and reusable by the verifier."""

    data_url: str
    mime: str
    width: int
    height: int
    n_bytes: int
    source: Literal["attachment", "keyframe"]
    attachment_index: int
    timestamp_s: float | None = None  # keyframes only

    def to_part(self, detail: Detail) -> ImagePart:
        return ImagePart(image_url=ImageUrl(url=self.data_url, detail=detail))


MediaSource = Literal["attachment", "link"]


class DetectedMedia(_Frozen):
    # Media are numbered attachments first, then links in order of appearance in the text.
    attachment_index: int
    source: MediaSource
    url: str | None  # uri attachments and links
    kind: MediaKind
    sniffed_mime: str
    declared_mime: str | None  # caller's mime, or the HTTP Content-Type for downloads
    declared_modality: Modality | None  # None for links
    declared_mismatch: bool  # declared mime/modality disagree with the sniffed type
    n_bytes: int
    duration_s: float | None = None  # audio / video, full length
    has_audio_stream: bool | None = None  # video
    # Q-A3-8: longer than the configured max -> only the first `processed_s` seconds used.
    truncated: bool = False
    processed_s: float | None = None


class MediaLink(_Frozen):
    """An image / video URL found in the request text. Fetched and ingested like an
    attachment; its index in `media` / `failures` is len(attachments) + position."""

    url: str
    kind: MediaKind


class OcrSignal(_Frozen):
    attachment_index: int
    word_count: int  # words tesseract recognised (conf >= 0)
    confident_word_count: int  # words with conf >= ocr.min_word_conf
    mean_word_conf: float  # 0-1, over recognised words; 0.0 when none
    text_coverage: float  # confident word-box area / image area
    mostly_text: bool
    # False when mostly_text but mean_word_conf < ocr.min_mean_conf_for_text: the image
    # then goes to the VISION route instead of using the OCR text.
    used_as_text: bool
    ms: float


class KeyframeSignal(_Frozen):
    attachment_index: int
    duration_s: float
    candidates: int  # scene-change frames extracted (first frame always included)
    selected: int
    timestamps_s: list[float]
    ms: float


class AsrSignal(_Frozen):
    attachment_index: int
    source: Literal["audio", "video"]
    language: str
    language_prob: float
    duration_s: float
    speech_s: float  # audio left after VAD
    word_count: int
    mean_no_speech_prob: float
    confidence: float  # duration-weighted mean of exp(avg_logprob) over segments
    has_speech: bool
    model_load_ms: float  # 0 when the model was already loaded
    ms: float


class MediaFailure(_Frozen):
    """An attachment or link that was dropped. Also noted in `extracted_text`."""

    attachment_index: int
    source: MediaSource
    url: str | None
    reason_key: str  # e.g. unsupported, too_large, fetch, rejected, timeout, processing
    error: str  # exception type and message, for the trace (not shown to the model)


class MediaWarning(_Frozen):
    """An item that was used, but only partly. Also noted in `extracted_text`."""

    attachment_index: int
    kind: Literal["truncated", "asr_failed"]
    detail: str  # for the trace (not shown to the model)


class ExtractedText(_Frozen):
    attachment_index: int
    source: Literal["ocr", "audio", "video"]
    text: str


class IngestResult(_Frozen):
    route: Route
    modality: frozenset[Modality]  # docs/09 Modality: TEXT plus IMAGE / AUDIO as ingested
    media: list[DetectedMedia] = []
    linked_media: list[MediaLink] = []
    extracted: list[ExtractedText] = []
    failures: list[MediaFailure] = []
    warnings: list[MediaWarning] = []
    # Text to add to the prompt: labelled `extracted` blocks, then one note per failure,
    # then one note per warning. None when there is none of these.
    extracted_text: str | None = None
    images: list[PreparedImage] = []
    ocr: list[OcrSignal] = []
    keyframes: list[KeyframeSignal] = []
    asr: list[AsrSignal] = []
    ms: float

    def transcript_text(self) -> str | None:
        """ASR transcripts only (no OCR text); for the vision router's keyword scan."""
        parts = [e.text for e in self.extracted if e.source in ("audio", "video") and e.text]
        return "\n".join(parts) if parts else None

    def image_parts(self, detail: Detail) -> list[ImagePart]:
        """Image content parts for a vision model call (generator or verifier)."""
        return [img.to_part(detail) for img in self.images]


class Transcript(_Frozen):
    """Raw speech-to-text output; whether it counts as speech is decided by the caller."""

    text: str
    language: str
    language_prob: float
    duration_s: float
    speech_s: float
    word_count: int
    mean_no_speech_prob: float
    confidence: float  # duration-weighted mean of exp(avg_logprob); 0.0 if no segments
    model_load_ms: float


class SpeechRecognizer(Protocol):
    async def transcribe(self, audio: Path, ctx: Context, max_s: float | None = None) -> Transcript:
        """Transcribe a local audio/video file, only its first `max_s` seconds if given.
        Raises IngestError subclasses only."""
        ...


class Ingestor(Protocol):
    async def ingest(self, request: Request, ctx: Context) -> IngestResult:
        """Run the INGEST stage. Failed media are dropped and reported in the result;
        raises NoUsableInputError only when nothing usable is left."""
        ...
