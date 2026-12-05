"""Validated config for the ingest stage (`ingest:` in config/base/modality.yaml).

Loaded once at startup and injected into `LocalIngestor`; a malformed file raises
`ConfigError` at boot (docs/06 rule 3).
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from neuroroute.core.errors import ConfigError
from neuroroute.pipeline.ingest import errors as _errors

_SECTION = "ingest"


def _reason_keys() -> frozenset[str]:
    out, todo = set(), [_errors.IngestError]
    while todo:
        cls = todo.pop()
        out.add(cls.reason_key)
        todo.extend(cls.__subclasses__())
    return frozenset(out)


_REASON_KEYS = _reason_keys()


class _Cfg(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class LimitsConfig(_Cfg):
    max_attachments: int = Field(gt=0)
    max_attachment_bytes: int = Field(gt=0)
    max_image_pixels: int = Field(gt=0)


class DetectionConfig(_Cfg):
    sniff_bytes: int = Field(gt=0)
    link_image_extensions: list[str]
    link_video_extensions: list[str]


class BinariesConfig(_Cfg):
    ffmpeg: str
    ffprobe: str
    tesseract: str


class ImageConfig(_Cfg):
    max_side_px: int = Field(gt=0)
    jpeg_quality: int = Field(ge=1, le=100)


class OcrConfig(_Cfg):
    lang: str
    psm: int = Field(ge=0, le=13)
    max_side_px: int = Field(gt=0)
    timeout_ms: int = Field(gt=0)
    min_word_conf: float = Field(ge=0, le=100)
    mostly_text_min_words: int = Field(ge=0)
    mostly_text_min_coverage: float = Field(ge=0.0, le=1.0)
    min_mean_conf_for_text: float = Field(ge=0.0, le=1.0)


class VideoConfig(_Cfg):
    max_duration_s: float = Field(gt=0)
    scene_threshold: float = Field(ge=0.0, le=1.0)
    max_candidates: int = Field(gt=0)
    max_keyframes: int = Field(gt=0)
    keyframe_max_side_px: int = Field(gt=0)
    ffprobe_timeout_ms: int = Field(gt=0)
    ffmpeg_timeout_ms: int = Field(gt=0)


class AsrConfig(_Cfg):
    model_size: str
    device: str
    compute_type: str
    cpu_threads: int = Field(gt=0)
    beam_size: int = Field(gt=0)
    vad_filter: bool
    max_audio_duration_s: float = Field(gt=0)
    timeout_ms: int = Field(gt=0)
    decode_timeout_ms: int = Field(gt=0)
    speech_min_seconds: float = Field(ge=0.0)
    speech_min_words: int = Field(ge=0)
    speech_max_no_speech_prob: float = Field(ge=0.0, le=1.0)


class TextLabelsConfig(_Cfg):
    ocr: str
    audio: str
    video: str
    failed: str
    failure_reasons: dict[str, str]
    truncated: str
    asr_failed: str
    separator: str

    @field_validator("failure_reasons")
    @classmethod
    def _all_reasons(cls, v: dict[str, str]) -> dict[str, str]:
        missing = _REASON_KEYS - v.keys()
        if missing:
            raise ValueError(f"failure_reasons missing {sorted(missing)}")
        return v


class IngestConfig(_Cfg):
    limits: LimitsConfig
    detection: DetectionConfig
    binaries: BinariesConfig
    image: ImageConfig
    ocr: OcrConfig
    video: VideoConfig
    asr: AsrConfig
    text_labels: TextLabelsConfig


def load_ingest_config(path: Path) -> IngestConfig:
    """Read the `ingest:` section of a modality YAML. Raises ConfigError if invalid."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return IngestConfig.model_validate(raw[_SECTION])
    except (OSError, KeyError, TypeError, yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(f"invalid ingest config in {path}: {exc}") from exc
