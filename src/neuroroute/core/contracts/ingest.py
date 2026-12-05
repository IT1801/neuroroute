"""Ingest output: what Agent 3's ingest stage hands the rest of the pipeline.

Addition beyond docs/09 (the shape is an open question for Agent 3, Q-A1 in the report):
attachments become either extracted text (OCR / speech-to-text), which is appended to the
prompt, or image parts (data URLs), which make the request a vision request.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ExtractedText(BaseModel):
    model_config = ConfigDict(frozen=True)

    source: Literal["ocr", "asr", "other"]
    label: str  # e.g. the file name, shown to the model as a heading
    text: str


class IngestedImage(BaseModel):
    model_config = ConfigDict(frozen=True)

    source: Literal["image", "keyframe"]
    data_url: str  # data:image/...;base64,...
    label: str = ""


class IngestResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    texts: list[ExtractedText] = Field(default_factory=list)
    images: list[IngestedImage] = Field(default_factory=list)
    last_node: str = "ingest"  # docs/14 node the signals span hangs off (modality/ocr/asr/...)

    @property
    def is_vision(self) -> bool:
        return bool(self.images)
