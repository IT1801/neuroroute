"""Adapter: Agent 3's rich ingest result -> the orchestrator's `core.contracts.ingest` contract.

User decision Q-A1-6: Agent 3's `pipeline.ingest.base.IngestResult` stays the ingest
stage's internal type (media, failures, warnings, OCR/keyframe/ASR signals for the trace);
the rest of the pipeline sees only `core.contracts.ingest.IngestResult` (texts, images,
last_node). `to_core_result` is the ONE mapping between them; `CoreIngestor` wraps any
Agent-3 `Ingestor` so it satisfies the orchestrator's `Ingestor` protocol.

Mapping:
- extracted text: ocr -> source "ocr"; audio / video sound track -> source "asr" (the
  orchestrator passes "asr" texts to the VisionRouter as `extra_text`, Q-A3-9);
  label "attachment <n>" (1-based, attachments first, then media links).
- dropped items and partly used items: one source "other" text each, the note Agent 3
  would add to the prompt (config `ingest.text_labels`), so the model is told (Q-A3-5).
- images (VISION route only): attachment images -> "image", video frames -> "keyframe".
- last_node: the last DAG-UI ingest node that ran (asr > keyframes > ocr > modality), so
  the signals span hangs off it (docs/14).
"""

from __future__ import annotations

from neuroroute.core.context import Context
from neuroroute.core.contracts.ingest import ExtractedText, IngestedImage
from neuroroute.core.contracts.ingest import IngestResult as CoreIngestResult
from neuroroute.core.contracts.request import Request
from neuroroute.pipeline.ingest import _steps
from neuroroute.pipeline.ingest.base import Ingestor, IngestResult
from neuroroute.pipeline.ingest.config import IngestConfig


def _label(index: int) -> str:
    return f"attachment {index + 1}"


def _last_node(r: IngestResult) -> str:
    if r.asr:
        return "asr"
    if r.keyframes:
        return "keyframes"
    if r.ocr:
        return "ocr"
    if r.media or r.failures:
        return "modality"
    return "ingest"


def to_core_result(r: IngestResult, cfg: IngestConfig) -> CoreIngestResult:
    """Map Agent 3's IngestResult to the orchestrator's contract (Q-A1-6)."""
    texts = [
        ExtractedText(
            source="ocr" if e.source == "ocr" else "asr",
            label=_label(e.attachment_index),
            text=e.text,
        )
        for e in r.extracted
        if e.text
    ]
    by_index = {m.attachment_index: m for m in r.media}
    notes = [_steps.failure_note(f, cfg) for f in r.failures] + [
        _steps.warning_note(w, by_index.get(w.attachment_index), cfg) for w in r.warnings
    ]
    texts += [ExtractedText(source="other", label="note", text=n) for n in notes]
    images = [
        IngestedImage(
            source="image" if img.source == "attachment" else "keyframe",
            data_url=img.data_url,
            label=_label(img.attachment_index)
            + (f" at {img.timestamp_s:.1f}s" if img.timestamp_s is not None else ""),
        )
        for img in r.images
    ]
    return CoreIngestResult(texts=texts, images=images, last_node=_last_node(r))


class CoreIngestor:
    """The orchestrator's `Ingestor` over Agent 3's ingestor (e.g. LocalIngestor)."""

    def __init__(self, inner: Ingestor, cfg: IngestConfig) -> None:
        self._inner = inner
        self._cfg = cfg

    async def ingest(self, request: Request, ctx: Context) -> CoreIngestResult:
        return to_core_result(await self._inner.ingest(request, ctx), self._cfg)
