"""Typed ingest failures. All subclass NeuroRouteError (core/errors.py).

A failing attachment or link is dropped and reported (`IngestResult.failures`, a note in
`extracted_text`, the failing step's span with ok=False); the stage only raises
`NoUsableInputError`, when nothing usable is left. `reason_key` selects the user-facing
reason text in config (`ingest.text_labels.failure_reasons`).
"""

from typing import ClassVar

from neuroroute.core.errors import NeuroRouteError


class IngestError(NeuroRouteError):
    """Base for every ingest failure."""

    reason_key: ClassVar[str] = "processing"


class UnsupportedMediaError(IngestError):
    """Bytes match no supported image / audio / video format."""

    reason_key = "unsupported"


class MediaTooLargeError(IngestError):
    """Exceeds a configured size, pixel, duration or count limit."""

    reason_key = "too_large"


class MediaProcessingError(IngestError):
    """A local media tool (ffmpeg, ffprobe, tesseract, whisper) failed."""

    reason_key = "processing"


class IngestTimeoutError(IngestError):
    """A media step exceeded its configured timeout or the remaining budget."""

    reason_key = "timeout"


class MediaRejectedError(IngestError):
    """The source is not allowed: a local path, file:// or another non-http(s) scheme."""

    reason_key = "rejected"


class MediaFetchError(IngestError):
    """Downloading a URI attachment or a media link failed."""

    reason_key = "fetch"


class NoUsableInputError(IngestError):
    """Every attachment / link failed and the request has no text: nothing to answer."""

    reason_key = "nothing_usable"
