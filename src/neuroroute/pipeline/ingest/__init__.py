"""INGEST stage. Public entry point: `Ingestor.ingest()` -> `IngestResult`."""

from neuroroute.pipeline.ingest.base import Ingestor, IngestResult

__all__ = ["IngestResult", "Ingestor"]
