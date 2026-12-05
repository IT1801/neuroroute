"""Reuse the ingest fixtures (config, context factory) for integration tests."""

from tests.unit.ingest.conftest import cfg, ctx_for, fetch_cfg

__all__ = ["cfg", "ctx_for", "fetch_cfg"]
