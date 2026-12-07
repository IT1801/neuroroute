"""The neutral router artifact's metadata (router.json).

Written by training/export/export_router.py.

Layout of an artifact directory:

    router.json                     this metadata
    heads/<head>_<i>.txt            LightGBM model strings, one per seed member
    knn.npz                         emb (n, dim) float32, values (n, 4) float32
    encoder/model.onnx              CLS-output ONNX encoder
    encoder/tokenizer.json          the encoder's tokenizer

Nothing here needs `training/` (or pickle) to load.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from neuroroute.core.errors import ConfigError

ROUTER_FORMAT = "neuroroute-router/1"
META_FILE = "router.json"


class _M(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class EncoderMeta(_M):
    name: str
    onnx: str
    tokenizer: str
    max_seq_length: int
    do_lower_case: bool
    pooling: str  # "cls"
    dim: int
    sha256: dict[str, str]


class Pattern(_M):
    pattern: str
    repl: str


class CleaningMeta(_M):
    """training/data/clean.py TextCleaner settings (router_text)."""

    strip_prefixes: list[str]
    replace_patterns: list[Pattern]
    question_first_marker: str
    question_first_min_chars: int
    max_chars: int


class IsotonicMeta(_M):
    x: list[float]
    y: list[float]
    increasing: bool


class HeadMeta(_M):
    members: list[str]  # model-string files, averaged
    calibration: IsotonicMeta


class KnnMeta(_M):
    file: str
    ks: list[int]
    chunk_rows: int


class Knob(_M):
    a: float
    b: float


class RouterMeta(_M):
    format: str
    source_run_id: str
    encoder: EncoderMeta
    cleaning: CleaningMeta
    hand_features: list[str]
    knn: KnnMeta | None
    heads: dict[str, HeadMeta]
    two_step_targets: dict[str, Knob | None]
    n_features: int


def load_meta(directory: Path) -> RouterMeta:
    """Read and check router.json (cheap: no LightGBM / onnxruntime import)."""
    path = directory / META_FILE
    if not path.exists():
        raise ConfigError(
            f"router artifact not found: {path} (export it with training/export/export_router.py; "
            "set NEUROROUTE_ROUTER_DIR)"
        )
    try:
        meta = RouterMeta.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (ValueError, ValidationError) as e:
        raise ConfigError(f"{path}: invalid router metadata: {e}") from e
    if meta.format != ROUTER_FORMAT:
        raise ConfigError(f"{path}: format {meta.format!r}, expected {ROUTER_FORMAT!r}")
    return meta
