"""TextEncoder protocol: the ONE sentence encoder every local model in the runtime shares.

Used by the trained router (artifacts/router.py) and by Agent 2's risk / tool detectors.
Implementation: artifacts/encoder.py (ONNX + tokenizers; no PyTorch at runtime).

Contract for `encode`:
- returns float32 of shape (len(texts), dim), each row L2-normalised (so a dot product
  is a cosine similarity);
- reproduces the encoder the router was trained with: same tokenizer, lowercasing,
  truncation to `max_seq_length` tokens, CLS pooling;
- is blocking CPU work: async callers must use `asyncio.to_thread`;
- may be called from several threads at once.

Embed once (Q-A2-11): the estimator stage embeds each query ONCE (`QueryEmbedder`, the
trained router) and hands the `QueryEmbedding` to the risk / tool detectors and the tier
heads. The embedded text is the router's cleaned `router_text` (training/data/clean.py rules:
boilerplate prefixes stripped, whitespace collapsed, long "...Question: q" reordered
question-first), not the raw query; `QueryEmbedding.text` carries exactly what was encoded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from neuroroute.core.context import Context

Embeddings = NDArray[np.float32]


class TextEncoder(Protocol):
    name: str  # e.g. "BAAI/bge-small-en-v1.5"
    dim: int
    max_seq_length: int

    def encode(self, texts: list[str]) -> Embeddings: ...


def l2_normalise(x: NDArray[Any]) -> Embeddings:
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)
    return np.asarray(x / norm, dtype=np.float32)


@dataclass(frozen=True)
class QueryEmbedding:
    """One query's embedding from the shared encoder.

    A frozen dataclass rather than a pydantic model: it carries a numpy vector and never
    leaves the process (it is not logged or serialised).
    """

    text: str  # exactly what was encoded (the router's cleaned text)
    vector: Embeddings  # shape (dim,), float32, L2-normalised
    encoder: str  # TextEncoder.name


class QueryEmbedder(Protocol):
    """Embeds a query once per request with the shared TextEncoder (async; own timeout)."""

    @property
    def text_encoder(self) -> TextEncoder: ...

    async def embed(self, text: str, ctx: Context) -> QueryEmbedding: ...


@dataclass(frozen=True)
class SharedResources:
    """Heavy objects built once by the composition root and handed to wired factories
    that declare a `shared` parameter: `factory(cfg, paths, shared=SharedResources(...))`.
    `text_encoder` is None when no trained router is wired."""

    text_encoder: TextEncoder | None = None
