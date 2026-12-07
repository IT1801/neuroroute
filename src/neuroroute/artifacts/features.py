"""Router input features, ported (not imported) from training/{clean,features,knn}.py.

Any change here must be mirrored there; the export verifier
(training/export/verify_router_export.py) checks the two produce identical probabilities.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from neuroroute.artifacts.manifest import CleaningMeta
from neuroroute.core.encoder import l2_normalise

F32 = NDArray[np.float32]
_WS_RE = re.compile(r"\s+")


# ------------------------------------------------------------- text cleaning (clean.py)


@dataclass(frozen=True)
class RouterTextCleaner:
    """Produces `router_text` from a raw prompt exactly as training/data/clean.py TextCleaner."""

    prefixes: tuple[re.Pattern[str], ...]
    replacements: tuple[tuple[re.Pattern[str], str], ...]
    marker: str
    question_first_min_chars: int
    max_chars: int

    @classmethod
    def from_meta(cls, m: CleaningMeta) -> RouterTextCleaner:
        return cls(
            prefixes=tuple(re.compile(p, re.DOTALL) for p in m.strip_prefixes),
            replacements=tuple(
                (re.compile(r.pattern, re.DOTALL), r.repl) for r in m.replace_patterns
            ),
            marker=m.question_first_marker,
            question_first_min_chars=m.question_first_min_chars,
            max_chars=m.max_chars,
        )

    def __call__(self, text: str) -> str:
        for p in self.prefixes:
            text = p.sub("", text, count=1)
        for p, repl in self.replacements:
            text = p.sub(repl, text)
        text = _WS_RE.sub(" ", text).strip()
        if len(text) >= self.question_first_min_chars:
            i = text.rfind(self.marker)
            if i > 0:
                text = f"{text[i:].strip()} Context: {text[:i].strip()}"
        return text[: self.max_chars]


# ------------------------------------------------------------- hand features (features.py)

_OPTION_RE = re.compile(r"\(([A-J])\)|(?:^|\s)([A-J])[.:]\s")
_CODE_RE = re.compile(r"```|\bdef |\breturn\b|\bclass |;\s*$|\{\s*$|#include")
_WH_RE = re.compile(r"^(what|how|why|which|who|when|where|is|are|can|does|do)\b", re.I)

HAND_FEATURES = [
    "log_chars",
    "log_words",
    "digit_frac",
    "log_latex_marks",
    "n_options",
    "has_context",
    "has_diagram",
    "n_question_marks",
    "has_code",
    "starts_wh",
    "upper_frac",
]


def _row(t: str) -> list[float]:
    n = max(len(t), 1)
    return [
        math.log1p(len(t)),
        math.log1p(len(t.split())),
        sum(c.isdigit() for c in t) / n,
        math.log1p(t.count("$") + t.count("\\")),
        float(len(_OPTION_RE.findall(t))),
        float("Context:" in t),
        float("[diagram]" in t),
        float(t.count("?")),
        float(bool(_CODE_RE.search(t))),
        float(bool(_WH_RE.match(t))),
        sum(c.isupper() for c in t) / n,
    ]


def hand_features(texts: list[str]) -> F32:
    return np.asarray([_row(t) for t in texts], dtype=np.float32)


# ------------------------------------------------------------- kNN features (knn.py)


@dataclass(frozen=True)
class KnnIndex:
    emb: F32  # train routing embeddings, L2-normalised
    values: F32  # per-row T1/T2/T3 pass + difficulty_frac
    ks: list[int]
    chunk_rows: int

    def features(self, q: F32) -> F32:
        q = l2_normalise(q)
        kmax = max(self.ks)
        n_out = len(self.ks) * self.values.shape[1] + 2
        out = np.empty((len(q), n_out), dtype=np.float32)
        for start in range(0, len(q), self.chunk_rows):
            sims = q[start : start + self.chunk_rows] @ self.emb.T
            top = np.argpartition(-sims, kmax - 1, axis=1)[:, :kmax]
            top_sims = np.take_along_axis(sims, top, axis=1)
            order = np.argsort(-top_sims, axis=1)
            top = np.take_along_axis(top, order, axis=1)
            top_sims = np.take_along_axis(top_sims, order, axis=1)
            cols = [self.values[top[:, :k]].mean(axis=1) for k in self.ks]
            out[start : start + self.chunk_rows] = np.hstack(
                [*cols, top_sims[:, :1], top_sims[:, : min(self.ks)].mean(axis=1, keepdims=True)]
            )
        return out


def router_features(emb: F32, hand: F32, knn: F32 | None) -> F32:
    """[embedding | hand features | kNN features] (training/models/train_lgbm.py
    router_features)."""
    return np.hstack([emb, hand] if knn is None else [emb, hand, knn])
