"""Cheap hand-built text features for the stacked estimator (docs/13 §5).

These stand in for stage-2 `Signals` until that stage exists. Each is a generic
property of a request any production router would see — length, math notation,
multiple-choice options, attached context, code — not a dataset identifier.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

_OPTION_RE = re.compile(r"\(([A-J])\)|(?:^|\s)([A-J])[.:]\s")
_CODE_RE = re.compile(r"```|\bdef |\breturn\b|\bclass |;\s*$|\{\s*$|#include")
_WH_RE = re.compile(r"^(what|how|why|which|who|when|where|is|are|can|does|do)\b", re.I)

FEATURE_NAMES = [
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
        float(np.log1p(len(t))),
        float(np.log1p(len(t.split()))),
        sum(c.isdigit() for c in t) / n,
        float(np.log1p(t.count("$") + t.count("\\"))),
        float(len(_OPTION_RE.findall(t))),
        float("Context:" in t),
        float("[diagram]" in t),
        float(t.count("?")),
        float(bool(_CODE_RE.search(t))),
        float(bool(_WH_RE.match(t))),
        sum(c.isupper() for c in t) / n,
    ]


def text_features(texts: pd.Series) -> np.ndarray:
    return np.asarray([_row(t) for t in texts], dtype=np.float32)
