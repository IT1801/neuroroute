"""Text and label cleaning for estimator training data.

Text cleaning produces `router_text`, the string the estimator actually sees.
The raw prompt is never modified. Label filters mark rows to exclude from
train/calibration; eval rows are never filtered on labels.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from training.settings import CleaningCfg

_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class TextCleaner:
    """Compiled form of CleaningCfg's text rules."""

    prefixes: tuple[re.Pattern[str], ...]
    replacements: tuple[tuple[re.Pattern[str], str], ...]
    marker: str
    question_first_min_chars: int
    max_chars: int

    @classmethod
    def from_cfg(cls, cfg: CleaningCfg) -> TextCleaner:
        return cls(
            prefixes=tuple(re.compile(p, re.DOTALL) for p in cfg.strip_prefixes),
            replacements=tuple(
                (re.compile(r.pattern, re.DOTALL), r.repl) for r in cfg.replace_patterns
            ),
            marker=cfg.question_first_marker,
            question_first_min_chars=cfg.question_first_min_chars,
            max_chars=cfg.max_chars,
        )

    def __call__(self, text: str) -> str:
        for p in self.prefixes:
            text = p.sub("", text, count=1)
        for p, repl in self.replacements:
            text = p.sub(repl, text)
        text = _WS_RE.sub(" ", text).strip()
        text = self._question_first(text)
        return text[: self.max_chars]

    def _question_first(self, text: str) -> str:
        """'<long context> Question: q' -> 'Question: q Context: <long context>'."""
        if len(text) < self.question_first_min_chars:
            return text
        i = text.rfind(self.marker)
        if i <= 0:
            return text
        head, tail = text[:i].strip(), text[i:].strip()
        return f"{tail} Context: {head}"


def label_noise_mask(df: pd.DataFrame, cfg: CleaningCfg, tiers: list[str]) -> pd.Series:
    """True for rows whose label is too noisy to train or calibrate on."""
    lo, hi = cfg.partial_credit_band
    scores = df[[f"score_{t}" for t in tiers]]
    noisy = ((scores >= lo) & (scores < hi)).any(axis=1)
    if cfg.drop_unsolved:
        noisy |= df["unsolved"]
    return noisy
