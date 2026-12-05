"""Stage 2 contracts: Signals (docs/09 § Stage 2), plus the T0 gate result.

`Signals` is kept verbatim from docs/09 for whoever implements signal extraction.
`GateResult` is an addition: the T0 probe's outcome, which the orchestrator needs
whether or not full signal extraction is wired.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from neuroroute.core.contracts.enums import Domain
from neuroroute.core.contracts.graded import Graded


class Signals(BaseModel):
    model_config = ConfigDict(frozen=True)

    token_count: int
    char_count: int
    length_band: Literal["tiny", "short", "medium", "long"]
    language: str

    has_question_mark: bool
    has_arithmetic: bool
    has_temporal_reference: bool
    has_code_markers: bool
    has_url: bool
    imperative_count: int

    risk_lexicon_hits: dict[Domain, int]
    risk_lexicon_terms: list[str]

    cache_key: str
    cache_hit: bool
    template_match: Graded[str] | None

    extraction_ms: float


class GateResult(BaseModel):
    """Outcome of the T0 probe: a template reply or an answer-cache hit, or neither."""

    model_config = ConfigDict(frozen=True)

    cache_key: str
    hit: Literal["template", "cache"] | None = None
    intent: str | None = None  # template intent, e.g. "greeting"
    text: str | None = None  # the reply to return on a hit
    source_tier_path: list[str] = []  # for cache hits: how the cached answer was produced
