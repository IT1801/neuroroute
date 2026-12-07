"""Types that cross bench module boundaries (docs/06 rule 2: no dicts as interfaces)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class StoredAnswer(_Frozen):
    """One SPROUT model's stored answer to a prompt, with SPROUT's own judge score."""

    score: float | None
    tokens_in: int
    tokens_out: int
    text: str | None = None


class BenchItem(_Frozen):
    """One benchmark prompt. `stored` is keyed by tier (T1/T2/T3) and, if present, `verifier`."""

    id: str  # SPROUT key
    source: str  # stratum and per-bucket reporting key
    prompt: str
    golden_answer: str | None = None
    stored: dict[str, StoredAnswer] = Field(default_factory=dict)
    # D-037: how a LIVE answer is graded. "judge" = the Haiku judge against golden_answer
    # (SPROUT, TruthfulQA, NQ); "number" / "letter" = exact match (GSM8K, ARC).
    grading: Literal["judge", "number", "letter"] = "judge"


class ResponseView(BaseModel):
    """The subset of docs/09 `Response` the harness reads.

    Validated from whatever the pipeline returns (`from_attributes=True`), so the real
    pydantic `Response` and a test fake both fit. Extra fields are ignored.
    """

    model_config = ConfigDict(frozen=True, extra="ignore", from_attributes=True)

    request_id: str
    text: str
    status: str
    confidence: float
    tier_path: list[str]
    total_ms: float
    total_usd: float
    escalations: int
    degraded: bool = False
    # Which model and tier produced `text` (user decision, Q-A4-2; Agent 1 adds these to
    # docs/09 Response). `best_of(history)` may return an earlier attempt than the last.
    final_model: str | None = None
    final_tier: str | None = None
    # REPLAY: model calls whose stored output was capped at the replay token cap.
    replay_tokens_capped: int = 0

    @field_validator("tier_path", mode="before")
    @classmethod
    def _tier_names(cls, v: list[Any]) -> list[str]:
        """docs/09 `Tier` is an IntEnum (T3 == 3); the harness names tiers "T0".."T3"."""
        return [tier_name(t) for t in v]

    @field_validator("final_tier", mode="before")
    @classmethod
    def _final_tier_name(cls, v: Any) -> str | None:
        return None if v is None else tier_name(v)

    @field_validator("status", mode="before")
    @classmethod
    def _status_value(cls, v: Any) -> str:
        return str(getattr(v, "value", v))


def tier_name(t: Any) -> str:
    if isinstance(t, str):
        return t if t.startswith("T") else f"T{t}"
    name = getattr(t, "name", None)
    return name if isinstance(name, str) else f"T{int(t)}"


class ItemOutcome(_Frozen):
    """One policy's result on one item. `score is None` means unscored (see `error`).

    For an abstention, `score` is the grade of the answer that was returned anyway; the
    headline quality counts it as 0 regardless (user decision, Q-A4-3).
    """

    item_id: str
    policy: str
    source: str
    tier_path: list[str]
    score: float | None
    usd: float
    latency_ms: float
    latency_estimated: bool
    escalations: int = 0
    abstained: bool = False
    status: str = "ok"
    confidence: float | None = None
    error: str | None = None
    # Tier whose model produced the answer, when it is not simply tier_path[-1].
    answer_tier: str | None = None
    answer_model: str | None = None
    # REPLAY: stored output tokens were capped at live.answer_max_tokens (Q-A4-6).
    tokens_capped: bool = False
    # REPLAY: the response text differs from the stored answer it was scored against.
    text_mismatch: bool = False
    # The graded answer text, for the judge spot-check sheet (bench/reporting/spotcheck.py).
    answer: str | None = None

    @property
    def final_tier(self) -> str | None:
        if self.answer_tier:
            return self.answer_tier
        return self.tier_path[-1] if self.tier_path else None
