"""Stage 5 contracts: Draft, ToolResult, LogprobStats (docs/09 § Stage 5).

Additions beyond docs/09:
- `ReplayRecord` and `Draft.replay`: which SPROUT row/model produced a replayed answer and
  its stored judge score (read by the replay verifier stand-in).
- `Draft.usd`, `tokens_in/out`, `error`, `latency_estimated`, `role`.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.core.contracts.enums import TierField, ToolName


class ToolResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    tool: ToolName
    ok: bool
    value: Any = None
    error: str | None = None
    latency_ms: float
    usd: float = 0.0


class LogprobStats(BaseModel):
    """Recorded only. Not used in the PASS/FAIL decision (user decision)."""

    model_config = ConfigDict(frozen=True)

    mean: float
    min: float
    entropy_mean: float
    n_tokens: int
    available: bool = True


class ReplayRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    sprout_key: str
    sprout_column: str
    score: float  # SPROUT judge score, 0..1
    judge_response: str | None = None
    matched_exactly: bool = True  # False: matched after ignoring outer whitespace
    tokens_out_stored: int | None = None  # SPROUT's stored output tokens, before the cap
    tokens_capped: bool = False  # True: cost/latency counted replay.max_output_tokens instead


class Draft(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    tier: TierField
    attempt: int
    model: str
    role: str
    self_reported_confidence: float | None = None
    logprob_stats: LogprobStats | None = None
    tool_results: list[ToolResult] = Field(default_factory=list)
    samples: list[str] = Field(default_factory=list)
    finish_reason: str
    usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    latency_estimated: bool = False
    replay: ReplayRecord | None = None
    error: str | None = None  # generation failed after retries; text is empty
