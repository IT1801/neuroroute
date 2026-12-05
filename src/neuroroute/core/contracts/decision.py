"""Stage 7 contracts: Decision and Attempt (docs/09 § Stage 7)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.core.contracts.confidence import ConfidenceReport
from neuroroute.core.contracts.draft import Draft
from neuroroute.core.contracts.enums import Status, TierField


class Decision(BaseModel):
    model_config = ConfigDict(frozen=True)

    action: Literal["terminate", "escalate", "abstain"]
    status: Status | None = None
    next_tier: TierField | None = None
    reason: str


class Attempt(BaseModel):
    model_config = ConfigDict(frozen=True)

    tier: TierField
    plan_rationale: str
    draft: Draft
    confidence: ConfidenceReport
    decision: Decision
    span_ids: list[str] = Field(default_factory=list)
