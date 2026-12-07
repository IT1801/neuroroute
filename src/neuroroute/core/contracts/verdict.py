"""Stage 3 contracts: ComplexityVerdict (docs/09 § Stage 3).

Changes from docs/09 (listed in the Agent-1 report):
- `difficulty`, `domain`, `needs_*` are optional: the trained V2 router predicts
  per-tier success, not a five-level difficulty, and nothing produces domain yet.
- `risk` may be None: the assessor failed, so the planner treats risk as unknown (-> T3).
- `RiskAssessment`: a Graded[Risk] that can also report degradation (e.g. the risk
  encoder failed); its reasons are copied into `ComplexityVerdict.degraded_reasons`.
- `tier_odds` added: P(T1 answer good), P(T2 answer good) from the trained router.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.core.contracts.enums import Difficulty, Domain, Risk, ToolName
from neuroroute.core.contracts.graded import Graded


class RiskAssessment(Graded[Risk]):
    """What a RiskAssessor may return instead of a plain Graded[Risk] (a subclass of it)."""

    degraded: bool = False
    degraded_reasons: list[str] = Field(default_factory=list)


class TierOdds(BaseModel):
    """Calibrated success probabilities from the trained router (training/models/router.py)."""

    model_config = ConfigDict(frozen=True)

    p_t1_good: float = Field(ge=0.0, le=1.0)
    p_t2_good: float = Field(ge=0.0, le=1.0)
    estimator: str  # e.g. "trained-v2-lgbm:<run_id>"
    latency_ms: float


class ComplexityVerdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    risk: Graded[Risk] | None  # None = risk assessor failed -> routes up to T3
    needs_tools: dict[ToolName, float] = Field(default_factory=dict)
    tier_odds: TierOdds | None = None  # None = estimator unavailable -> routes up

    difficulty: Graded[Difficulty] | None = None
    domain: Graded[Domain] | None = None
    needs_vision: Graded[bool] | None = None
    needs_audio: Graded[bool] | None = None
    needs_verification: Graded[bool] | None = None

    estimator: str
    latency_ms: float
    degraded: bool = False
    degraded_reasons: list[str] = Field(default_factory=list)
    raw: dict[str, Any] = Field(default_factory=dict)
