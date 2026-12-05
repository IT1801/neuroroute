"""Stage 6 contracts: ConfidenceReport, SignalValue (docs/09 § Stage 6), VerifierVerdict.

User decision: the confidence check is a cross-family verifier returning PASS or FAIL plus
a one-sentence reason, with no numeric score. `ConfidenceReport` keeps the docs/09 shape so
a later fused score can slot in; for now `score` is the binary encoding of the verdict
(1.0 = PASS, 0.0 = FAIL) and `threshold` is `PASS_SCORE`.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.core.contracts.enums import VerdictLabel

PASS_SCORE = 1.0  # binary encoding of a PASS verdict, not a tunable threshold
FAIL_SCORE = 0.0


class SignalValue(BaseModel):
    model_config = ConfigDict(frozen=True)

    value: float = Field(ge=0.0, le=1.0)
    available: bool = True
    detail: str | None = None


class VerifierVerdict(BaseModel):
    """PASS/FAIL plus one-sentence reason. `stand_in` marks the replay-mode substitute."""

    model_config = ConfigDict(frozen=True)

    label: VerdictLabel
    reason: str
    verifier_model: str
    stand_in: bool = False
    parsed: bool = True  # False when the verifier's output could not be parsed

    @property
    def passed(self) -> bool:
        return self.label is VerdictLabel.PASS


class ConfidenceReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    score: float = Field(ge=0.0, le=1.0)
    signals: dict[str, SignalValue]
    threshold: float
    passed: bool
    hard_fails: list[str] = Field(default_factory=list)
    reason: str
    scoring_ms: float
    verdict: VerifierVerdict | None = None
