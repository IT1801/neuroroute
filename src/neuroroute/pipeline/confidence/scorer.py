"""Stage 6: turn the verifier's verdict into a ConfidenceReport.

The decision is the verifier's PASS/FAIL alone (user decision). Logprobs stay recorded on
the Draft (and its span) for later analysis; they do not affect `passed`. An errored or
empty generation is a hard fail. `score` is the binary encoding of the verdict
(core/contracts/confidence).
"""

from __future__ import annotations

from neuroroute.core.contracts.confidence import (
    FAIL_SCORE,
    PASS_SCORE,
    ConfidenceReport,
    SignalValue,
    VerifierVerdict,
)
from neuroroute.core.contracts.draft import Draft


def score(draft: Draft, verdict: VerifierVerdict, scoring_ms: float) -> ConfidenceReport:
    passed = verdict.passed
    signals = {
        "verifier": SignalValue(
            value=PASS_SCORE if passed else FAIL_SCORE,
            detail=f"{verdict.verifier_model}: {verdict.label.value}"
            + (" (stand-in)" if verdict.stand_in else ""),
        )
    }
    hard_fails: list[str] = []
    if draft.error is not None:
        hard_fails.append(f"generation failed: {draft.error}")
    elif not draft.text.strip():
        hard_fails.append("empty generation")
    return ConfidenceReport(
        score=PASS_SCORE if passed and not hard_fails else FAIL_SCORE,
        signals=signals,
        threshold=PASS_SCORE,
        passed=passed and not hard_fails,
        hard_fails=hard_fails,
        reason=verdict.reason,
        scoring_ms=scoring_ms,
        verdict=verdict,
    )
