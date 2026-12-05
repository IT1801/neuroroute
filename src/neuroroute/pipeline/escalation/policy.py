"""best_of(history): the answer to return. Escalation must never make the answer worse.

Ranking, best first: verifier PASS over FAIL; a real answer over a failed generation;
then the higher tier; then the later attempt. So a PASS is never displaced by a later
FAIL, and when every attempt FAILed (abstain) the highest tier's answer is returned.
"""

from __future__ import annotations

from neuroroute.core.contracts.decision import Attempt


def _rank(a: Attempt) -> tuple[int, int, int, int]:
    return (
        int(a.confidence.passed),
        int(a.draft.error is None and bool(a.draft.text.strip())),
        int(a.tier),
        a.draft.attempt,
    )


def best_of(history: list[Attempt]) -> Attempt:
    if not history:
        raise ValueError("best_of() needs at least one attempt")
    return max(history, key=_rank)
