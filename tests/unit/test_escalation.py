"""Escalation controller and best_of invariants (docs/04, docs/06 Rule 8)."""

from __future__ import annotations

from neuroroute.core.budget import budget_for
from neuroroute.core.contracts import (
    Attempt,
    ConfidenceReport,
    CostEstimate,
    Decision,
    Draft,
    SignalValue,
    Status,
    Tier,
    VerdictLabel,
    VerifierVerdict,
)
from neuroroute.pipeline.confidence.scorer import score
from neuroroute.pipeline.escalation.controller import decide
from neuroroute.pipeline.escalation.policy import best_of
from tests.pipeline_fakes import cfg

C = cfg()


def report(passed: bool) -> ConfidenceReport:
    return ConfidenceReport(
        score=1.0 if passed else 0.0,
        signals={"verifier": SignalValue(value=1.0 if passed else 0.0)},
        threshold=1.0,
        passed=passed,
        reason="r",
        scoring_ms=0,
    )


def attempt(
    tier: Tier, n: int, passed: bool, text: str = "answer", error: str | None = None
) -> Attempt:
    return Attempt(
        tier=tier,
        plan_rationale="",
        draft=Draft(
            text=text,
            tier=tier,
            attempt=n,
            model="m",
            role="small",
            finish_reason="stop",
            error=error,
        ),
        confidence=report(passed),
        decision=Decision(action="terminate", reason=""),
    )


def test_pass_terminates() -> None:
    d = decide(report(True), Tier.T1, 0, budget_for(Tier.T1, C.tiers), None, C.tiers)
    assert d.action == "terminate" and d.status is Status.OK


def test_fail_escalates_one_tier() -> None:
    b = budget_for(Tier.T1, C.tiers)
    assert decide(report(False), Tier.T1, 0, b, CostEstimate(), C.tiers).next_tier is Tier.T2
    assert decide(report(False), Tier.T2, 1, b, CostEstimate(), C.tiers).next_tier is Tier.T3


def test_fail_at_t3_returns_answer_unverified() -> None:
    # D-032 (tiers.yaml top_tier_fail: flag): no abstention, the answer is returned flagged.
    assert C.tiers.top_tier_fail == "flag"
    d = decide(report(False), Tier.T3, 0, budget_for(Tier.T3, C.tiers), None, C.tiers)
    assert d.action == "terminate" and d.status is Status.UNVERIFIED and d.next_tier is None


def test_fail_at_t3_abstains_when_configured() -> None:
    tiers = C.tiers.model_copy(update={"top_tier_fail": "abstain"})  # D-010 behaviour
    d = decide(report(False), Tier.T3, 0, budget_for(Tier.T3, tiers), None, tiers)
    assert d.action == "abstain" and d.status is Status.LOW_CONFIDENCE


def test_escalation_cannot_exceed_max_escalations() -> None:
    b = budget_for(Tier.T1, C.tiers)
    b.max_escalations = 1
    d = decide(report(False), Tier.T2, 1, b, CostEstimate(), C.tiers)
    assert d.action == "terminate" and d.status is Status.ESCALATION_LIMIT


def test_escalation_cannot_exceed_cumulative_budget() -> None:
    b = budget_for(Tier.T1, C.tiers)
    b.spent_usd = C.tiers.tier(Tier.T2).budget.max_usd  # the whole T2 ceiling already spent
    d = decide(report(False), Tier.T1, 0, b, CostEstimate(usd=0.001), C.tiers)
    assert d.action == "terminate" and d.status is Status.BUDGET_EXHAUSTED


def test_hard_fail_never_passes() -> None:
    d = Draft(
        text="",
        tier=Tier.T1,
        attempt=0,
        model="m",
        role="small",
        finish_reason="error",
        error="boom",
    )
    v = VerifierVerdict(label=VerdictLabel.PASS, reason="?", verifier_model="v")
    r = score(d, v, 0)
    assert not r.passed and r.hard_fails


def test_best_of_never_regresses() -> None:
    h = [attempt(Tier.T1, 0, True, "t1"), attempt(Tier.T2, 1, False, "t2")]
    assert best_of(h).draft.text == "t1"


def test_best_of_all_fail_returns_highest_tier() -> None:
    h = [
        attempt(Tier.T1, 0, False, "t1"),
        attempt(Tier.T2, 1, False, "t2"),
        attempt(Tier.T3, 2, False, "t3"),
    ]
    assert best_of(h).draft.text == "t3"


def test_best_of_prefers_a_real_answer_over_an_error() -> None:
    h = [attempt(Tier.T2, 0, False, "t2"), attempt(Tier.T3, 1, False, "", error="down")]
    assert best_of(h).draft.text == "t2"
