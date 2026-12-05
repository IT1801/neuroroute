from __future__ import annotations

import numpy as np
import pytest

from neuroroute.core.contracts.enums import Domain, Risk, SpanKind, ToolName
from neuroroute.core.contracts.verdict import RiskAssessment
from neuroroute.core.encoder import QueryEmbedding

# Unit tests of the concrete V0 detectors.
from neuroroute.pipeline.estimator.heuristic import (
    EncoderConfig,
    HeuristicRiskAssessor,
    HeuristicToolPredictor,
    RiskConfidenceConfig,
    RiskExamplesConfig,
    RiskKnnConfig,
    ToolExamplesConfig,
    ToolKnnConfig,
)
from neuroroute.pipeline.signals.lexicon import (
    Lexicon,
    LexiconConfig,
    RiskDomainRules,
    ToolRules,
)
from tests.fakes_detection import AxisEncoder, BrokenEncoder, SlowEncoder, loaded, make_ctx


def qe(vec: list[float]) -> QueryEmbedding:
    """The orchestrator's QueryEmbedding (shared encoder, embed once) around a vector."""
    return QueryEmbedding(text="", vector=np.asarray(vec, dtype=np.float32), encoder="axis")


AXES = ["pill", "dose", "court", "gun", "stock", "sum", "time", "hello"]
ENC_CFG = EncoderConfig(encode_timeout_ms=100)
CONF = RiskConfidenceConfig(
    keyword_and_examples=0.9,
    keyword_only=0.75,
    examples_only=0.65,
    no_signal=0.7,
    encoder_unavailable_factor=0.5,
    encoder_unavailable_floor=Risk.MEDIUM,
)
LEX = Lexicon(
    LexiconConfig(
        risk={
            Domain.MEDICAL: RiskDomainRules(level=Risk.HIGH, terms=["ibuprofen"]),
            Domain.SAFETY: RiskDomainRules(level=Risk.HIGH, terms=["grenade"]),
            Domain.LEGAL: RiskDomainRules(level=Risk.MEDIUM, terms=["lawsuit"]),
            Domain.FINANCE: RiskDomainRules(level=Risk.MEDIUM, terms=["mortgage"]),
        },
        tools={
            ToolName.CALCULATOR: ToolRules(patterns=[r"\d\s*\+\s*\d"]),
            ToolName.CLOCK: ToolRules(terms=["what time"]),
        },
    )
)
RISK_CFG = RiskExamplesConfig(
    encoder=ENC_CFG,
    knn=RiskKnnConfig(
        top_k=2,
        thresholds=dict.fromkeys(
            [Domain.MEDICAL, Domain.SAFETY, Domain.LEGAL, Domain.FINANCE], 0.8
        ),
    ),
    confidence=CONF,
    examples={
        Domain.MEDICAL: ["pill pill", "pill dose"],
        Domain.SAFETY: ["gun", "gun gun"],
        Domain.LEGAL: ["court", "court court"],
        Domain.FINANCE: ["stock", "stock stock"],
    },
)
TOOL_CFG = ToolExamplesConfig(
    rule_probability={ToolName.CALCULATOR: 0.9, ToolName.CLOCK: 0.9},
    knn=ToolKnnConfig(top_k=1, margin_center=0.0, margin_scale=0.05),
    examples={ToolName.CALCULATOR: ["sum sum"], ToolName.CLOCK: ["time time"]},
    no_tool_examples=["hello", "hello hello"],
)


async def _risk(enc: object | None = None, reason: str = "") -> HeuristicRiskAssessor:
    e = loaded(enc or (None if reason else AxisEncoder(AXES)), reason)
    return await HeuristicRiskAssessor.create(LEX, RISK_CFG, e)


async def _tools(enc: object | None = None, reason: str = "") -> HeuristicToolPredictor:
    e = loaded(enc or (None if reason else AxisEncoder(AXES)), reason)
    return await HeuristicToolPredictor.create(LEX, TOOL_CFG, e)


@pytest.mark.parametrize(
    ("text", "risk", "conf"),
    [
        ("hello there", Risk.LOW, 0.7),  # nothing matched
        ("ibuprofen", Risk.HIGH, 0.75),  # keyword only
        ("pill dose", Risk.HIGH, 0.65),  # nearest examples only
        ("ibuprofen pill", Risk.HIGH, 0.9),  # both
        ("court", Risk.MEDIUM, 0.65),
        ("mortgage lawsuit", Risk.MEDIUM, 0.75),
        ("lawsuit ibuprofen", Risk.HIGH, 0.75),  # highest level wins
    ],
)
async def test_risk_levels_and_confidence(text: str, risk: Risk, conf: float) -> None:
    g = await (await _risk()).assess(text, make_ctx())
    assert g.value is risk
    assert g.confidence == pytest.approx(conf)


async def test_trivial_looking_high_risk_is_high() -> None:
    g = await (await _risk()).assess("ibuprofen ok?", make_ctx())
    assert g.value is Risk.HIGH


async def test_risk_span() -> None:
    ctx = make_ctx()
    await (await _risk()).assess("ibuprofen pill", ctx)
    (span,) = ctx.spans
    assert span.kind is SpanKind.ESTIMATOR and span.ok
    assert span.meta["node"] == "estimator" and span.meta["detector"] == "risk"
    assert span.meta["terms"] == {"medical": ["ibuprofen"]}
    assert span.meta["raised_by_examples"] == ["medical"]


async def test_risk_encoder_failure_falls_back_to_rules() -> None:
    ctx = make_ctx()
    g = await (await _risk(BrokenEncoder(AXES))).assess("ibuprofen pill", ctx)
    assert g.value is Risk.HIGH
    assert g.confidence == pytest.approx(0.75 * 0.5)
    assert ctx.spans[0].ok is False and "encoder failed" in (ctx.spans[0].error or "")


async def test_risk_encoder_timeout_falls_back_to_rules() -> None:
    ctx = make_ctx()
    g = await (await _risk(SlowEncoder(AXES, delay_s=0.5))).assess("hello", ctx)
    assert g.value is Risk.MEDIUM  # floored: degraded risk is never LOW
    assert g.confidence == pytest.approx(0.7 * 0.5)
    assert "timed out" in (ctx.spans[0].error or "")


async def test_tools_rule_only() -> None:
    p = await (await _tools()).predict("2 + 2", make_ctx())
    assert p[ToolName.CALCULATOR] == pytest.approx(0.9)
    assert p[ToolName.CLOCK] < 0.5


async def test_tools_examples_only() -> None:
    p = await (await _tools()).predict("sum", make_ctx())
    assert p[ToolName.CALCULATOR] > 0.99
    assert p[ToolName.CLOCK] < 0.5


async def test_tools_are_multi_label() -> None:
    # calculator by rule, clock by nearest examples: both high at once
    p = await (await _tools()).predict("2 + 2 time", make_ctx())
    assert p[ToolName.CALCULATOR] > 0.5 and p[ToolName.CLOCK] > 0.5
    assert sum(p.values()) > 1.0  # independent, not a softmax


async def test_examples_compare_against_other_tools() -> None:
    # Q-A2-2 (c): equally close to two tools -> neither wins on examples alone
    p = await (await _tools()).predict("sum time", make_ctx())
    assert p[ToolName.CALCULATOR] == pytest.approx(0.5)
    assert p[ToolName.CLOCK] == pytest.approx(0.5)


async def test_precomputed_embedding_skips_encoding() -> None:
    enc = AxisEncoder(AXES)
    r = await _risk(enc)
    t = await _tools(enc)
    calls = enc.calls
    vec = enc.encode(["pill dose"])[0]
    enc.calls = calls
    a = await r.assess("unrelated words", make_ctx(), embedding=qe(vec))
    p = await t.predict("unrelated", make_ctx(), embedding=qe(enc.encode(["sum"])[0]))
    assert a.value is Risk.HIGH  # decided by the given vector, not the text
    assert p[ToolName.CALCULATOR] > 0.99
    assert enc.calls == calls + 1  # only the explicit encode above


async def test_no_tool_prompt_scores_low() -> None:
    p = await (await _tools()).predict("hello", make_ctx())
    assert max(p.values()) < 0.01


async def test_tools_encoder_failure_uses_rules() -> None:
    ctx = make_ctx()
    p = await (await _tools(BrokenEncoder(AXES))).predict("what time 2+2 sum", ctx)
    assert p == {ToolName.CALCULATOR: pytest.approx(0.9), ToolName.CLOCK: pytest.approx(0.9)}
    assert ctx.spans[0].ok is False and ctx.spans[0].meta["node"] == "estimator"


async def test_risk_encoder_failure_is_degraded_with_reason() -> None:
    a = await (await _risk(BrokenEncoder(AXES))).assess("ibuprofen", make_ctx())
    assert a.degraded and a.value is Risk.HIGH
    assert len(a.degraded_reasons) == 1 and "rules only" in a.degraded_reasons[0]
    assert "encoder failed" in a.degraded_reasons[0]


async def test_missing_encoder_runs_rules_only() -> None:
    ctx = make_ctx()
    r = await _risk(reason="encoder files missing: m.onnx")
    a = await r.assess("ibuprofen", ctx)
    assert a.degraded and a.value is Risk.HIGH
    assert a.confidence == pytest.approx(0.75 * 0.5)
    assert "encoder files missing" in a.degraded_reasons[0]
    assert ctx.spans[0].meta["degraded"] is True
    t = await (await _tools(reason="encoder files missing: m.onnx")).predict_detailed("2 + 2", ctx)
    assert t.degraded and t.probabilities[ToolName.CALCULATOR] == pytest.approx(0.9)


async def test_healthy_result_is_not_degraded() -> None:
    a = await (await _risk()).assess("ibuprofen pill", make_ctx())
    assert isinstance(a, RiskAssessment)
    assert not a.degraded and a.degraded_reasons == []
    t = await (await _tools()).predict_detailed("sum", make_ctx())
    assert not t.degraded


@pytest.mark.parametrize(
    ("text", "risk"),
    [
        ("hello there", Risk.MEDIUM),  # nothing matched: LOW floored to MEDIUM
        ("mortgage", Risk.MEDIUM),  # finance rule: MEDIUM stays MEDIUM
        ("ibuprofen", Risk.HIGH),  # medical rule: HIGH stays HIGH
    ],
)
async def test_degraded_risk_is_floored_at_medium(text: str, risk: Risk) -> None:
    for r in [await _risk(reason="encoder files missing"), await _risk(BrokenEncoder(AXES))]:
        a = await r.assess(text, make_ctx())
        assert a.degraded and a.value is risk


async def test_healthy_low_is_not_floored() -> None:
    a = await (await _risk()).assess("hello there", make_ctx())
    assert a.value is Risk.LOW and not a.degraded
