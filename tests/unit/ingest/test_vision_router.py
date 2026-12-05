from __future__ import annotations

from pathlib import Path

import pytest

from neuroroute.core.context import Context
from neuroroute.core.contracts.enums import Risk, SpanKind, Tier
from neuroroute.core.contracts.graded import Graded
from neuroroute.core.errors import ConfigError
from neuroroute.pipeline.estimator.base import VisionRouter
from neuroroute.pipeline.planner.vision import (
    RuleVisionRouter,
    VisionRouterConfig,
    load_vision_router_config,
)
from tests.unit.ingest.conftest import CONFIG_PATH, CtxFor, make_request


@pytest.fixture
def rcfg() -> VisionRouterConfig:
    return load_vision_router_config(CONFIG_PATH)


@pytest.fixture
def router(rcfg: VisionRouterConfig) -> RuleVisionRouter:
    return RuleVisionRouter(rcfg)


def _risk(value: Risk, conf: float = 0.9) -> Graded[Risk]:
    return Graded(value=value, confidence=conf)


async def _choose(
    router: VisionRouter, text: str, risk: Graded[Risk], ctx_for: CtxFor
) -> tuple[Tier, str, Context]:
    req = make_request(text)
    ctx = ctx_for(req)
    c = await router.choose(req, risk, ctx)
    return c.tier, c.detail, ctx


async def test_default_is_t2_low(router: RuleVisionRouter, ctx_for: CtxFor) -> None:
    tier, detail, ctx = await _choose(router, "Describe this photo.", _risk(Risk.LOW), ctx_for)
    assert (tier, detail) == (Tier.T2, "low")
    (span,) = ctx.spans
    assert span.kind is SpanKind.PLANNER
    assert span.meta["target_node"] == "vision_medium"


@pytest.mark.parametrize("risk", [Risk.HIGH, Risk.CRITICAL])
async def test_high_risk_goes_t3_high(
    router: RuleVisionRouter, ctx_for: CtxFor, risk: Risk
) -> None:
    tier, detail, ctx = await _choose(router, "What is this pill?", _risk(risk), ctx_for)
    assert (tier, detail) == (Tier.T3, "high")
    assert ctx.spans[0].meta["target_node"] == "vision_large"


@pytest.mark.parametrize(
    "text",
    [
        "What does this bar chart show for 2024?",
        "How many people are in the picture?",
        "Is the cup to the left of the laptop?",
        "What is between the two trees?",
    ],
)
async def test_keyword_questions_go_t3_high(
    router: RuleVisionRouter, ctx_for: CtxFor, text: str
) -> None:
    tier, detail, _ = await _choose(router, text, _risk(Risk.NONE), ctx_for)
    assert (tier, detail) == (Tier.T3, "high")


async def test_keywords_match_whole_words_only(router: RuleVisionRouter, ctx_for: CtxFor) -> None:
    # "account" contains "count"; "plotting" is not "plot" (whole-word match).
    tier, _, _ = await _choose(
        router, "Which account is this, plotting aside?", _risk(Risk.LOW), ctx_for
    )
    assert tier is Tier.T2


async def test_medium_risk_alone_stays_default(router: RuleVisionRouter, ctx_for: CtxFor) -> None:
    tier, _, _ = await _choose(router, "What brand is this?", _risk(Risk.MEDIUM), ctx_for)
    assert tier is Tier.T2


async def test_uncertain_risk_routes_up_by_default(
    router: RuleVisionRouter, rcfg: VisionRouterConfig, ctx_for: CtxFor
) -> None:
    floor = rcfg.uncertain_risk_confidence_below
    assert floor is not None  # Q-A3-4: enabled
    tier, _, _ = await _choose(router, "What is this?", _risk(Risk.LOW, floor / 2), ctx_for)
    assert tier is Tier.T3
    tier, _, _ = await _choose(router, "What is this?", _risk(Risk.LOW, floor), ctx_for)
    assert tier is Tier.T2  # at the threshold: not uncertain


async def test_uncertain_risk_knob_can_be_disabled(
    rcfg: VisionRouterConfig, ctx_for: CtxFor
) -> None:
    r = RuleVisionRouter(rcfg.model_copy(update={"uncertain_risk_confidence_below": None}))
    tier, _, _ = await _choose(r, "What is this?", _risk(Risk.LOW, 0.1), ctx_for)
    assert tier is Tier.T2


async def test_uncertain_risk_routes_up_when_enabled(
    rcfg: VisionRouterConfig, ctx_for: CtxFor
) -> None:
    r = RuleVisionRouter(rcfg.model_copy(update={"uncertain_risk_confidence_below": 0.6}))
    tier, _, _ = await _choose(r, "What is this?", _risk(Risk.LOW, 0.3), ctx_for)
    assert tier is Tier.T3


def test_config_rejects_text_only_tier(rcfg: VisionRouterConfig) -> None:
    raw = rcfg.model_dump()
    raw["default_tier"] = "T1"
    with pytest.raises(ValueError, match="no vision model"):
        VisionRouterConfig.model_validate(raw)


def test_bad_config_file_raises_config_error(tmp_path: Path) -> None:
    p = tmp_path / "m.yaml"
    p.write_text("vision_router: {default_tier: T2}\n")
    with pytest.raises(ConfigError):
        load_vision_router_config(p)


async def test_transcript_keywords_route_up(router: RuleVisionRouter, ctx_for: CtxFor) -> None:
    # Q-A3-9: the question was spoken; only the transcript says "how many".
    req = make_request("Answer the question in the voice note.")
    c = await router.choose(
        req, _risk(Risk.LOW), ctx_for(req), extra_text="how many cups are on the table"
    )
    assert (c.tier, c.detail) == (Tier.T3, "high") and c.reason.startswith("transcript")


async def test_no_transcript_keeps_default(router: RuleVisionRouter, ctx_for: CtxFor) -> None:
    req = make_request("Describe it.")
    c = await router.choose(req, _risk(Risk.LOW), ctx_for(req), extra_text=None)
    assert c.tier is Tier.T2


async def test_force_tier_hint_raises(router: RuleVisionRouter, ctx_for: CtxFor) -> None:
    req = make_request("Describe it.", hints={"force_tier": "T3"})
    c = await router.choose(req, _risk(Risk.LOW), ctx_for(req))
    assert (c.tier, c.detail) == (Tier.T3, "high") and "client hint" in c.reason


@pytest.mark.parametrize("hint", ["T1", "T2", "T0", "bogus"])
async def test_force_tier_hint_never_lowers(
    router: RuleVisionRouter, ctx_for: CtxFor, hint: str
) -> None:
    req = make_request("What is this pill?", hints={"force_tier": hint})
    c = await router.choose(req, _risk(Risk.HIGH), ctx_for(req))
    assert c.tier is Tier.T3 and "ignored" in c.reason
