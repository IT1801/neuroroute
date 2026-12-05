"""Verifier: output parsing, cross-family mapping, failure handling, replay stand-in."""

from __future__ import annotations

import pytest

from neuroroute.core.contracts import (
    Draft,
    ImagePart,
    IngestedImage,
    IngestResult,
    ReplayRecord,
    RunMode,
    SpanKind,
    Tier,
    VerdictLabel,
)
from neuroroute.core.errors import ProviderError
from neuroroute.pipeline.confidence.signals.replay_stand_in import (
    STAND_IN_MODEL,
    ReplayStandInVerifier,
)
from neuroroute.pipeline.confidence.signals.verifier import ModelVerifier, parse_verdict
from neuroroute.providers.models.fake import FakeModelClient
from tests.pipeline_fakes import ctx


def draft(role: str, score: float | None = None, error: str | None = None) -> Draft:
    return Draft(
        text="" if error else "Paris",
        tier=Tier.T1,
        attempt=0,
        model="m",
        role=role,
        finish_reason="stop",
        error=error,
        replay=None
        if score is None
        else ReplayRecord(sprout_key="k", sprout_column="c", score=score),
    )


@pytest.mark.parametrize(
    ("raw", "label"),
    [
        ('{"verdict": "PASS", "reason": "correct"}', VerdictLabel.PASS),
        ('Sure!\n```json\n{"verdict": "fail", "reason": "wrong year"}\n```', VerdictLabel.FAIL),
        ("FAIL - the answer is wrong", VerdictLabel.FAIL),
    ],
)
def test_parse_verdict(raw: str, label: VerdictLabel) -> None:
    out = parse_verdict(raw)
    assert out is not None and out[0] is label


def test_parse_verdict_ambiguous() -> None:
    assert parse_verdict("could be PASS or FAIL") is None
    assert parse_verdict("no idea") is None


@pytest.mark.parametrize(
    ("role", "verifier_model"),
    [
        ("small", "openai/gpt-4o-mini"),
        ("medium", "meta-llama/llama-3.3-70b-instruct"),
        ("large", "meta-llama/llama-3.3-70b-instruct"),
    ],
)
async def test_cross_family_mapping(role: str, verifier_model: str) -> None:
    fake = FakeModelClient(default='{"verdict": "PASS", "reason": "ok"}')
    c = ctx()
    v = await ModelVerifier(fake).verify("q", IngestResult(), draft(role), "small", c)
    assert v.passed and v.verifier_model == verifier_model and not v.stand_in
    assert fake.calls[0].model == verifier_model
    sp = c.spans[0]
    assert sp.kind is SpanKind.VERIFIER and sp.meta["node"] == "verifier"
    assert sp.meta["verifier_model"] == verifier_model and sp.meta["from"] == ["small"]


async def test_vision_answers_go_to_maverick_with_images() -> None:
    fake = FakeModelClient(default='{"verdict": "FAIL", "reason": "misread chart"}')
    ing = IngestResult(
        images=[IngestedImage(source="image", data_url="data:image/png;base64,AA==")]
    )
    v = await ModelVerifier(fake).verify("q", ing, draft("medium"), "vision_medium", ctx())
    assert not v.passed and v.verifier_model == "meta-llama/llama-4-maverick"
    content = fake.calls[0].messages[1].content
    assert isinstance(content, list) and any(isinstance(p, ImagePart) for p in content)


async def test_unparseable_and_unavailable_are_fail() -> None:
    v = await ModelVerifier(FakeModelClient(default="hmm")).verify(
        "q", IngestResult(), draft("small"), "small", ctx()
    )
    assert not v.passed and not v.parsed
    down = FakeModelClient(default=ProviderError("down", retryable=False))  # type: ignore[arg-type]
    v2 = await ModelVerifier(down).verify("q", IngestResult(), draft("small"), "small", ctx())
    assert not v2.passed and "unavailable" in v2.reason


async def test_replay_stand_in_is_labelled() -> None:
    c = ctx(mode=RunMode.REPLAY)
    ok = await ReplayStandInVerifier().verify("q", IngestResult(), draft("small", 0.8), "small", c)
    bad = await ReplayStandInVerifier().verify("q", IngestResult(), draft("small", 0.7), "small", c)
    assert ok.passed and not bad.passed
    assert ok.stand_in and ok.verifier_model == STAND_IN_MODEL
    assert bad.reason == "replay stand-in: SPROUT judge score 0.7"
    assert c.spans[0].meta["stand_in"] is True
    assert c.spans[0].meta["live_verifier_model"] == "openai/gpt-4o-mini"
