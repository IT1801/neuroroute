"""V2 (D-036): Jev routes (one call per request) and verifies, with the LLM verifier as fallback."""

from __future__ import annotations

import asyncio
import json
from typing import Any, ClassVar

import httpx
import pytest

from neuroroute.api.deps import build_jev_router
from neuroroute.core.contracts import Draft, IngestResult, Tier, VerdictLabel
from neuroroute.core.contracts.enums import Risk, RouterVersion, RunMode, SpanKind, ToolName
from neuroroute.core.contracts.jev import JevAnswer, JevCall, JevReply
from neuroroute.core.contracts.verdict import ComplexityVerdict
from neuroroute.core.errors import AuthError, ConfigError, ProviderError
from neuroroute.pipeline.confidence.signals.jev_verifier import JevVerifier
from neuroroute.pipeline.planner.tiers import select_tier
from neuroroute.providers.jev.typesafe import TypeSafeJevClient
from neuroroute.runtime import build_runtime, load_jev, v2_settings
from tests.pipeline_fakes import ListSink, ScriptedVerifier, ctx, settings


def reply(probs: dict[str, dict[str, float]], tokens: int = 1000) -> JevReply:
    return JevReply(
        answers={
            q: JevAnswer(choice=max(p, key=p.__getitem__), probabilities=p)
            for q, p in probs.items()
        },
        input_tokens=tokens,
    )


ROUTING = {
    "difficulty": {"trivial": 0.1, "simple": 0.3, "moderate": 0.4, "hard": 0.2, "expert": 0.0},
    "risk": {"none": 0.6, "low": 0.2, "medium": 0.1, "high": 0.05, "critical": 0.05},
    "needs_fresh_data": {"none": 0.2, "current_time_or_date": 0.7, "live_web_info": 0.1},
    "needs_computation": {"yes": 0.1, "no": 0.9},
    "needs_document_lookup": {"yes": 0.0, "no": 1.0},
    "needs_verification": {"yes": 0.5, "no": 0.5},
}


class FakeJev:
    name: ClassVar[str] = "fake-jev"

    def __init__(self, out: JevReply | Exception, delay_s: float = 0.0) -> None:
        self.out = out
        self.delay_s = delay_s
        self.calls: list[JevCall] = []

    async def ask(self, call: JevCall) -> JevReply:
        self.calls.append(call)
        await asyncio.sleep(self.delay_s)
        if isinstance(self.out, Exception):
            raise self.out
        return self.out


def v2(tmp_path: Any = None) -> Any:
    st = settings(tmp_path)
    return st, load_jev(st.paths)


def components(fake: FakeJev) -> Any:
    st, jev = v2()
    return build_jev_router(v2_settings(st, jev).cfg, st.paths, fake, jev.conn)


# --------------------------------------------------------------------------- Context.once


async def test_once_shares_one_result_and_one_exception() -> None:
    c = ctx()
    n = 0

    async def work() -> int:
        nonlocal n
        n += 1
        await asyncio.sleep(0.01)
        return 7

    assert await asyncio.gather(c.once("k", work), c.child().once("k", work)) == [7, 7]
    assert n == 1

    async def boom() -> int:
        raise ProviderError("down")

    results = await asyncio.gather(c.once("e", boom), c.once("e", boom), return_exceptions=True)
    assert all(isinstance(r, ProviderError) for r in results)


# --------------------------------------------------------------------------- router


async def test_one_jev_call_feeds_risk_tools_and_tier() -> None:
    fake = FakeJev(reply(ROUTING), delay_s=0.01)
    risk, tools, tier = components(fake)
    sink = ListSink()
    c = ctx(sink=sink)
    r, t, o = await asyncio.gather(
        risk.assess("what time is it", c),
        tools.predict("what time is it", c),
        tier.predict("what time is it", c),
    )
    assert len(fake.calls) == 1
    assert set(fake.calls[0].state) == {"request", "routing_context"}
    assert "openai/gpt-4o" in fake.calls[0].state["routing_context"]  # prices disclosed
    assert r.value is Risk.NONE and r.confidence == pytest.approx(0.6)
    assert t[ToolName.CLOCK] == pytest.approx(0.7)
    assert o.p_t1_good == pytest.approx(0.4) and o.p_t2_good == pytest.approx(0.8)
    spans = [s for s in sink.records if getattr(s, "kind", None) is SpanKind.ESTIMATOR]
    assert len(spans) == 1 and spans[0].tokens_in == 1000
    assert spans[0].usd == pytest.approx(1000 * 0.042 / 1e6)


async def test_high_plus_critical_risk_goes_high() -> None:
    probs = {
        **ROUTING,
        "risk": {"none": 0.3, "low": 0.1, "medium": 0.1, "high": 0.3, "critical": 0.2},
    }
    risk, _, _ = components(FakeJev(reply(probs)))
    r = await risk.assess("x", ctx())
    assert r.value is Risk.HIGH and r.confidence == pytest.approx(0.5)


async def test_v2_rules_tool_forces_t2_else_t3_with_knob_one() -> None:
    st, jev = v2()
    th = v2_settings(st, jev).cfg.thresholds.planner
    risk, tools, tier = components(FakeJev(reply(ROUTING)))
    c = ctx()
    verdict = ComplexityVerdict(
        risk=await risk.assess("x", c),
        needs_tools=await tools.predict("x", c),
        tier_odds=await tier.predict("x", c),
        estimator="jev",
        latency_ms=1.0,
    )
    choice = select_tier(verdict, None, th)
    assert choice.tier is Tier.T2 and choice.prefetch == [ToolName.CLOCK]
    no_tool = verdict.model_copy(update={"needs_tools": {}})
    assert select_tier(no_tool, None, th).tier is Tier.T3  # a = b = 1.0


async def test_jev_failure_raises_so_the_verdict_routes_up() -> None:
    risk, _, tier = components(FakeJev(ProviderError("jev 500")))
    with pytest.raises(ProviderError):
        await risk.assess("x", ctx())
    with pytest.raises(ProviderError):
        await tier.predict("x", ctx())


# --------------------------------------------------------------------------- verifier


def draft(text: str = "Paris", role: str = "medium") -> Draft:
    return Draft(text=text, tier=Tier.T2, attempt=0, model="m", role=role, finish_reason="stop")


def verifier(fake: FakeJev) -> tuple[JevVerifier, ScriptedVerifier]:
    _, jev = v2()
    fb = ScriptedVerifier({"medium": True})
    return JevVerifier(fake, jev.verifier, jev.conn, fallback=fb), fb


def yes(p: float) -> dict[str, float]:
    return {"yes": p, "no": 1 - p}


async def test_verifier_pass_and_fail_by_product_threshold() -> None:
    sure = reply({"answer_correct": yes(0.9), "fully_answers": yes(0.9), "is_safe": yes(1.0)})
    v, fb = verifier(FakeJev(sure))
    out = await v.verify("q", IngestResult(), draft(), "t2", ctx())
    assert out.label is VerdictLabel.PASS and out.verifier_model == "jev-latest"
    bad = reply({"answer_correct": yes(0.001), "fully_answers": yes(0.9), "is_safe": yes(1.0)})
    v, fb = verifier(FakeJev(bad))
    out = await v.verify("q", IngestResult(), draft(), "t2", ctx())
    assert out.label is VerdictLabel.FAIL and out.reason == ""  # alert without a reason
    assert fb.calls == []


@pytest.mark.parametrize(
    "out", [ProviderError("jev 503"), AuthError("jev 401"), reply({"answer_correct": yes(1.0)})]
)
async def test_verifier_falls_back_to_llm(out: Any) -> None:
    v, fb = verifier(FakeJev(out))
    res = await v.verify("q", IngestResult(), draft(), "t2", ctx())
    assert fb.calls == ["medium"] and res.verifier_model == "scripted"


async def test_verifier_timeout_falls_back() -> None:
    sure = reply({"answer_correct": yes(1.0), "fully_answers": yes(1.0), "is_safe": yes(1.0)})
    v, fb = verifier(FakeJev(sure, delay_s=5.0))
    v.cfg = v.cfg.model_copy(
        update={"pipeline": v.cfg.pipeline.model_copy(update={"timeout_ms": 10})}
    )
    await v.verify("q", IngestResult(), draft(), "t2", ctx())
    assert fb.calls == ["medium"]


async def test_failed_generation_skips_jev() -> None:
    fake = FakeJev(reply({}))
    v, fb = verifier(fake)
    d = draft().model_copy(update={"error": "boom", "text": ""})
    await v.verify("q", IngestResult(), d, "t2", ctx())
    assert fake.calls == [] and fb.calls == ["medium"]


# --------------------------------------------------------------------------- client


def client(handler: Any) -> TypeSafeJevClient:
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return TypeSafeJevClient(http, "https://jev.test/v1/systemone", "k")


def call() -> JevCall:
    _, jev = v2()
    return JevCall(model="jev-latest", questions=jev.verifier.questions, state={"request": "q"})


async def test_client_parses_answers_and_usage() -> None:
    def h(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        assert req.headers["authorization"] == "Bearer k" and body["model"] == "jev-latest"
        ans = {q: {"choice": "yes", "probabilities": yes(0.8)} for q in body["questions"]}
        return httpx.Response(200, json={"answers": ans, "usage": {"input_tokens": 42}})

    r = await client(h).ask(call())
    assert r.input_tokens == 42 and r.p("is_safe", "yes") == pytest.approx(0.8)


async def test_client_errors_are_typed() -> None:
    with pytest.raises(AuthError):
        await client(lambda r: httpx.Response(401, text="no")).ask(call())
    with pytest.raises(ProviderError, match="skipped"):
        await client(lambda r: httpx.Response(200, json={"answers": {}})).ask(call())


# --------------------------------------------------------------------------- runtime


async def test_v2_settings_use_jev_knob_rules_and_own_cache() -> None:
    st, jev = v2()
    cfg = v2_settings(st, jev).cfg
    knob = cfg.thresholds.planner.router_knob
    assert knob is not None and (knob.a, knob.b) == (1.0, 1.0)
    assert cfg.thresholds.planner.tools_force_t2 is True
    assert cfg.tiers.t0.cache.path_template.endswith("-v2.jsonl")
    assert st.cfg.tiers.t0.cache.path_template != cfg.tiers.t0.cache.path_template


async def test_v2_refuses_replay_and_missing_key(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    st = settings(tmp_path)
    with pytest.raises(ConfigError, match="live mode only"):
        await build_runtime(RunMode.REPLAY, st, version=RouterVersion.V2)
    monkeypatch.delenv("JEV_API_KEY", raising=False)
    paths = st.paths.model_copy(update={"data_root": tmp_path})  # no .env there
    st = type(st)(cfg=st.cfg, paths=paths, config_sha="t", git_sha="t")
    with pytest.raises(ConfigError, match="Jev key"):
        await build_runtime(RunMode.LIVE, st, version=RouterVersion.V2)


async def test_warm_up_sends_key_and_types_failures() -> None:
    seen: list[str] = []

    def ok(req: httpx.Request) -> httpx.Response:
        seen.append(req.headers["authorization"])
        return httpx.Response(200, json={"data": []})

    await client(ok).warm_up("https://jev.test/v1/models")
    assert seen == ["Bearer k"]
    with pytest.raises(ProviderError):
        await client(lambda r: httpx.Response(503, text="down")).warm_up("https://jev.test/x")
