"""Full pipeline with fakes: routing, escalation, abstain, T0, tools, telemetry shape."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from neuroroute.core.contracts import (
    Completion,
    Prompt,
    Response,
    Risk,
    RunMode,
    Status,
    Tier,
    ToolCall,
    ToolName,
    Usage,
)
from neuroroute.core.contracts.enums import RouterVersion
from neuroroute.core.errors import ProviderError, ReplayMiss
from neuroroute.pipeline.planner.planner import QueryPrefetchPlanner
from neuroroute.providers.models.fake import FakeModelClient
from neuroroute.runtime import Overrides, Runtime, build_runtime
from tests.pipeline_fakes import (
    ArgsPrefetch,
    Boom,
    FakeEmbedder,
    FakeTool,
    FixedOdds,
    FixedRisk,
    FixedTools,
    ListSink,
    ScriptedVerifier,
    settings,
)

GRAPH_NODES = {
    "input",
    "ingest",
    "modality",
    "ocr",
    "keyframes",
    "asr",
    "signals",
    "cache",
    "estimator",
    "planner",
    "small",
    "medium",
    "large",
    "vision_medium",
    "vision_large",
    "tools",
    "verifier",
    "confidence",
    "escalation",
    "response",
    "abstain",
}


# Router odds that pick T2 under the test knob (a=0.99, b=0.85).
T2_ODDS = (0.5, 0.9)


async def runtime(
    tmp: Path,
    *,
    passes: dict[str, bool],
    odds: tuple[float, float] = (0.995, 0.9),
    risk: Any = None,
    tools: dict[ToolName, float] | None = None,
    catalogue: dict[ToolName, Any] | None = None,
    models: Any = None,
    mode: RunMode = RunMode.LIVE,
    prefetch: Any = None,
    embedder: Any = None,
    tier: Any = None,
) -> tuple[Runtime, ListSink, ScriptedVerifier]:
    sink, ver = ListSink(), ScriptedVerifier(passes)
    rt = await build_runtime(
        mode,
        settings(tmp),
        overrides=Overrides(
            models=models or FakeModelClient(responder=lambda p: f"answer from {p.role}"),
            verifier=ver,
            tier_estimator=tier or FixedOdds(*odds),
            risk=risk or FixedRisk(),
            tool_predictor=FixedTools(tools),
            prefetch_planner=prefetch or QueryPrefetchPlanner(),  # hermetic: not the wired one
            embedder=embedder,
            tools=catalogue or {},
            vision_router=None,
            ingestor=None,
        ),
        sink=sink,
    )
    return rt, sink, ver


async def ask(rt: Runtime, text: str = "Explain lysosomes") -> tuple[Response, Any]:
    return await rt.run_with_trace(rt.new_request(text))


async def test_t1_pass(tmp_path: Path) -> None:
    rt, sink, ver = await runtime(tmp_path, passes={"small": True})
    resp, trace = await ask(rt)
    assert resp.tier_path == [Tier.T1] and resp.status is Status.OK
    assert resp.final_model == "meta-llama/llama-3.1-8b-instruct" and resp.final_tier is Tier.T1
    assert resp.text == "answer from small" and resp.confidence == 1.0
    assert resp.alert is None  # D-034: verified answers carry no alert
    assert ver.calls == ["small"]
    # telemetry: request record first, trace last, spans in between with graph ids
    assert sink.records[0].type == "request" and sink.records[-1].type == "trace"
    assert sink.records[0].version is RouterVersion.V1  # announced at the start (D-046)
    spans = sink.records[1:-1]
    assert {s.meta["node"] for s in spans} <= GRAPH_NODES
    nodes = [s.meta["node"] for s in spans]
    assert nodes[:4] == ["ingest", "signals", "cache", "estimator"]
    assert [n for n in nodes if n in ("planner", "small", "confidence", "escalation")] == [
        "planner",
        "small",
        "confidence",
        "escalation",
    ]
    assert all(isinstance(s.meta["from"], list) for s in spans)
    assert trace.response == resp and trace.config_sha == "test"


async def test_t1_to_t2_escalation_carries_forward(tmp_path: Path) -> None:
    rt, sink, ver = await runtime(tmp_path, passes={"small": False, "medium": True})
    fake: FakeModelClient = rt.orchestrator.s.models  # type: ignore[assignment]
    resp, trace = await ask(rt)
    assert resp.tier_path == [Tier.T1, Tier.T2] and resp.status is Status.OK
    assert resp.final_model == "openai/gpt-4o-mini" and resp.escalations == 1
    assert [a.draft.model for a in trace.attempts] == [
        "meta-llama/llama-3.1-8b-instruct",
        "openai/gpt-4o-mini",
    ]
    second = fake.calls[1].messages[0].content
    assert isinstance(second, str) and "answer from small" in second  # docs/04 property 2
    planners = [s for s in sink.records[1:-1] if s.meta["node"] == "planner"]
    assert planners[1].meta["from"] == ["escalation"] and planners[1].tier is Tier.T2


async def test_all_fail_returns_t3_answer_unverified(tmp_path: Path) -> None:
    # D-032: FAIL at T3 returns T3's answer flagged as unverified, not an abstention.
    rt, _, ver = await runtime(tmp_path, passes={})
    resp, trace = await ask(rt)
    assert resp.tier_path == [Tier.T1, Tier.T2, Tier.T3]
    assert resp.status is Status.UNVERIFIED and resp.confidence == 0.0
    assert resp.text == "answer from large" and resp.final_tier is Tier.T3
    assert len(resp.verifier_reasons) == 3 and trace.final_status is Status.UNVERIFIED
    # D-034: the answer is returned with an alert carrying the returned answer's FAIL reason.
    assert resp.alert is not None and resp.alert.startswith("⚠ Low confidence")
    assert "Reason: scripted bad for large." in resp.alert


async def test_high_risk_starts_at_t3(tmp_path: Path) -> None:
    rt, _, _ = await runtime(tmp_path, passes={"large": True}, risk=FixedRisk(Risk.HIGH))
    resp, trace = await ask(rt, "is 400mg ibuprofen safe with my BP meds")
    assert resp.tier_path == [Tier.T3] and trace.tier_choice.rule == 1


async def test_failed_estimator_components_route_up(tmp_path: Path) -> None:
    rt, _, _ = await runtime(tmp_path, passes={"large": True}, risk=Boom())
    resp, trace = await ask(rt)
    assert resp.tier_path == [Tier.T3] and resp.degraded
    assert any("risk failed" in r for r in trace.verdict.degraded_reasons)
    bad = [s for s in trace.spans if s.meta["node"] == "estimator" and not s.ok]
    assert bad and "risk down" in (bad[0].error or "")


async def test_greeting_is_t0_without_model_calls(tmp_path: Path) -> None:
    rt, _, ver = await runtime(tmp_path, passes={})
    resp, trace = await ask(rt, "Hi!")
    assert resp.tier_path == [Tier.T0] and resp.final_model == "t0:template"
    assert ver.calls == [] and not rt.orchestrator.s.models.calls  # type: ignore[attr-defined]
    assert trace.verdict is None and trace.gate is not None and trace.gate.intent == "greeting"


async def test_only_passed_answers_are_cached(tmp_path: Path) -> None:
    rt, _, _ = await runtime(tmp_path, passes={})
    await ask(rt, "q one")  # abstains -> not cached
    assert (await ask(rt, "q one"))[0].tier_path[0] is not Tier.T0
    rt2, _, _ = await runtime(tmp_path, passes={"small": True})
    await ask(rt2, "q two")
    resp, _ = await ask(rt2, "Q   two!")
    assert resp.tier_path == [Tier.T0] and resp.final_model == "t0:cache"
    assert (tmp_path / "runs/cache/answers-live.jsonl").exists()


async def test_tools_prefetched_in_parallel_and_offered_natively(tmp_path: Path) -> None:
    calc, clock = FakeTool(ToolName.CALCULATOR, "36"), FakeTool(ToolName.CLOCK, "noon")
    calls: list[Prompt] = []

    def responder(p: Prompt) -> Completion:
        calls.append(p)
        if len(calls) == 1:  # first turn asks for the clock reactively
            return Completion(
                text="",
                model=p.model,
                usage=Usage(),
                usd=0.0,
                finish_reason="tool_calls",
                tool_calls=[ToolCall(id="c1", name="clock", arguments="{}")],
            )
        return Completion(
            text="It is noon; 36.", model=p.model, usage=Usage(), usd=0.0, finish_reason="stop"
        )

    rt, _, _ = await runtime(
        tmp_path,
        passes={"medium": True},
        odds=T2_ODDS,  # D-026: tools no longer pick T2; the router does
        tools={ToolName.CALCULATOR: 0.9},
        catalogue={ToolName.CALCULATOR: calc, ToolName.CLOCK: clock},
        models=FakeModelClient(responder=responder),
        prefetch=ArgsPrefetch({ToolName.CALCULATOR: {"expression": "0.15*240"}}),
    )
    resp, trace = await ask(rt, "15% of 240 and the time")
    assert resp.tier_path == [Tier.T2] and resp.text == "It is noon; 36."
    assert calc.calls == [{"expression": "0.15*240"}] and clock.calls == [{}]
    first = calls[0]
    assert "36" in str(first.messages[0].content) and {t.name for t in first.tools} == {
        "calculator",
        "clock",
    }
    assert calls[1].tool_choice == "none"  # T2 allows one reactive round
    assert {r.tool for r in trace.attempts[0].draft.tool_results} == {
        ToolName.CALCULATOR,
        ToolName.CLOCK,
    }
    tool_spans = [s for s in trace.spans if s.meta["node"] == "tools"]
    assert {s.meta["phase"] for s in tool_spans} == {"prefetch", "reactive"}
    medium = [s for s in trace.spans if s.meta["node"] == "medium"]
    assert medium[0].meta["from"] == ["tools", "planner"]


async def test_no_tool_predicted_means_no_tools_offered(tmp_path: Path) -> None:
    # D-032: offer_only_when_predicted -> one model call, no tool round trip.
    calls: list[Prompt] = []

    def responder(p: Prompt) -> Completion:
        calls.append(p)
        return Completion(text="plain", model=p.model, usage=Usage(), usd=0.0, finish_reason="stop")

    rt, _, _ = await runtime(
        tmp_path,
        passes={"medium": True},
        odds=T2_ODDS,
        tools={},
        models=FakeModelClient(responder=responder),
    )
    resp, _ = await ask(rt, "explain tcp vs udp")
    assert resp.tier_path == [Tier.T2] and resp.text == "plain"
    assert len(calls) == 1 and not calls[0].tools


async def test_tool_failure_becomes_result_not_exception(tmp_path: Path) -> None:
    calc = FakeTool(ToolName.CALCULATOR, fail=True)
    rt, _, _ = await runtime(
        tmp_path,
        passes={"medium": True},
        odds=T2_ODDS,  # D-026: tools no longer pick T2; the router does
        tools={ToolName.CALCULATOR: 0.9},
        catalogue={ToolName.CALCULATOR: calc},
        prefetch=ArgsPrefetch({ToolName.CALCULATOR: {"expression": "0.15*240"}}),
    )
    resp, trace = await ask(rt)
    r = trace.attempts[0].draft.tool_results[0]
    assert resp.status is Status.OK and not r.ok and "exploded" in (r.error or "")


async def test_provider_failure_escalates(tmp_path: Path) -> None:
    def responder(p: Prompt) -> str | Exception:
        return ProviderError("t1 down", retryable=False) if p.role == "small" else "fine"

    rt, _, _ = await runtime(
        tmp_path,
        passes={"small": True, "medium": True},
        models=FakeModelClient(responder=responder),
    )
    resp, trace = await ask(rt)
    assert resp.tier_path == [Tier.T1, Tier.T2] and resp.status is Status.OK
    assert trace.attempts[0].draft.error and trace.attempts[0].confidence.hard_fails


async def test_no_answer_at_all_abstains_not_unverified(tmp_path: Path) -> None:
    # D-032: "unverified" returns an answer; when every generation failed there is none.
    def responder(p: Prompt) -> str | Exception:
        return ProviderError("down", retryable=False)

    rt, _, _ = await runtime(tmp_path, passes={}, models=FakeModelClient(responder=responder))
    resp, _ = await ask(rt)
    assert resp.tier_path == [Tier.T1, Tier.T2, Tier.T3]
    assert resp.status is Status.LOW_CONFIDENCE and resp.text == ""
    assert resp.alert is not None and resp.alert.startswith("⚠ No answer")  # D-034


async def test_replay_miss_writes_error_trace(tmp_path: Path) -> None:
    rt, sink, _ = await runtime(
        tmp_path, passes={}, models=FakeModelClient(default=ReplayMiss("no such prompt"))
    )
    with pytest.raises(ReplayMiss):
        await ask(rt)
    assert sink.records[-1].final_status is Status.ERROR and sink.records[-1].tier_path == []


async def test_concurrent_requests_do_not_mix(tmp_path: Path) -> None:
    rt, _, _ = await runtime(tmp_path, passes={"small": True})
    out = await asyncio.gather(*(ask(rt, f"question {i}") for i in range(20)))
    for resp, trace in out:
        assert {s.request_id for s in trace.spans} == {resp.request_id}


async def test_high_risk_answers_are_not_cached(tmp_path: Path) -> None:
    rt, _, _ = await runtime(tmp_path, passes={"large": True}, risk=FixedRisk(Risk.HIGH))
    await ask(rt, "is 400mg ibuprofen safe")
    resp, _ = await ask(rt, "is 400mg ibuprofen safe")
    assert resp.tier_path == [Tier.T3]  # not served from T0


async def test_risk_assessment_degradation_is_carried(tmp_path: Path) -> None:
    from neuroroute.core.contracts import RiskAssessment

    class DegradedRisk:
        async def assess(self, text: str, ctx: Any, embedding: Any = None) -> RiskAssessment:
            return RiskAssessment(
                value=Risk.NONE,
                confidence=0.2,
                degraded=True,
                degraded_reasons=["encoder failed; lexicon only"],
            )

    rt, _, _ = await runtime(tmp_path, passes={"small": True}, risk=DegradedRisk())
    resp, trace = await ask(rt)
    assert resp.degraded
    assert "risk degraded: encoder failed; lexicon only" in trace.verdict.degraded_reasons


async def test_replay_runs_local_tools_but_skips_web_search(tmp_path: Path) -> None:
    calc, web = FakeTool(ToolName.CALCULATOR, "36"), FakeTool(ToolName.WEB_SEARCH, "news")
    rt, _, _ = await runtime(
        tmp_path,
        passes={"medium": True},
        odds=T2_ODDS,  # D-026: tools no longer pick T2; the router does
        mode=RunMode.REPLAY,
        tools={ToolName.CALCULATOR: 0.9, ToolName.WEB_SEARCH: 0.8},
        catalogue={ToolName.CALCULATOR: calc, ToolName.WEB_SEARCH: web},
        prefetch=ArgsPrefetch(
            {ToolName.CALCULATOR: {"expression": "0.15*240"}, ToolName.WEB_SEARCH: {"query": "q"}}
        ),
    )
    resp, trace = await ask(rt, "15% of 240")
    assert calc.calls and not web.calls
    spans = {s.meta["tool"]: s for s in trace.spans if s.meta["node"] == "tools"}
    assert spans["calculator"].meta["replay_answer_ignores_tool"] is True
    assert "skipped" in spans["web_search"].meta
    assert [r.tool for r in trace.attempts[0].draft.tool_results] == [ToolName.CALCULATOR]


async def test_default_prefetch_gives_search_tools_the_raw_query(tmp_path: Path) -> None:
    calc, docs = FakeTool(ToolName.CALCULATOR, "36"), FakeTool(ToolName.DOC_SEARCH, "doc")
    rt, _, _ = await runtime(
        tmp_path,
        passes={"medium": True},
        odds=T2_ODDS,  # D-026: tools no longer pick T2; the router does
        tools={ToolName.CALCULATOR: 0.9, ToolName.DOC_SEARCH: 0.9},
        catalogue={ToolName.CALCULATOR: calc, ToolName.DOC_SEARCH: docs},
    )
    _, trace = await ask(rt, "policy on 15% of 240")
    assert docs.calls == [{"query": "policy on 15% of 240"}]
    assert calc.calls == []  # no argument builder wired -> calculator is not prefetched
    planner = next(s for s in trace.spans if s.meta["node"] == "planner")
    assert planner.meta["prefetch"] == ["doc_search"]


async def test_query_is_embedded_once_and_shared(tmp_path: Path) -> None:
    emb, risk, odds = FakeEmbedder(), FixedRisk(), FixedOdds(0.995, 0.9)
    rt, _, _ = await runtime(tmp_path, passes={"small": True}, embedder=emb, risk=risk, tier=odds)
    resp, trace = await ask(rt, "  Explain lysosomes  ")
    assert emb.calls == 1 and resp.tier_path == [Tier.T1]
    assert risk.embedding is odds.embedding and risk.embedding is not None
    assert risk.embedding.text == "Explain lysosomes"
    embed_span = next(s for s in trace.spans if s.name == "embed")
    assert embed_span.meta["node"] == "estimator" and embed_span.meta["result"]["dim"] == 4


async def test_embed_failure_degrades_and_passes_none(tmp_path: Path) -> None:
    risk = FixedRisk()
    rt, _, _ = await runtime(tmp_path, passes={"small": True}, embedder=Boom(), risk=risk)
    _, trace = await ask(rt)
    assert risk.embedding is None and trace.verdict is not None
    assert any("embed failed" in r for r in trace.verdict.degraded_reasons)


async def test_wired_prefetch_planner_builds_calculator_arguments(tmp_path: Path) -> None:
    """Agent 2's argument builder behind Agent 1's PrefetchPlanner (merge adapter)."""
    from neuroroute.pipeline.planner.prefetch import ArgumentPrefetchPlanner, PrefetchConfig

    st = settings(tmp_path)
    planner = ArgumentPrefetchPlanner(PrefetchConfig.from_yaml(st.paths.config("tools.yaml")))
    calc, docs = FakeTool(ToolName.CALCULATOR, "36"), FakeTool(ToolName.DOC_SEARCH, "doc")
    rt, _, _ = await runtime(
        tmp_path,
        passes={"medium": True},
        tools={ToolName.CALCULATOR: 0.9, ToolName.DOC_SEARCH: 0.9},
        catalogue={ToolName.CALCULATOR: calc, ToolName.DOC_SEARCH: docs},
        prefetch=planner,
    )
    await ask(rt, "policy on 15% of 240")
    assert docs.calls == [{"query": "policy on 15% of 240"}]
    assert calc.calls == [{"expression": "15% of 240"}]


# ---------------------------------------------------------------- merge: one span per stage


class _SpanRisk:
    """A RiskAssessor that opens its own span, like Agent 2's detector."""

    emits_span = True

    async def assess(self, text: str, ctx: Any, embedding: Any = None) -> Any:
        from neuroroute.core.contracts import Graded, Risk, SpanKind

        async with ctx.span(SpanKind.ESTIMATOR, "risk", meta={"node": "estimator", "x": 1}):
            return Graded[Risk](value=Risk.LOW, confidence=0.8)


async def test_signals_wired_recorded_in_trace_and_never_routes(tmp_path: Path) -> None:
    """User decision 2026-12-05: SignalExtractor on every request, Trace.signals, one span,
    no influence on routing."""
    rt, _, _ = await runtime(tmp_path, passes={"small": True})
    assert rt.orchestrator.s.signals is not None  # wired from runtime.yaml
    resp, trace = await ask(rt, "what is 2 + 2 today?")
    sig_spans = [s for s in trace.spans if s.meta["node"] == "signals"]
    assert len(sig_spans) == 1
    m = sig_spans[0].meta
    assert m["from"] == ["ingest"] and {"language", "length_band", "flags"} <= set(m)
    assert "arithmetic" in m["flags"] and "temporal" in m["flags"]
    assert trace.signals is not None and trace.signals.has_arithmetic
    rt2, _, _ = await runtime(tmp_path / "b", passes={"small": True})
    rt2.orchestrator.s = replace(rt2.orchestrator.s, signals=None)
    resp2, trace2 = await ask(rt2, "what is 2 + 2 today?")
    assert trace2.signals is None
    assert resp2.tier_path == resp.tier_path and trace2.tier_choice == trace.tier_choice
    assert len([s for s in trace2.spans if s.meta["node"] == "signals"]) == 1


async def test_component_with_own_span_gets_no_wrapper(tmp_path: Path) -> None:
    rt, _, _ = await runtime(tmp_path, passes={"small": True}, risk=_SpanRisk())
    _, trace = await ask(rt)
    risk = [s for s in trace.spans if s.name == "risk"]
    assert len(risk) == 1 and risk[0].meta["x"] == 1 and risk[0].meta["from"] == ["cache"]
    assert len([s for s in trace.spans if s.meta["node"] == "ingest"]) == 1


async def test_ingestor_span_is_the_only_ingest_span(tmp_path: Path) -> None:
    from neuroroute.core.contracts import SpanKind
    from neuroroute.core.contracts.ingest import ExtractedText, IngestResult
    from neuroroute.core.contracts.request import Attachment

    class Ingest:
        async def ingest(self, request: Any, ctx: Any) -> IngestResult:
            async with ctx.span(SpanKind.INGEST, "ingest", node="ingest", from_=["input"]):
                pass
            return IngestResult(
                texts=[ExtractedText(source="ocr", label="attachment 1", text="TOTAL 5")],
                last_node="ocr",
            )

    rt, _, _ = await runtime(tmp_path, passes={"small": True})
    rt.orchestrator.s = replace(rt.orchestrator.s, ingestor=Ingest())
    from neuroroute.core.contracts.enums import Modality

    att = Attachment(modality=Modality.IMAGE, data_b64="AAAA", mime="image/png")
    _, trace = await rt.run_with_trace(rt.new_request("total?", [att]))
    ingest = [s for s in trace.spans if s.meta["node"] == "ingest"]
    assert len(ingest) == 1 and ingest[0].meta["from"] == ["input"]
    (sig,) = [s for s in trace.spans if s.meta["node"] == "signals"]
    assert sig.meta["from"] == ["ocr"]
