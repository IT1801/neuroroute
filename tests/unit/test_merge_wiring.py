"""Merge adapters and composition-root wiring (Agents 1-4 brought together)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import pytest
from pydantic import BaseModel

from neuroroute.api import deps
from neuroroute.core.config import CacheConfig
from neuroroute.core.contracts.enums import Modality, Risk, RunMode, SpanKind, ToolName
from neuroroute.core.contracts.request import Request
from neuroroute.core.encoder import SharedResources
from neuroroute.pipeline.executor.nodes.tool import run_tool
from neuroroute.pipeline.ingest.adapter import to_core_result
from neuroroute.pipeline.ingest.base import (
    AsrSignal,
    ExtractedText,
    IngestResult,
    MediaFailure,
    PreparedImage,
    Route,
)
from neuroroute.pipeline.ingest.config import load_ingest_config
from neuroroute.pipeline.signals.cache import AnswerCache, CacheEntry, ReflexProbe, ReflexT0Probe
from neuroroute.pipeline.signals.extract import SignalExtractor, SignalsConfig
from neuroroute.pipeline.signals.lexicon import Lexicon, LexiconConfig
from neuroroute.providers.tools.base import BaseTool, ToolSettings
from neuroroute.runtime import bench_pipeline, no_escalation, without_answer_cache
from tests.pipeline_fakes import ctx, ctx_for, settings

CONFIG = Path(__file__).resolve().parents[2] / "config" / "base"


# ---------------------------------------------------------------- ingest adapter (Q-A1-6)


def test_ingest_adapter_maps_agent3_result_to_core_contract() -> None:
    icfg = load_ingest_config(CONFIG / "modality.yaml")
    img = PreparedImage(
        data_url="data:image/jpeg;base64,AAAA",
        mime="image/jpeg",
        width=4,
        height=4,
        n_bytes=3,
        source="keyframe",
        attachment_index=1,
        timestamp_s=2.0,
    )
    asr = AsrSignal(
        attachment_index=1, source="video", language="en", language_prob=0.9, duration_s=4,
        speech_s=3, word_count=5, mean_no_speech_prob=0.1, confidence=0.8, has_speech=True,
        model_load_ms=0, ms=1,
    )  # fmt: skip
    r = IngestResult(
        route=Route.VISION,
        modality=frozenset({Modality.TEXT, Modality.IMAGE}),
        extracted=[
            ExtractedText(attachment_index=0, source="ocr", text="TOTAL 12.50"),
            ExtractedText(attachment_index=1, source="video", text="hello there"),
        ],
        failures=[
            MediaFailure(
                attachment_index=2,
                source="link",
                url="http://x/y.png",
                reason_key="fetch",
                error="FetchError: 404",
            )  # fmt: skip
        ],
        images=[img],
        asr=[asr],
        ms=1.0,
    )
    core = to_core_result(r, icfg)
    assert [(t.source, t.label, t.text) for t in core.texts[:2]] == [
        ("ocr", "attachment 1", "TOTAL 12.50"),
        ("asr", "attachment 2", "hello there"),
    ]
    note = core.texts[2]
    assert note.source == "other" and "Attachment 3" in note.text
    assert core.is_vision and core.images[0].source == "keyframe"
    assert core.images[0].label == "attachment 2 at 2.0s"
    assert core.last_node == "asr"


# ---------------------------------------------------------------- T0 adapter (Q-A2-15)


async def test_signal_extractor_uses_agent1_t0_probe(tmp_path: Path) -> None:
    c = settings(tmp_path).cfg
    cache = AnswerCache(tmp_path / "answers.jsonl")
    probe = ReflexProbe(c.tiers.t0, cache, c.thresholds.planner.risk_to_t3)
    await cache.store(
        CacheEntry(
            key=probe.key("What is 2+2?"),
            query="What is 2+2?",
            answer="4",
            tier_path=["T1"],
            verifier_model="v",
            verifier_reason="ok",
            mode="live",
            risk="low",
            request_id="r",
            created_at=0.0,
        )  # fmt: skip
    )
    ext = SignalExtractor(
        Lexicon(LexiconConfig.from_yaml(CONFIG / "lexicon.yaml")),
        SignalsConfig.from_yaml(CONFIG / "lexicon.yaml"),
        t0=ReflexT0Probe(probe),
    )
    sig = await ext.extract(Request(id="r", text="  what is 2+2 ", received_at=0.0), ctx())
    assert sig.cache_key == probe.key("What is 2+2?") and sig.cache_hit
    hello = await ext.extract(Request(id="r", text="Hello!", received_at=0.0), ctx())
    assert hello.template_match is not None and hello.template_match.value == "greeting"
    assert not hello.cache_hit


# ---------------------------------------------------------------- wiring factories


def test_detectors_without_shared_encoder_are_rules_only_and_floor_risk(
    tmp_path: Path,
) -> None:
    st = settings(tmp_path)
    risk = deps.build_risk_assessor(st.cfg, st.paths, shared=SharedResources())
    tools = deps.build_tool_predictor(st.cfg, st.paths, shared=SharedResources())

    async def go() -> None:
        c = ctx()
        a = await risk.assess("what is the capital of France", c)
        assert a.degraded and a.value is Risk.MEDIUM  # floored, never LOW when degraded
        assert "no shared text encoder" in a.degraded_reasons[0]
        p = await tools.predict_detailed("what is 2 + 2", c)
        assert p.degraded and p.probabilities[ToolName.CALCULATOR] > 0.5

    import asyncio

    asyncio.run(go())


def test_other_factories_build(tmp_path: Path) -> None:
    st = settings(tmp_path)
    reg = deps.build_tool_registry(st.cfg, st.paths)
    assert set(reg) == {
        ToolName.CALCULATOR, ToolName.CLOCK, ToolName.DOC_SEARCH, ToolName.WEB_SEARCH
    }  # fmt: skip
    for t in reg.values():
        assert t.schema["description"] and "parameters" in t.schema
    planner = deps.build_prefetch_planner(st.cfg, st.paths)
    assert planner.plan_prefetch("15% of 240", [ToolName.CALCULATOR]) == {
        ToolName.CALCULATOR: {"expression": "15% of 240"}
    }
    assert deps.build_vision_router(st.cfg, st.paths) is not None
    assert deps.build_ingestor(st.cfg, st.paths) is not None


def test_runtime_yaml_wires_every_agent_component() -> None:
    w = settings().cfg.runtime.wiring
    assert None not in (
        w.tier_estimator, w.risk_assessor, w.tool_predictor, w.prefetch_planner,
        w.tool_registry, w.vision_router, w.ingestor,
    )  # fmt: skip


# ---------------------------------------------------------------- tool billing


class _PaidArgs(BaseModel):
    x: int


class _PaidTool(BaseTool):
    name: ClassVar[ToolName] = ToolName.WEB_SEARCH
    schema: ClassVar[dict[str, Any]] = {"name": "web_search", "description": "d", "parameters": {}}
    args_model: ClassVar[type[BaseModel]] = _PaidArgs

    async def _execute(self, args: Any, ctx: Any) -> Any:
        return args.x


async def test_tool_call_has_one_span_with_edge_and_cost_billed_once() -> None:
    tool = _PaidTool(ToolSettings(enabled=True, timeout_ms=1000, cost_usd=0.01, prefetch_safe=True))
    c = ctx_for(Request(id="r", text="", received_at=0.0), mode=RunMode.LIVE)
    res = await run_tool(tool, {"x": 3}, c, from_=["planner"], phase="prefetch")
    assert res is not None and res.ok and res.value == 3
    (sp,) = [s for s in c.spans if s.kind is SpanKind.TOOL]  # the tool's own span only
    assert sp.meta["node"] == "tools" and sp.meta["from"] == ["planner"]
    assert sp.meta["phase"] == "prefetch" and "args_sha" in sp.meta
    assert sp.usd == pytest.approx(0.01)
    assert c.budget.spent_usd == pytest.approx(0.01)


async def test_replay_skipped_tool_still_has_one_span() -> None:
    tool = _PaidTool(ToolSettings(enabled=True, timeout_ms=1000, cost_usd=0.01, prefetch_safe=True))
    c = ctx_for(Request(id="r", text="", received_at=0.0), mode=RunMode.REPLAY)
    assert await run_tool(tool, {"x": 3}, c, from_=["planner"], phase="prefetch") is None
    (sp,) = c.spans
    assert sp.meta["skipped"] and sp.usd == 0.0


# ---------------------------------------------------------------- benchmark seam


def test_bench_overrides_are_config_level() -> None:
    st = settings()
    ne = no_escalation(st)
    assert all(t.max_escalations == 0 for t in ne.cfg.tiers.tiers.values())
    assert ne.config_sha != st.config_sha
    nc = without_answer_cache(st)
    assert isinstance(nc.cfg.tiers.t0.cache, CacheConfig) and not nc.cfg.tiers.t0.cache.enabled
    assert nc.cfg.tiers.t0.templates == st.cfg.tiers.t0.templates


def test_bench_pipeline_binding_shapes(tmp_path: Path) -> None:
    b = bench_pipeline("replay", False, tmp_path)
    assert b.sink.path == tmp_path / "spans.jsonl"  # type: ignore[attr-defined]  # never live
    assert b.mode is RunMode.REPLAY
    assert all(t.max_escalations == 0 for t in b.settings.cfg.tiers.tiers.values())

    class Item:
        id = "sprout-key"
        prompt = "What is 2+2?"

    req = b.make_request(Item())
    assert req.text == "What is 2+2?"
    c = b.make_context(req)
    assert c.request is req and c.mode is RunMode.REPLAY
    assert bench_pipeline("live", True).settings.cfg.tiers.tier  # escalation kept
