"""Budget, Context spans, ids, retry, plan invariants, contracts serialisation."""

from __future__ import annotations

import json

import pytest

from neuroroute.core.budget import budget_for, escalate_budget
from neuroroute.core.clock import ManualClock
from neuroroute.core.config import RetryConfig
from neuroroute.core.contracts import (
    CostEstimate,
    ExecutionPlan,
    LatencySource,
    PlanNode,
    Span,
    SpanKind,
    Tier,
)
from neuroroute.core.errors import ProviderError
from neuroroute.core.ids import request_id, ulid
from neuroroute.core.resilience.retry import with_retry
from tests.pipeline_fakes import ListSink, cfg, ctx

C = cfg()


def test_budget_is_cumulative_not_summed() -> None:
    b = budget_for(Tier.T1, C.tiers)
    escalate_budget(b, Tier.T2, C.tiers)
    escalate_budget(b, Tier.T3, C.tiers)
    assert b.max_usd == C.tiers.tier(Tier.T3).budget.max_usd


def test_budget_allows_and_latency_enforcement() -> None:
    b = budget_for(Tier.T1, C.tiers)
    assert b.allows(CostEstimate(usd=0.0, ms=1e9))  # latency not enforced by default
    b.enforce_latency = True
    assert not b.allows(CostEstimate(usd=0.0, ms=1e9))
    assert not b.allows(CostEstimate(usd=b.max_usd + 1))


async def test_span_records_duration_budget_and_sink() -> None:
    clock, sink = ManualClock(), ListSink()
    c = ctx(clock=clock, sink=sink)
    async with c.span(SpanKind.MODEL, "m", node="small", from_=["planner"]) as s:
        clock.advance(25)
        s.usd = 0.5
        s.tokens_in, s.tokens_out = 3, 4
    assert c.spans[0].duration_ms == 25
    assert c.spans[0].meta["node"] == "small" and c.spans[0].meta["from"] == ["planner"]
    assert c.spans[0].meta["latency_source"] == LatencySource.MEASURED.value
    assert c.budget.spent_usd == 0.5 and c.budget.spent_tokens == 7
    assert sink.records == c.spans


async def test_span_failure_marks_not_ok_and_reraises() -> None:
    c = ctx()
    with pytest.raises(ValueError, match="x"):
        async with c.span(SpanKind.TOOL, "t", node="tools", from_=[]):
            raise ValueError("x")
    assert not c.spans[0].ok and "ValueError" in (c.spans[0].error or "")


async def test_estimated_latency_is_marked() -> None:
    clock = ManualClock()
    c = ctx(clock=clock)
    async with c.span(SpanKind.MODEL, "m", node="small", from_=[]) as s:
        clock.advance(2)
        c.set_estimated_latency(s, 900.0)
    sp = c.spans[0]
    assert sp.duration_ms == 900.0
    assert sp.meta["latency_source"] == "estimated" and sp.meta["measured_ms"] == 2
    assert c.estimated_extra_ms == 898.0


async def test_span_accepts_agent3_call_shape() -> None:
    c = ctx()
    async with c.span(SpanKind.MODALITY, "ocr", tier=None, meta={"node": "ocr"}):
        pass
    assert c.spans[0].meta["node"] == "ocr"


def test_span_serialises_tier_as_name() -> None:
    s = Span(span_id="s", request_id="r", kind=SpanKind.MODEL, name="m", tier=Tier.T2, started_at=0)
    assert json.loads(s.model_dump_json())["tier"] == "T2"
    assert Span.model_validate_json(s.model_dump_json()).tier is Tier.T2


def test_ulid_shape_and_order() -> None:
    a, b = ulid(1), ulid(2)
    assert len(a) == 26 and a < b
    assert request_id().startswith("r_")


async def test_retry_bounded() -> None:
    calls = []

    async def fn(i: int) -> int:
        calls.append(i)
        raise ProviderError("down")

    with pytest.raises(ProviderError):
        await with_retry(fn, RetryConfig(max_retries=2, base_backoff_ms=0, max_backoff_ms=0))
    assert calls == [0, 1, 2]


async def test_retry_skips_non_retryable() -> None:
    calls = []

    async def fn(i: int) -> int:
        calls.append(i)
        raise ProviderError("bad request", retryable=False)

    with pytest.raises(ProviderError):
        await with_retry(fn, RetryConfig(max_retries=2, base_backoff_ms=0, max_backoff_ms=0))
    assert calls == [0]


def _node(i: str, deps: list[str]) -> PlanNode:
    return PlanNode(
        id=i,
        kind=SpanKind.MODEL,
        name=i,
        graph_node=i,
        depends_on=deps,
        timeout_ms=1,
        est_usd=1,
        est_ms=10,
    )


def test_plan_rejects_cycles_and_missing_nodes() -> None:
    with pytest.raises(ValueError, match="cycle"):
        ExecutionPlan(
            tier=Tier.T1,
            nodes=[_node("a", ["b"]), _node("b", ["a"])],
            output_node="a",
            rationale="",
        )
    with pytest.raises(ValueError, match="output_node"):
        ExecutionPlan(tier=Tier.T1, nodes=[_node("a", [])], output_node="z", rationale="")


def test_plan_critical_path_estimate() -> None:
    p = ExecutionPlan(
        tier=Tier.T2,
        nodes=[_node("t1", []), _node("t2", []), _node("g", ["t1", "t2"]), _node("v", ["g"])],
        output_node="g",
        rationale="",
    )
    est = p.estimate()
    assert est.usd == 4 and est.ms == 30  # parallel tools count once
