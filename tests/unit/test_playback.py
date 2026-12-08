"""Replay playback of the recorded pilot runs (D-047)."""

from __future__ import annotations

from pathlib import Path
from statistics import mean

import pytest

from neuroroute.api.playback import ReplaySet, play, restamp
from neuroroute.core.clock import ManualClock
from neuroroute.core.contracts.enums import RouterVersion, RunMode
from neuroroute.core.contracts.trace import RequestStart, Span, Trace
from neuroroute.core.errors import ReplayMiss
from neuroroute.runtime import build_runtime

SET = Path(__file__).resolve().parents[2] / "deploy/replay/pilot40.jsonl.gz"


@pytest.fixture(scope="module")
def replay_set() -> ReplaySet:
    return ReplaySet.load(SET)


def test_set_is_the_benchmarked_pilot(replay_set: ReplaySet) -> None:
    """The committed set reproduces the README's pilot quality (V1 0.888, V2 strict 0.823)."""
    by = {v: [r for r in replay_set.recordings if r.version is v] for v in RouterVersion}
    assert {v: len(rs) for v, rs in by.items()} == {RouterVersion.V1: 40, RouterVersion.V2: 40}
    assert mean(r.grade.score for r in by[RouterVersion.V1]) == pytest.approx(0.888, abs=5e-4)
    assert mean(r.grade.score for r in by[RouterVersion.V2]) == pytest.approx(0.8235, abs=5e-4)
    assert all(r.trace.version is r.version for r in replay_set.recordings)
    assert len(replay_set.prompts()) == 40


def test_match_ignores_whitespace_and_needs_the_version(replay_set: ReplaySet) -> None:
    rec = replay_set.recordings[0]
    flat = " ".join(rec.start.text.split())
    assert replay_set.find(rec.version, f"  {flat}\n") is rec
    assert replay_set.find(rec.version, flat + " extra") is None


def test_restamp_moves_ids_and_time_but_keeps_the_numbers(replay_set: ReplaySet) -> None:
    rec = next(r for r in replay_set.recordings if r.trace.response.escalations > 0)
    start, trace = restamp(rec, "r_new", 1_000_000.0)
    assert start.request_id == trace.request_id == trace.response.request_id == "r_new"
    assert start.mode is trace.mode is trace.response.mode is RunMode.REPLAY
    assert start.started_at == 1_000_000.0
    shift = 1_000_000.0 - rec.start.started_at
    old_ids = {s.span_id for s in rec.trace.spans}
    new_ids = {s.span_id for s in trace.spans}
    assert not old_ids & new_ids
    for old, new in zip(rec.trace.spans, trace.spans, strict=True):
        assert new.started_at == pytest.approx(old.started_at + shift)
        assert (new.duration_ms, new.usd, new.name) == (old.duration_ms, old.usd, old.name)
        assert new.parent_id is None or new.parent_id in new_ids
        assert new.meta["recorded_run"] == rec.grade.run_id
    assert all(set(a.span_ids) <= new_ids for a in trace.attempts)
    assert (trace.total_ms, trace.total_usd) == (rec.trace.total_ms, rec.trace.total_usd)


class ListSink:
    def __init__(self) -> None:
        self.out: list[object] = []

    async def write_span(self, span: Span) -> None:
        self.out.append(span)

    async def write_request(self, start: RequestStart) -> None:
        self.out.append(start)

    async def write_trace(self, trace: Trace) -> None:
        self.out.append(trace)


async def test_play_writes_each_span_when_it_finished(replay_set: ReplaySet) -> None:
    rec = replay_set.recordings[0]
    clock = ManualClock(start_wall_ms=5_000.0)
    waits: list[float] = []

    async def sleep(s: float) -> None:
        waits.append(s)
        clock.advance(s * 1000)

    sink = ListSink()
    resp, trace = await play(rec, "r_p", sink, clock, 1.0, sleep)
    assert isinstance(sink.out[0], RequestStart) and sink.out[-1] is trace
    spans = [x for x in sink.out if isinstance(x, Span)]
    ends = [s.started_at + s.duration_ms for s in spans]
    assert ends == sorted(ends) and len(spans) == len(rec.trace.spans)
    assert sum(waits) * 1000 == pytest.approx(rec.trace.total_ms, rel=1e-6)
    assert resp.total_ms == rec.trace.total_ms


async def test_t0_only_runtime_answers_greetings_and_misses_the_rest() -> None:
    """No router, no Jev key, no model: either version, replay only (D-047)."""
    from neuroroute.core.sink import NullSink

    rt = await build_runtime(
        RunMode.REPLAY, version=RouterVersion.V2, t0_only_miss="not in set", sink=NullSink()
    )
    resp, trace = await rt.run_with_trace(rt.new_request("Hello!"))
    assert resp.final_model == "t0:template" and trace.version is RouterVersion.V2
    with pytest.raises(ReplayMiss, match="not in set"):
        await rt.run_with_trace(rt.new_request("What is the capital of Peru?"))
    await rt.aclose()
