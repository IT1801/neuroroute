"""Replay = play back a recorded benchmark run (D-047).

The demo's replay mode answers only the 40 pilot prompts (`runs/bench-public-pilot-*`,
exported by `bench/reporting/export_replay_set.py`) and T0 greetings. A recorded prompt is
not re-run: its request record, spans and trace are written to the live spans file again
with fresh ids and timestamps, each span when it finished in the recording, so the graph,
latency, cost and verifier verdict are exactly what the benchmark scored. V1 and V2 each
have their own recording of every prompt, so V2 replays without calling Jev.

Matching ignores whitespace differences (a single-line input box drops the prompts' line
breaks). Nothing here touches a model or the network.
"""

from __future__ import annotations

import asyncio
import gzip
from collections.abc import Awaitable, Callable
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.core.clock import Clock
from neuroroute.core.contracts.enums import RouterVersion, RunMode
from neuroroute.core.contracts.trace import RequestStart, Response, Trace
from neuroroute.core.errors import ConfigError
from neuroroute.core.ids import span_id as new_span_id
from neuroroute.core.ids import trace_id as new_trace_id
from neuroroute.core.sink import TelemetrySink

_MS_PER_S = 1000.0


class Grade(BaseModel):
    """The benchmark's score for the recorded answer (bench/scoring), shown beside it."""

    model_config = ConfigDict(frozen=True)

    item_id: str
    source: str
    grading: str  # number | letter | judge
    golden_answer: str
    score: float = Field(ge=0.0, le=1.0)
    pass_threshold: float
    run_id: str


class Recording(BaseModel):
    model_config = ConfigDict(frozen=True)

    version: RouterVersion
    grade: Grade
    start: RequestStart
    trace: Trace


class ReplayPrompt(BaseModel):
    """One entry of the UI's replay picker."""

    model_config = ConfigDict(frozen=True)

    text: str
    source: str
    item_id: str


class ReplaySetConfig(BaseModel):
    path: str  # repo-relative, gzipped JSONL of Recording
    # 1.0 = spans appear at their recorded times; 0 = all at once (tests).
    time_scale: float = Field(ge=0.0)


def match_key(text: str) -> str:
    return " ".join(text.split())


class ReplaySet:
    def __init__(self, recordings: list[Recording]) -> None:
        self._by_key: dict[tuple[RouterVersion, str], Recording] = {}
        for r in recordings:
            key = (r.version, match_key(r.start.text))
            if key in self._by_key:
                v, item = r.version.value, r.grade.item_id
                raise ConfigError(f"replay set: two {v} recordings of {item}")
            self._by_key[key] = r
        self.recordings = recordings

    @classmethod
    def load(cls, path: Path) -> ReplaySet:
        if not path.is_file():
            raise ConfigError(f"replay set not found: {path}")
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return cls([Recording.model_validate_json(line) for line in f if line.strip()])

    def find(self, version: RouterVersion, text: str) -> Recording | None:
        return self._by_key.get((version, match_key(text)))

    def prompts(self) -> list[ReplayPrompt]:
        """Each recorded prompt once, in the order of the recording file."""
        seen: dict[str, ReplayPrompt] = {}
        for r in self.recordings:
            key = match_key(r.start.text)
            if key not in seen:
                seen[key] = ReplayPrompt(text=key, source=r.grade.source, item_id=r.grade.item_id)
        return list(seen.values())


Sleep = Callable[[float], Awaitable[None]]


def restamp(rec: Recording, request_id: str, now_ms: float) -> tuple[RequestStart, Trace]:
    """The recording under new ids, moved in time so the request starts at `now_ms`."""
    shift = now_ms - rec.start.started_at
    ids = {s.span_id: new_span_id() for s in rec.trace.spans}
    spans = [
        s.model_copy(
            update={
                "span_id": ids[s.span_id],
                "request_id": request_id,
                "parent_id": ids.get(s.parent_id) if s.parent_id else None,
                "started_at": s.started_at + shift,
                "meta": {**s.meta, "mode": RunMode.REPLAY.value, "recorded_run": rec.grade.run_id},
            }
        )
        for s in rec.trace.spans
    ]
    tr = rec.trace
    trace_id = new_trace_id()
    response = tr.response.model_copy(
        update={"request_id": request_id, "trace_id": trace_id, "mode": RunMode.REPLAY}
    )
    attempts = [
        a.model_copy(update={"span_ids": [ids.get(i, i) for i in a.span_ids]}) for a in tr.attempts
    ]
    trace = tr.model_copy(
        update={
            "trace_id": trace_id,
            "request_id": request_id,
            "mode": RunMode.REPLAY,
            "request": tr.request.model_copy(
                update={"id": request_id, "received_at": tr.request.received_at + shift}
            ),
            "response": response,
            "attempts": attempts,
            "spans": spans,
        }
    )
    start = rec.start.model_copy(
        update={"request_id": request_id, "started_at": now_ms, "mode": RunMode.REPLAY}
    )
    return start, trace


async def play(
    rec: Recording,
    request_id: str,
    sink: TelemetrySink,
    clock: Clock,
    time_scale: float,
    sleep: Sleep = asyncio.sleep,
) -> tuple[Response, Trace]:
    """Write the recording to `sink`, each span when it finished in the recording."""
    now = clock.wall_ms()
    t0 = clock.monotonic_ms()
    start, trace = restamp(rec, request_id, now)

    async def at(offset_ms: float) -> None:
        wait = offset_ms * time_scale - (clock.monotonic_ms() - t0)
        if wait > 0:
            await sleep(wait / _MS_PER_S)

    await sink.write_request(start)
    for s in sorted(trace.spans, key=lambda s: s.started_at + s.duration_ms):
        await at(s.started_at + s.duration_ms - now)
        await sink.write_span(s)
    await at(trace.total_ms)
    await sink.write_trace(trace)
    return trace.response, trace


__all__ = [
    "Grade",
    "Recording",
    "ReplayPrompt",
    "ReplaySet",
    "ReplaySetConfig",
    "match_key",
    "play",
    "restamp",
]
