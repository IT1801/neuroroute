"""Fakes and builders for Agent-1 tests (risk / tools / vision come from other agents)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

from neuroroute.core.budget import initial_budget
from neuroroute.core.clock import ManualClock, SystemClock
from neuroroute.core.config import Config, RouterKnob
from neuroroute.core.context import Context
from neuroroute.core.contracts import (
    Graded,
    Request,
    Risk,
    RunMode,
    TierOdds,
    ToolName,
    ToolResult,
    VerdictLabel,
    VerifierVerdict,
    VisionChoice,
)
from neuroroute.core.encoder import QueryEmbedding
from neuroroute.core.sink import NullSink
from neuroroute.settings import Settings, load_settings

KNOB = RouterKnob(a=0.99, b=0.85)


def settings(tmp: Path | None = None) -> Settings:
    """Repo config with the 98% knob pinned (no report.json needed)."""
    st = load_settings(resolve_router_knob=False)
    planner = st.cfg.thresholds.planner.model_copy(update={"router_knob": KNOB})
    cfg = st.cfg.model_copy(
        update={"thresholds": st.cfg.thresholds.model_copy(update={"planner": planner})}
    )
    paths = st.paths
    if tmp is not None:
        paths = paths.model_copy(update={"output_root": tmp})
    return Settings(cfg=cfg, paths=paths, config_sha="test", git_sha="test")


def cfg() -> Config:
    return settings().cfg


class ListSink:
    def __init__(self) -> None:
        self.records: list[Any] = []

    async def write_span(self, span: Any) -> None:
        self.records.append(span)

    async def write_request(self, start: Any) -> None:
        self.records.append(start)

    async def write_trace(self, trace: Any) -> None:
        self.records.append(trace)


def ctx(
    c: Config | None = None, mode: RunMode = RunMode.LIVE, sink: Any = None, clock: Any = None
) -> Context:
    c = c or cfg()
    return Context(
        request_id="r_test",
        cfg=c,
        mode=mode,
        budget=initial_budget(c.tiers),
        clock=clock or ManualClock(),
        sink=sink or NullSink(),
    )


def ctx_for(
    req: Request | None = None,
    deadline_ms: float | None = None,
    clock: Any = None,
    mode: RunMode = RunMode.LIVE,
) -> Context:
    """Context carrying `req` (ctx.request), with an optional request deadline override.

    Merge helper for Agent 2 / Agent 3 tests, whose stub Context took a request and a
    monotonic deadline: Agent 1's deadline is tiers.yaml `request_deadline_ms`.
    """
    c = cfg()
    if deadline_ms is not None:
        c = c.model_copy(
            update={"tiers": c.tiers.model_copy(update={"request_deadline_ms": deadline_ms})}
        )
    return Context(
        request_id=req.id if req is not None else "r_test",
        cfg=c,
        mode=mode,
        budget=initial_budget(c.tiers),
        clock=clock or SystemClock(),
        sink=NullSink(),
        request=req,
    )


def request(text: str = "hello world question") -> Request:
    return Request(id="r_test", text=text, received_at=0.0)


class FixedRisk:
    def __init__(self, risk: Risk = Risk.NONE, conf: float = 0.9) -> None:
        self.out = Graded[Risk](value=risk, confidence=conf)

    async def assess(
        self, text: str, ctx: Context, embedding: QueryEmbedding | None = None
    ) -> Graded[Risk]:
        self.embedding = embedding
        return self.out


class FixedTools:
    def __init__(self, probs: dict[ToolName, float] | None = None) -> None:
        self.probs = probs or {}

    async def predict(
        self, text: str, ctx: Context, embedding: QueryEmbedding | None = None
    ) -> dict[ToolName, float]:
        self.embedding = embedding
        return dict(self.probs)


class FixedOdds:
    name: ClassVar[str] = "fixed-odds"

    def __init__(self, p1: float, p2: float) -> None:
        self.p1, self.p2 = p1, p2

    async def predict(
        self, text: str, ctx: Context, embedding: QueryEmbedding | None = None
    ) -> TierOdds:
        self.embedding = embedding
        return TierOdds(p_t1_good=self.p1, p_t2_good=self.p2, estimator="fixed", latency_ms=0.0)


class Boom:
    """Any estimator component that fails."""

    name: ClassVar[str] = "boom"

    async def assess(self, text: str, ctx: Context, embedding: Any = None) -> Graded[Risk]:
        raise RuntimeError("risk down")

    async def predict(self, text: str, ctx: Context, embedding: Any = None) -> Any:
        raise RuntimeError("down")

    async def embed(self, text: str, ctx: Context) -> QueryEmbedding:
        raise RuntimeError("encoder down")


class FixedVision:
    def __init__(self, choice: VisionChoice) -> None:
        self.choice = choice

    async def choose(
        self, request: Request, risk: Graded[Risk], ctx: Context, extra_text: str | None = None
    ) -> VisionChoice:
        self.extra_text = extra_text
        return self.choice


class ScriptedVerifier:
    """PASS/FAIL by generator role."""

    name: ClassVar[str] = "scripted"

    def __init__(self, by_role: dict[str, bool]) -> None:
        self.by_role = by_role
        self.calls: list[str] = []

    async def verify(self, query: str, ingest: Any, draft: Any, from_node: str, ctx: Context):  # type: ignore[no-untyped-def]
        self.calls.append(draft.role)
        ok = self.by_role.get(draft.role, False) and draft.error is None
        return VerifierVerdict(
            label=VerdictLabel.PASS if ok else VerdictLabel.FAIL,
            reason=f"scripted {'ok' if ok else 'bad'} for {draft.role}",
            verifier_model="scripted",
        )


class FakeTool:
    """Structural stand-in for Agent 2's Tool protocol (providers/tools/base.py)."""

    cost_usd: ClassVar[float] = 0.0
    timeout_ms: ClassVar[int] = 1000
    prefetch_safe: ClassVar[bool] = True

    def __init__(self, name: ToolName, value: Any = "42", fail: bool = False) -> None:
        self.name = name  # type: ignore[misc]
        self.schema = {  # type: ignore[misc]
            "name": name.value,
            "description": f"fake {name.value}",
            "parameters": {"type": "object", "properties": {}},
        }
        self.value = value
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    async def run(self, args: dict[str, Any], ctx: Context) -> ToolResult:
        self.calls.append(args)
        if self.fail:
            raise RuntimeError("tool exploded")
        return ToolResult(tool=self.name, ok=True, value=self.value, latency_ms=1.0)


class FakeEmbedder:
    """QueryEmbedder stand-in: a fixed unit vector, records how often it was called."""

    def __init__(self, name: str = "fake-encoder") -> None:
        self.name = name
        self.calls = 0

    @property
    def text_encoder(self) -> Any:
        return self

    async def embed(self, text: str, ctx: Context) -> QueryEmbedding:
        import numpy as np

        self.calls += 1
        return QueryEmbedding(
            text=text.strip(), vector=np.ones(4, dtype=np.float32) / 2, encoder=self.name
        )


class ArgsPrefetch:
    """PrefetchPlanner stand-in returning fixed arguments."""

    def __init__(self, args: dict[ToolName, dict[str, Any]]) -> None:
        self.args = args

    def plan_prefetch(self, query: str, tools: Any) -> dict[ToolName, dict[str, Any]]:
        return {t: a for t, a in self.args.items() if t in tools}
