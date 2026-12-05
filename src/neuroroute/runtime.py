"""Composition root: the one place concrete implementations are chosen (docs/11).

Python API (what the benchmark calls):

    rt = await build_runtime(mode=RunMode.REPLAY)
    req = rt.new_request("What is 2+2?")
    resp = await rt.run(req)                       # -> Response
    resp, trace = await rt.run_with_trace(req)     # -> (Response, Trace)
    await rt.aclose()

`rt.run(request, ctx)` also accepts a caller-built Context (`rt.new_context(request)`).

Benchmark seam: `bench_pipeline(mode, escalation)` (config/environments/bench.yaml
`pipeline.factory`) returns a `bench.pipeline.PipelineBinding` over this runtime.
Components other agents own are resolved from runtime.yaml `wiring` by dotted path and
called as `factory(cfg, paths)`, or `factory(cfg, paths, shared=SharedResources(...))` when
the factory declares a `shared` parameter: that is how Agent 2's detectors get the ONE
shared ONNX TextEncoder the router loaded. Tests may pass ready-made components via
`Overrides`.
"""

from __future__ import annotations

import asyncio
import inspect
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import httpx

from neuroroute.core.budget import initial_budget
from neuroroute.core.clock import Clock, SystemClock
from neuroroute.core.config import Config, ResolvedPaths
from neuroroute.core.context import Context
from neuroroute.core.contracts.enums import Modality, Risk, RunMode, ToolName
from neuroroute.core.contracts.graded import Graded
from neuroroute.core.contracts.request import Attachment, Request
from neuroroute.core.contracts.trace import Response, Trace
from neuroroute.core.encoder import QueryEmbedder, QueryEmbedding, SharedResources
from neuroroute.core.errors import AuthError, ConfigError, NotWired
from neuroroute.core.ids import request_id
from neuroroute.core.log import configure
from neuroroute.core.registry import resolve
from neuroroute.core.sink import TelemetrySink
from neuroroute.pipeline._records import RunInfo
from neuroroute.pipeline.confidence.base import Verifier
from neuroroute.pipeline.confidence.signals.replay_stand_in import ReplayStandInVerifier
from neuroroute.pipeline.confidence.signals.verifier import ModelVerifier
from neuroroute.pipeline.estimator.base import (
    PrefetchPlanner,
    RiskAssessor,
    TierSuccessEstimator,
    ToolPredictor,
    VisionRouter,
)
from neuroroute.pipeline.executor.base import Tool
from neuroroute.pipeline.orchestrator import Ingestor, Orchestrator, Services, SignalsExtractor
from neuroroute.pipeline.planner.planner import QueryPrefetchPlanner
from neuroroute.pipeline.signals.cache import AnswerCache, ReflexProbe, ReflexT0Probe
from neuroroute.providers.cassette.store import CassetteMode, CassetteStore
from neuroroute.providers.cassette.transport import CassetteTransport
from neuroroute.providers.models.base import ModelClient
from neuroroute.providers.models.openrouter import OpenRouterClient
from neuroroute.providers.models.sprout_replay import (
    SproutReplayClient,
    SproutStore,
    sprout_files,
)
from neuroroute.settings import Settings, config_sha, load_settings
from neuroroute.storage.local_jsonl import JsonlSink

_UNSET: Any = object()


def no_escalation(settings: Settings) -> Settings:
    """Config-level override (not a code fork): every tier's max_escalations = 0, so a
    request is routed once and a verifier FAIL never re-plans (FAIL below T3 terminates as
    escalation_limit; FAIL at T3 still abstains, D-010). Used for the benchmark's
    "NeuroRoute without escalation" policy."""
    tiers = settings.cfg.tiers
    capped = {k: t.model_copy(update={"max_escalations": 0}) for k, t in tiers.tiers.items()}
    cfg = settings.cfg.model_copy(update={"tiers": tiers.model_copy(update={"tiers": capped})})
    return _with_cfg(settings, cfg)


def without_answer_cache(settings: Settings) -> Settings:
    """Config-level override: T0 answer cache off (templates still apply). The benchmark
    needs it: a cached answer from an earlier policy or run would answer a SPROUT prompt
    as `t0:cache`, which has no stored score, and would flatter cost/latency."""
    t0 = settings.cfg.tiers.t0
    t0 = t0.model_copy(update={"cache": t0.cache.model_copy(update={"enabled": False})})
    tiers = settings.cfg.tiers.model_copy(update={"t0": t0})
    return _with_cfg(settings, settings.cfg.model_copy(update={"tiers": tiers}))


def _with_cfg(settings: Settings, cfg: Config) -> Settings:
    """Settings with an overridden config; config_sha is recomputed so traces record it."""
    return replace(settings, cfg=cfg, config_sha=config_sha(cfg))


class NotWiredRiskAssessor:
    """Placeholder until Agent 2's assessor is wired: raises, so risk is unknown -> T3."""

    async def assess(
        self, text: str, ctx: Context, embedding: QueryEmbedding | None = None
    ) -> Graded[Risk]:
        raise NotWired("Q-A1-1: no RiskAssessor wired (runtime.yaml wiring.risk_assessor)")


class NotWiredToolPredictor:
    """Placeholder until Agent 2's predictor is wired: raises, so nothing is prefetched."""

    async def predict(
        self, text: str, ctx: Context, embedding: QueryEmbedding | None = None
    ) -> dict[ToolName, float]:
        raise NotWired("Q-A1-1: no ToolPredictor wired (runtime.yaml wiring.tool_predictor)")


@dataclass
class Overrides:
    """Ready-made components (tests, benchmark baselines). _UNSET = use wiring config."""

    models: ModelClient | None = None
    verifier: Verifier | None = None
    tier_estimator: TierSuccessEstimator | None = _UNSET
    risk: RiskAssessor | None = None
    tool_predictor: ToolPredictor | None = None
    prefetch_planner: PrefetchPlanner | None = None
    embedder: QueryEmbedder | None = _UNSET  # _UNSET = the tier estimator if it embeds
    tools: Mapping[ToolName, Tool] | None = None
    vision_router: VisionRouter | None = _UNSET
    ingestor: Ingestor | None = _UNSET
    signals: SignalsExtractor | None = _UNSET


class Runtime:
    def __init__(
        self,
        settings: Settings,
        mode: RunMode,
        orchestrator: Orchestrator,
        sink: TelemetrySink,
        clock: Clock,
        replay: SproutReplayClient | None,
        http: httpx.AsyncClient | None,
    ) -> None:
        self.settings = settings
        self.mode = mode
        self.orchestrator = orchestrator
        self.sink = sink
        self.clock = clock
        self.replay = replay
        self._http = http

    @property
    def cfg(self) -> Config:
        return self.settings.cfg

    def new_request(self, text: str, attachments: list[Attachment] | None = None) -> Request:
        att = attachments or []
        return Request(
            id=request_id(),
            text=text,
            attachments=att,
            modality=frozenset({Modality.TEXT, *(a.modality for a in att)}),
            received_at=self.clock.wall_ms(),
        )

    def new_context(self, request: Request) -> Context:
        return make_context(self.cfg, self.mode, self.clock, self.sink, request)

    async def run(self, request: Request, ctx: Context | None = None) -> Response:
        return await self.orchestrator.run(request, ctx or self.new_context(request))

    async def run_with_trace(
        self, request: Request, ctx: Context | None = None
    ) -> tuple[Response, Trace]:
        return await self.orchestrator.run_with_trace(request, ctx or self.new_context(request))

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.aclose()


def make_context(
    cfg: Config, mode: RunMode, clock: Clock, sink: TelemetrySink, request: Request
) -> Context:
    """A fresh per-request Context (docs/06 Rule 4)."""
    return Context(
        request_id=request.id,
        cfg=cfg,
        mode=mode,
        budget=initial_budget(cfg.tiers),
        clock=clock,
        sink=sink,
        request=request,
    )


def _wired(
    path: str | None,
    cfg: Config,
    paths: ResolvedPaths,
    shared: SharedResources | None = None,
    **extras: Any,
) -> Any:
    """Call `factory(cfg, paths)` plus each keyword it declares among `shared` and
    `extras` (e.g. `t0`, the runtime's T0 probe adapter for the signal extractor)."""
    if path is None:
        return None
    factory = resolve(path)
    try:
        params = set(inspect.signature(factory).parameters)
    except (TypeError, ValueError):  # builtins / C callables without a signature
        params = set()
    kw = {k: v for k, v in extras.items() if k in params}
    if "shared" in params:
        kw["shared"] = shared or SharedResources()
    return factory(cfg, paths, **kw)


def _embedder(tier: object) -> QueryEmbedder | None:
    """The tier estimator doubles as the query embedder when it has the shared encoder."""
    if hasattr(tier, "embed") and hasattr(tier, "text_encoder"):
        return tier
    return None


def api_key(cfg: Config, paths: ResolvedPaths) -> str:
    names = cfg.runtime.openrouter.api_key_env
    for n in names:
        if os.environ.get(n):
            return os.environ[n]
    for root in (paths.output_root, paths.data_root):
        env = root / cfg.runtime.openrouter.dotenv_file
        if env.exists():
            vals = _dotenv(env)
            for n in names:
                if vals.get(n):
                    return vals[n]
    raise AuthError(f"live mode needs an OpenRouter key in one of {names} (env or .env)")


def _dotenv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip().removeprefix("export ").strip()] = v.strip().strip("'\"")
    return out


def _live_client(cfg: Config, paths: ResolvedPaths) -> tuple[OpenRouterClient, httpx.AsyncClient]:
    o = cfg.runtime.openrouter
    mode = CassetteMode(os.environ.get(cfg.runtime.cassette.env_var, CassetteMode.OFF.value))
    transport = CassetteTransport(
        httpx.AsyncHTTPTransport(), CassetteStore(paths.output(cfg.runtime.cassette.dir)), mode
    )
    http = httpx.AsyncClient(
        base_url=o.base_url,
        transport=transport,
        timeout=httpx.Timeout(None, connect=o.connect_timeout_ms / 1e3),
    )
    return OpenRouterClient(http, api_key(cfg, paths)), http


async def build_runtime(
    mode: RunMode | None = None,
    settings: Settings | None = None,
    *,
    overrides: Overrides | None = None,
    sink: TelemetrySink | None = None,
    clock: Clock | None = None,
) -> Runtime:
    st = settings or load_settings()
    cfg, paths = st.cfg, st.paths
    configure(cfg.runtime.telemetry.log_level)
    ov = overrides or Overrides()
    run_mode = mode or cfg.runtime.mode_default
    w = cfg.runtime.wiring

    replay: SproutReplayClient | None = None
    http: httpx.AsyncClient | None = None
    models = ov.models
    if models is None:
        if run_mode is RunMode.REPLAY:
            files = sprout_files(
                paths.data(cfg.runtime.replay.sprout_dir), cfg.runtime.replay.file_glob
            )
            if not files:
                raise ConfigError(
                    f"replay: no SPROUT parquet under {paths.data(cfg.runtime.replay.sprout_dir)} "
                    "(set NEUROROUTE_DATA_ROOT)"
                )
            replay = SproutReplayClient(
                SproutStore(files, cfg.runtime.replay.match_strip_outer_whitespace)
            )
            models = replay
        else:
            models, http = _live_client(cfg, paths)
    elif isinstance(models, SproutReplayClient):
        replay = models

    verifier = ov.verifier or (
        ReplayStandInVerifier() if run_mode is RunMode.REPLAY else ModelVerifier(models)
    )
    tier_est = ov.tier_estimator
    if tier_est is _UNSET:
        tier_est = await asyncio.to_thread(_wired, w.tier_estimator, cfg, paths)
    embedder = _embedder(tier_est) if ov.embedder is _UNSET else ov.embedder
    shared = SharedResources(
        text_encoder=getattr(embedder, "text_encoder", None) if embedder else None
    )
    tools = (
        ov.tools if ov.tools is not None else (_wired(w.tool_registry, cfg, paths, shared) or {})
    )
    reflex = ReflexProbe(
        cfg.tiers.t0,
        AnswerCache(paths.output(cfg.tiers.t0.cache.path_template.format(mode=run_mode.value))),
        cfg.thresholds.planner.risk_to_t3,
    )
    services = Services(
        models=models,
        verifier=verifier,
        tier_estimator=tier_est,
        risk=ov.risk or _wired(w.risk_assessor, cfg, paths, shared) or NotWiredRiskAssessor(),
        tool_predictor=(
            ov.tool_predictor
            or _wired(w.tool_predictor, cfg, paths, shared)
            or NotWiredToolPredictor()
        ),
        prefetch_planner=(
            ov.prefetch_planner
            or _wired(w.prefetch_planner, cfg, paths, shared)
            or QueryPrefetchPlanner()
        ),
        tools=tools,
        vision_router=(
            _wired(w.vision_router, cfg, paths, shared)
            if ov.vision_router is _UNSET
            else ov.vision_router
        ),
        ingestor=(_wired(w.ingestor, cfg, paths, shared) if ov.ingestor is _UNSET else ov.ingestor),
        reflex=reflex,
        signals=(
            _wired(w.signal_extractor, cfg, paths, shared, t0=ReflexT0Probe(reflex))
            if ov.signals is _UNSET
            else ov.signals
        ),
        info=RunInfo(config_sha=st.config_sha, git_sha=st.git_sha),
        embedder=embedder,
    )
    return Runtime(
        settings=st,
        mode=run_mode,
        orchestrator=Orchestrator(services),
        sink=sink or JsonlSink(paths.output(cfg.runtime.telemetry.spans_path)),
        clock=clock or SystemClock(),
        replay=replay,
        http=http,
    )


# --------------------------------------------------------------------------- benchmark


class BenchBinding:
    """`bench.pipeline.PipelineBinding` over this runtime (duck-typed: src/ does not import
    bench/). `make_request` / `make_context` are synchronous; the runtime (router, SPROUT
    index) is built on the first `run`, once, under a lock.

    The request text is the SPROUT prompt (`item.prompt`): the replay client finds stored
    answers by exact prompt text, which identifies the SPROUT key (`item.id`).
    """

    def __init__(self, settings: Settings, mode: RunMode, spans_path: Path) -> None:
        self.settings = settings
        self.mode = mode
        self.clock: Clock = SystemClock()
        self.sink: TelemetrySink = JsonlSink(spans_path)
        self._rt: Runtime | None = None
        self._lock = asyncio.Lock()

    def make_request(self, item: Any) -> Request:
        return Request(id=request_id(), text=item.prompt, received_at=self.clock.wall_ms())

    def make_context(self, request: Request) -> Context:
        return make_context(self.settings.cfg, self.mode, self.clock, self.sink, request)

    async def runtime(self) -> Runtime:
        async with self._lock:
            if self._rt is None:
                self._rt = await build_runtime(
                    self.mode, self.settings, sink=self.sink, clock=self.clock
                )
            return self._rt

    async def run(self, request: Request, ctx: Context) -> Response:
        rt = await self.runtime()
        return await rt.run(request, ctx)


BENCH_SPANS_FILE = "spans.jsonl"
BENCH_FALLBACK_DIR = "runs/bench"  # only when the caller gives no run directory


def bench_pipeline(mode: Any, escalation: bool, spans_dir: Path | None = None) -> BenchBinding:
    """bench.yaml `pipeline.factory`: `fn(mode, escalation, spans_dir) -> PipelineBinding`.

    `mode` is the harness's Mode ("replay" | "live"). `escalation=False` applies
    `no_escalation` (route once). Both apply `without_answer_cache`. Spans and traces go to
    `<spans_dir>/spans.jsonl` (bench.run passes the run directory), never to the live UI
    file (user decision 2026-12-05). Without `spans_dir` they go to `runs/bench/`.
    """
    st = without_answer_cache(load_settings())
    if not escalation:
        st = no_escalation(st)
    out_dir = spans_dir if spans_dir is not None else st.paths.output(BENCH_FALLBACK_DIR)
    return BenchBinding(st, RunMode(str(getattr(mode, "value", mode))), out_dir / BENCH_SPANS_FILE)
