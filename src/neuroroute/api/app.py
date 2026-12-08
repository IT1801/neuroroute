"""HTTP API: `make serve` (uvicorn neuroroute.api.app:create_app --factory).

POST /v1/ask {"text": "...", "mode": "replay" | "live", "version": "v1" | "v2"} runs one
query through the same runtime as the CLI and returns the Response plus the planner's
decision. The DAG UI's query box calls it (user decision 2026-12-06, D-027); spans go to the same
runs/live/spans.jsonl the UI tails.

Version (D-036, per request): v1 = our router + LLM verifier (default); v2 = Jev routes and
verifies; in live mode 503 when the Jev key is not configured.

Replay (D-047) never calls a model: one of the 40 recorded pilot prompts is played back
from its benchmark recording (api/playback.py; V1 and V2 each recorded), a greeting gets
its T0 template from a T0-only runtime, and anything else is a 422 replay_miss.
GET /v1/replay/prompts lists the recorded prompts for the UI's picker.

One runtime per (mode, version) is built on first use and kept loaded (router, encoder, detectors),
so only the first query in each mode pays the boot cost. Runtimes hold no per-request
state (Context carries it), so concurrent requests are safe.

Deployment (D-028): the same app serves the DAG UI's data streams (api/ui_data.py) and the
built UI at "/". Live queries need a passcode when `live_passcode_env` is set and are rate
limited (config/base/api.yaml).

Operations (D-041, config/base/api.yaml):
- GET /v1/health  liveness: the process answers. Always 200.
- GET /v1/ready   readiness: 200 once the runtimes in `warm_on_start` are loaded (built in
                  the background at startup); 503 while starting, after a failed warm-up and
                  while draining. Cloud Run's startup probe points here.
- Request ID: taken from the `request_id_header` when the caller sends a valid one, else
  generated; it is the pipeline's request id (spans, trace), is returned in that header and
  in every error body, and is on the one JSONL access-log line written per request.
- Errors: always JSON {"detail", "code", "request_id"}; typed NeuroRouteErrors map to a
  status in `_ERROR_MAP`; anything unexpected is a 500 with a generic message, and the
  stack trace goes only to the log.
- Shutdown: readiness turns 503, in-flight /v1/ask calls get `drain_timeout_s` to finish,
  then runtimes and their HTTP clients close.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
import re
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from neuroroute.api.explain import Step, explain
from neuroroute.api.playback import Grade, ReplayPrompt, ReplaySet, ReplaySetConfig, play
from neuroroute.api.ui_data import ui_router
from neuroroute.core.clock import Clock, SystemClock
from neuroroute.core.contracts.enums import RouterVersion, RunMode
from neuroroute.core.contracts.plan import TierChoice
from neuroroute.core.contracts.trace import Response
from neuroroute.core.errors import (
    AuthError,
    ConfigError,
    NeuroRouteError,
    NotWired,
    ProviderError,
    RateLimitError,
    ReplayMiss,
    TimeoutError_,
)
from neuroroute.core.ids import request_id as new_request_id
from neuroroute.core.log import configure, get_logger, log_event
from neuroroute.runtime import Runtime, build_runtime
from neuroroute.settings import load_settings

API_CONFIG = "api.yaml"
_MS_PER_S = 1000.0
_SECONDS = {"minute": 60.0, "day": 86400.0}
_log = get_logger(__name__)

# Typed errors -> (HTTP status, stable error code). First matching class wins (subclasses
# first). AuthError is our upstream key being rejected (kept at 401 as before D-041).
_ERROR_MAP: list[tuple[type[NeuroRouteError], int, str]] = [
    (ReplayMiss, 422, "replay_miss"),
    (AuthError, 401, "upstream_auth"),
    (RateLimitError, 503, "upstream_rate_limited"),
    (TimeoutError_, 504, "upstream_timeout"),
    (ProviderError, 502, "upstream_error"),
    (ConfigError, 503, "not_configured"),
    (NotWired, 503, "not_configured"),
]
_STATUS_CODES = {400: "bad_request", 403: "forbidden", 404: "not_found", 429: "rate_limited"}
_REPLAY_HINT = (
    ". Replay plays back the 40 recorded benchmark prompts (pick one from the list) and "
    "answers greetings. Switch to Live for anything else."
)
_REPLAY_MISS = "not in the replay set"


class AskIn(BaseModel):
    text: str = Field(min_length=1)
    mode: RunMode = RunMode.REPLAY
    version: RouterVersion = RouterVersion.V1


class AskOut(BaseModel):
    response: Response
    tier_choice: TierChoice | None
    risk: str | None
    steps: list[Step]
    spans_path: str
    # D-047: the benchmark's grade of a replayed recording; None otherwise.
    grade: Grade | None = None


class WarmTarget(BaseModel):
    mode: RunMode
    version: RouterVersion


class ApiConfig(BaseModel):
    live_passcode_env: str
    live_rate_limit: dict[str, int]
    ui_dist_dir: str
    request_id_header: str
    request_id_pattern: str
    access_log_prefixes: list[str]
    warm_on_start: list[WarmTarget]
    drain_timeout_s: float = Field(ge=0)
    replay_set: ReplaySetConfig


class _Runtimes:
    def __init__(self) -> None:
        self._rt: dict[tuple[RunMode, RouterVersion], Runtime] = {}
        self._lock = asyncio.Lock()

    async def get(self, mode: RunMode, version: RouterVersion) -> Runtime:
        async with self._lock:
            key = (mode, version)
            if key not in self._rt:
                # D-047: replay answers only T0; recordings are played back by the API.
                miss = _REPLAY_MISS if mode is RunMode.REPLAY else None
                self._rt[key] = await build_runtime(mode, version=version, t0_only_miss=miss)
            return self._rt[key]

    async def aclose(self) -> None:
        for rt in self._rt.values():
            await rt.aclose()
        self._rt.clear()


class _RateLimit:
    """Sliding-window limits on live queries, shared by all visitors (one process)."""

    def __init__(self, limits: dict[str, int], clock: Clock) -> None:
        self._clock = clock
        self.windows = [
            (name, _SECONDS[name] * _MS_PER_S, limit, deque[float]())
            for key, limit in limits.items()
            for name in [key.removeprefix("per_")]
        ]

    def take(self) -> str | None:
        now = self._clock.monotonic_ms()
        for name, span_ms, limit, q in self.windows:
            while q and now - q[0] > span_ms:
                q.popleft()
            if len(q) >= limit:
                return f"live limit reached ({limit} per {name})"
        for *_, q in self.windows:
            q.append(now)
        return None


class _Lifecycle:
    """Readiness and in-flight tracking (starting -> ready | failed -> draining)."""

    def __init__(self) -> None:
        self.phase = "starting"
        self.detail = ""
        self.in_flight = 0
        self.idle = asyncio.Event()
        self.idle.set()

    def enter(self) -> None:
        self.in_flight += 1
        self.idle.clear()

    def leave(self) -> None:
        self.in_flight -= 1
        if self.in_flight == 0:
            self.idle.set()


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", ""))


def _error(status: int, detail: Any, code: str, rid: str, **extra: Any) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"detail": detail, "code": code, "request_id": rid, **extra},
    )


class _RequestContext:
    """ASGI middleware (not BaseHTTPMiddleware, so SSE streams and disconnects behave):
    assigns the request id, echoes it in the response header, writes the access log."""

    def __init__(self, app: ASGIApp, acfg: ApiConfig, clock: Clock) -> None:
        self.app = app
        self.header = acfg.request_id_header.lower().encode()
        self.valid = re.compile(acfg.request_id_pattern)
        self.prefixes = tuple(acfg.access_log_prefixes)
        self.clock = clock

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        sent = dict(scope.get("headers") or []).get(self.header, b"").decode("latin-1")
        rid = sent if self.valid.fullmatch(sent) else new_request_id()
        scope.setdefault("state", {})["request_id"] = rid
        status = 500
        t0 = self.clock.monotonic_ms()

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message["headers"] = [*message.get("headers", []), (self.header, rid.encode())]
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            path = scope.get("path", "")
            if path.startswith(self.prefixes):
                log_event(
                    _log, "http_request", request_id=rid, method=scope.get("method"),
                    path=path, status=status, ms=round(self.clock.monotonic_ms() - t0, 1),
                )  # fmt: skip


def create_app(clock: Clock | None = None, *, warm: bool = True) -> FastAPI:
    """`warm=False` skips the startup warm-up (tests); production always warms."""
    clk = clock or SystemClock()
    runtimes = _Runtimes()
    settings = load_settings(resolve_router_knob=False)
    paths = settings.paths
    configure(settings.cfg.runtime.telemetry.log_level)
    acfg = ApiConfig.model_validate(yaml.safe_load(paths.config(API_CONFIG).read_text()))
    passcode = os.environ.get(acfg.live_passcode_env) or None
    limiter = _RateLimit(acfg.live_rate_limit, clk)
    replay_set = ReplaySet.load(paths.repo(acfg.replay_set.path))
    life = _Lifecycle()

    async def warm_up() -> None:
        try:
            for t in acfg.warm_on_start if warm else []:
                await runtimes.get(t.mode, t.version)
        except NeuroRouteError as e:
            life.phase, life.detail = "failed", f"warm-up failed: {e}"
            log_event(_log, "warm_up_failed", level=logging.ERROR, error=str(e))
            return
        life.phase = "ready"
        log_event(_log, "ready", warmed=[t.model_dump(mode="json") for t in acfg.warm_on_start])

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        task = asyncio.create_task(warm_up())
        yield
        life.phase, life.detail = "draining", "shutting down"
        try:
            await asyncio.wait_for(life.idle.wait(), acfg.drain_timeout_s)
        except TimeoutError:
            log_event(_log, "drain_timeout", level=logging.WARNING, in_flight=life.in_flight)
        task.cancel()
        await runtimes.aclose()

    app = FastAPI(title="NeuroRoute", lifespan=lifespan)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = _STATUS_CODES.get(exc.status_code, f"http_{exc.status_code}")
        return _error(exc.status_code, exc.detail, code, _request_id(request))

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = exc.errors()
        first = errors[0] if errors else {}
        where = ".".join(str(p) for p in first.get("loc", ()) if p != "body")
        detail = f"invalid request: {where} {first.get('msg', '')}".strip()
        return _error(422, detail, "invalid_request", _request_id(request), errors=errors)

    @app.exception_handler(NeuroRouteError)
    async def typed(request: Request, exc: NeuroRouteError) -> JSONResponse:
        rid = _request_id(request)
        status, code = next(((s, c) for t, s, c in _ERROR_MAP if isinstance(exc, t)), (500, ""))
        if not code:
            return await unexpected(request, exc)
        detail = f"{exc}{_REPLAY_HINT}" if isinstance(exc, ReplayMiss) else str(exc)
        log_event(_log, "request_error", request_id=rid, code=code, error=str(exc))
        return _error(status, detail, code, rid)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        rid = _request_id(request)
        log_event(_log, "unhandled_error", level=logging.ERROR, exc=exc, request_id=rid)
        detail = f"Internal error. Quote request id {rid} when reporting it."
        # Starlette sends this from outside the middleware stack, so add the id header here.
        resp = _error(500, detail, "internal_error", rid)
        resp.headers[acfg.request_id_header] = rid
        return resp

    @app.get("/v1/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/ready", response_model=None)
    async def ready() -> dict[str, str] | JSONResponse:
        if life.phase == "ready":
            return {"status": "ready"}
        return JSONResponse(status_code=503, content={"status": life.phase, "detail": life.detail})

    @app.post("/v1/ask")
    async def ask(
        body: AskIn, request: Request, x_live_passcode: str | None = Header(default=None)
    ) -> AskOut:
        if life.phase == "draining":
            raise HTTPException(status_code=503, detail="Server is restarting; try again.")
        if body.mode is RunMode.LIVE:
            if passcode and not hmac.compare_digest(x_live_passcode or "", passcode):
                raise HTTPException(status_code=403, detail="Live mode needs the passcode.")
            if why := limiter.take():
                raise HTTPException(status_code=429, detail=f"{why}; try again later.")
        life.enter()
        grade: Grade | None = None
        try:
            rt = await runtimes.get(body.mode, body.version)
            rec = replay_set.find(body.version, body.text) if body.mode is RunMode.REPLAY else None
            if rec is not None:
                grade = rec.grade
                resp, trace = await play(
                    rec, _request_id(request), rt.sink, clk, acfg.replay_set.time_scale
                )
            else:
                req = rt.new_request(body.text.strip(), request_id=_request_id(request))
                resp, trace = await rt.run_with_trace(req)
        finally:
            life.leave()
        spans = rt.settings.paths.output(rt.cfg.runtime.telemetry.spans_path)
        return AskOut(
            response=resp,
            tier_choice=trace.tier_choice,
            risk=trace.risk,
            steps=explain(trace),
            spans_path=str(spans),
            grade=grade,
        )

    @app.get("/v1/replay/prompts")
    async def replay_prompts() -> list[ReplayPrompt]:
        return replay_set.prompts()

    app.include_router(ui_router(paths, live_requires_passcode=passcode is not None, clock=clk))

    dist = paths.repo(acfg.ui_dist_dir)
    if Path(dist).is_dir():  # built UI; `make ui` (Vite) is used in development instead
        app.mount("/", StaticFiles(directory=dist, html=True), name="ui")

    app.add_middleware(_RequestContext, acfg=acfg, clock=clk)
    return app
