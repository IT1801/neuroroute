"""HTTP API: `make serve` (uvicorn neuroroute.api.app:create_app --factory).

POST /v1/ask {"text": "...", "mode": "replay" | "live", "version": "v1" | "v2"} runs one
query through the same runtime as the CLI and returns the Response plus the planner's
decision. The DAG UI's query box calls it (user decision 2026-12-06, D-027); spans go to the same
runs/live/spans.jsonl the UI tails.

Version (D-036, per request): v1 = our router + LLM verifier (default); v2 = Jev routes and
verifies, live mode only, 503 when the Jev key is not configured.

One runtime per (mode, version) is built on first use and kept loaded (router, encoder, detectors),
so only the first query in each mode pays the boot cost. Runtimes hold no per-request
state (Context carries it), so concurrent requests are safe.

Deployment (D-028): the same app serves the DAG UI's data streams (api/ui_data.py) and the
built UI at "/". Live queries need a passcode when `live_passcode_env` is set and are rate
limited (config/base/api.yaml).
"""

from __future__ import annotations

import asyncio
import hmac
import os
import time
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import yaml
from fastapi import FastAPI, Header, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from neuroroute.api.explain import Step, explain
from neuroroute.api.ui_data import ui_router
from neuroroute.core.contracts.enums import RouterVersion, RunMode
from neuroroute.core.contracts.plan import TierChoice
from neuroroute.core.contracts.trace import Response
from neuroroute.core.errors import AuthError, ConfigError, NotWired, ReplayMiss
from neuroroute.runtime import Runtime, build_runtime
from neuroroute.settings import load_settings

API_CONFIG = "api.yaml"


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


class _Runtimes:
    def __init__(self) -> None:
        self._rt: dict[tuple[RunMode, RouterVersion], Runtime] = {}
        self._lock = asyncio.Lock()

    async def get(self, mode: RunMode, version: RouterVersion) -> Runtime:
        async with self._lock:
            key = (mode, version)
            if key not in self._rt:
                self._rt[key] = await build_runtime(mode, version=version)
            return self._rt[key]

    async def aclose(self) -> None:
        for rt in self._rt.values():
            await rt.aclose()
        self._rt.clear()


class ApiConfig(BaseModel):
    live_passcode_env: str
    live_rate_limit: dict[str, int]
    ui_dist_dir: str


class _RateLimit:
    """Sliding-window limits on live queries, shared by all visitors (one process)."""

    def __init__(self, per_minute: int, per_day: int) -> None:
        self.windows = [(60.0, per_minute, deque[float]()), (86400.0, per_day, deque[float]())]

    def take(self) -> str | None:
        now = time.monotonic()
        for span, limit, q in self.windows:
            while q and now - q[0] > span:
                q.popleft()
            if len(q) >= limit:
                return f"live limit reached ({limit} per {'minute' if span == 60 else 'day'})"
        for _, _, q in self.windows:
            q.append(now)
        return None


def create_app() -> FastAPI:
    runtimes = _Runtimes()
    paths = load_settings(resolve_router_knob=False).paths
    acfg = ApiConfig.model_validate(yaml.safe_load(paths.config(API_CONFIG).read_text()))
    passcode = os.environ.get(acfg.live_passcode_env) or None
    limiter = _RateLimit(acfg.live_rate_limit["per_minute"], acfg.live_rate_limit["per_day"])

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await runtimes.aclose()

    app = FastAPI(title="NeuroRoute", lifespan=lifespan)

    @app.get("/v1/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/ask")
    async def ask(body: AskIn, x_live_passcode: str | None = Header(default=None)) -> AskOut:
        if body.version is RouterVersion.V2 and body.mode is not RunMode.LIVE:
            raise HTTPException(
                status_code=400, detail="V2 (Jev) runs in live mode only. Switch to live."
            )
        if body.mode is RunMode.LIVE:
            if passcode and not hmac.compare_digest(x_live_passcode or "", passcode):
                raise HTTPException(status_code=403, detail="Live mode needs the passcode.")
            if why := limiter.take():
                raise HTTPException(status_code=429, detail=f"{why}; try again later.")
        try:
            rt = await runtimes.get(body.mode, body.version)
            resp, trace = await rt.run_with_trace(rt.new_request(body.text.strip()))
        except ReplayMiss as e:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"{e}. Replay only answers prompts from the SPROUT dataset, greetings and "
                    "cached questions. Switch to live for anything else."
                ),
            ) from e
        except AuthError as e:
            raise HTTPException(status_code=401, detail=str(e)) from e
        except (ConfigError, NotWired) as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        spans = rt.settings.paths.output(rt.cfg.runtime.telemetry.spans_path)
        return AskOut(
            response=resp,
            tier_choice=trace.tier_choice,
            risk=trace.risk,
            steps=explain(trace),
            spans_path=str(spans),
        )

    app.include_router(ui_router(paths, live_requires_passcode=passcode is not None))

    dist = paths.repo(acfg.ui_dist_dir)
    if Path(dist).is_dir():  # built UI; `make ui` (Vite) is used in development instead
        app.mount("/", StaticFiles(directory=dist, html=True), name="ui")

    return app
