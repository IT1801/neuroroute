"""HTTP API: `make serve` (uvicorn neuroroute.api.app:create_app --factory).

POST /v1/ask {"text": "...", "mode": "replay" | "live"} runs one query through the same
runtime as the CLI and returns the Response plus the planner's decision. The DAG UI's
query box calls it (user decision 2026-12-06, D-027); spans go to the same
runs/live/spans.jsonl the UI tails.

One runtime per mode is built on first use and kept loaded (router, encoder, detectors),
so only the first query in each mode pays the boot cost. Runtimes hold no per-request
state (Context carries it), so concurrent requests are safe.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from neuroroute.api.explain import Step, explain
from neuroroute.core.contracts.enums import RunMode
from neuroroute.core.contracts.plan import TierChoice
from neuroroute.core.contracts.trace import Response
from neuroroute.core.errors import AuthError, ConfigError, NotWired, ReplayMiss
from neuroroute.runtime import Runtime, build_runtime


class AskIn(BaseModel):
    text: str = Field(min_length=1)
    mode: RunMode = RunMode.REPLAY


class AskOut(BaseModel):
    response: Response
    tier_choice: TierChoice | None
    risk: str | None
    steps: list[Step]
    spans_path: str


class _Runtimes:
    def __init__(self) -> None:
        self._rt: dict[RunMode, Runtime] = {}
        self._lock = asyncio.Lock()

    async def get(self, mode: RunMode) -> Runtime:
        async with self._lock:
            if mode not in self._rt:
                self._rt[mode] = await build_runtime(mode)
            return self._rt[mode]

    async def aclose(self) -> None:
        for rt in self._rt.values():
            await rt.aclose()
        self._rt.clear()


def create_app() -> FastAPI:
    runtimes = _Runtimes()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await runtimes.aclose()

    app = FastAPI(title="NeuroRoute", lifespan=lifespan)

    @app.get("/v1/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/ask")
    async def ask(body: AskIn) -> AskOut:
        try:
            rt = await runtimes.get(body.mode)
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

    return app
