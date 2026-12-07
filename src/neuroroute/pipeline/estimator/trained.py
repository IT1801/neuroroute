"""V2 estimator: the trained LightGBM router (training/models/train_lgbm.py, D-016..D-022).

Served from the neutral artifact written by training/export/export_router.py (LightGBM model
strings, isotonic JSON, kNN npz, ONNX bge-small encoder); loading needs neither
`training/` nor PyTorch. Inference code: neuroroute/artifacts/.

`TrainedEstimator` is both
- the `QueryEmbedder`: cleans the query to `router_text` and embeds it once with the
  shared ONNX TextEncoder (Q-A2-11); the vector also goes to the risk / tool detectors;
- the `TierSuccessEstimator`: P(T1 answer good), P(T2 answer good) from that vector.
The planner compares them with the knob pair (a, b) resolved from router.json.

Encoding and scoring are blocking CPU work, so they run in worker threads, each under its
own timeout.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import ClassVar, Protocol, TypeVar

from neuroroute.core.config import Config, ResolvedPaths
from neuroroute.core.context import Context
from neuroroute.core.contracts.verdict import TierOdds
from neuroroute.core.encoder import Embeddings, QueryEmbedding, TextEncoder
from neuroroute.core.errors import ConfigError, TimeoutError_

T = TypeVar("T")


class RouterModel(Protocol):
    """What TrainedEstimator needs from the router (artifacts.router.NeutralRouter)."""

    encoder: TextEncoder

    def clean_text(self, raw: str) -> str: ...

    def score(self, router_text: str, vector: Embeddings) -> tuple[float, float]:
        """(P(T1 good), P(T2 good)) for one cleaned text and its (dim,) embedding."""
        ...


class TrainedEstimator:
    name: ClassVar[str] = "trained-v2-lgbm"

    def __init__(self, router: RouterModel, run_id: str, timeout_ms: float) -> None:
        self.router = router
        self.run_id = run_id
        self.timeout_ms = timeout_ms

    @property
    def text_encoder(self) -> TextEncoder:
        return self.router.encoder

    async def _blocking(self, what: str, fn: Callable[[], T], ctx: Context) -> T:
        try:
            async with asyncio.timeout(ctx.timeout_s(self.timeout_ms)):
                return await asyncio.to_thread(fn)
        except TimeoutError as e:
            raise TimeoutError_(f"trained estimator {what} exceeded {self.timeout_ms} ms") from e

    async def embed(self, text: str, ctx: Context) -> QueryEmbedding:
        router_text = self.router.clean_text(text)
        enc = self.router.encoder
        vec = await self._blocking("encode", lambda: enc.encode([router_text])[0], ctx)
        return QueryEmbedding(text=router_text, vector=vec, encoder=enc.name)

    async def predict(
        self, text: str, ctx: Context, embedding: QueryEmbedding | None = None
    ) -> TierOdds:
        t0 = ctx.clock.monotonic_ms()
        emb = embedding if embedding is not None else await self.embed(text, ctx)
        if emb.encoder != self.router.encoder.name:
            raise ConfigError(f"embedding from {emb.encoder!r}, router needs its own encoder")
        p1, p2 = await self._blocking("heads", lambda: self.router.score(emb.text, emb.vector), ctx)
        return TierOdds(
            p_t1_good=p1,
            p_t2_good=p2,
            estimator=f"{self.name}:{self.run_id}",
            latency_ms=ctx.clock.monotonic_ms() - t0,
        )


def build_trained_estimator(cfg: Config, paths: ResolvedPaths) -> TrainedEstimator:
    """Wiring factory (runtime.yaml `wiring.tier_estimator`).

    Imports the artifact loader here, not at module top: it pulls in lightgbm and
    onnxruntime, which tests with a fake router never need.
    """
    from neuroroute.artifacts.router import load_router

    est = cfg.runtime.estimator
    router = load_router(paths.data(est.router_dir), threads=est.threads)
    if router.meta.source_run_id != est.run_id:
        raise ConfigError(
            f"router artifact is from run {router.meta.source_run_id!r}, "
            f"runtime.estimator.run_id is {est.run_id!r}"
        )
    if est.warm_up:
        # Loads the ONNX session and LightGBM trees at boot, not on the first request.
        router.score(router.clean_text("warm-up"), router.encoder.encode(["warm-up"])[0])
    return TrainedEstimator(router, est.run_id, est.timeout_ms)
