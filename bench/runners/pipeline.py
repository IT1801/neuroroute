"""The seam to the NeuroRoute pipeline: full (with escalation) and no-escalation.

The harness never imports a concrete orchestrator (docs/06 rule 1). `pipeline.factory` in
bench.yaml names a function `build(mode, escalation) -> PipelineBinding`; the main session
wires it to Agent 1's `async run(request, ctx) -> Response`.

Assumptions about that API (to confirm when wiring, see the Agent 4 report):
  * `make_request(item)` builds a docs/09 `Request` from a BenchItem. In REPLAY the
    request must let the replay model client find SPROUT's stored answers (item.id is
    the SPROUT key).
  * `make_context(request)` builds a fresh docs/06 `Context` per request (no shared state).
  * `escalation=False` gives the same pipeline with escalation disabled: route once, run
    that tier's plan, no verifier-driven re-plan (user decision: "route once, no verifier
    loop").
  * `run()` returns a docs/09 `Response`; only the fields in `ResponseView` are read,
    including `final_model` / `final_tier` (the model and tier that produced `text`),
    which REPLAY scoring uses to look up SPROUT's stored score.
  * An abstaining Response still carries the answer it would have given (the T3 draft);
    it is graded for the "abstentions judged" column and counted as 0 in the headline.
"""

from __future__ import annotations

import asyncio
import importlib
import math
from collections.abc import Callable
from typing import Any, Protocol

from bench.core.contracts import BenchItem, ItemOutcome, ResponseView
from bench.core.env import RunEnv, text_matches
from bench.core.settings import Mode
from bench.runners.judge import grade
from bench.runners.live import SpendCapReached

ABSTAIN_STATUS = "low_confidence"


class PipelineBinding(Protocol):
    def make_request(self, item: BenchItem) -> Any: ...
    def make_context(self, request: Any) -> Any: ...
    async def run(self, request: Any, ctx: Any) -> Any: ...


# fn(mode, escalation) or fn(mode, escalation, spans_dir): bench.runners.run passes the run
# directory as `spans_dir` so the pipeline's spans land in <run_dir>/spans.jsonl.
PipelineFactory = Callable[..., PipelineBinding]


def load_factory(spec: str) -> PipelineFactory:
    """Import "package.module:function"."""
    mod, _, fn = spec.partition(":")
    if not fn:
        raise ValueError(f"pipeline.factory must be 'module:function', got {spec!r}")
    factory: PipelineFactory = getattr(importlib.import_module(mod), fn)
    return factory


async def _one(
    item: BenchItem, binding: PipelineBinding, policy: str, env: RunEnv, sem: asyncio.Semaphore
) -> ItemOutcome:
    base = {"item_id": item.id, "policy": policy, "source": item.source}
    estimated = env.mode is Mode.REPLAY
    async with sem:
        # LIVE: a request that hit a provider rate limit (HTTP 429, e.g. OpenRouter's
        # new-account rpm) is re-run after live.rate_limit_wait_s, at most live.max_retries
        # times (D-032). Every attempt's spend counts toward the cap; the last attempt is kept.
        for attempt in range(_rate_limit_attempts(env)):
            if env.client is not None:
                try:  # the pipeline's own calls are not cap-checked; stop before starting one
                    env.client.check_cap()
                except SpendCapReached as e:
                    return ItemOutcome(
                        **base, tier_path=[], score=None, usd=0.0, latency_ms=math.nan,
                        latency_estimated=estimated, status="error", error=str(e),
                    )  # fmt: skip
            try:
                req = binding.make_request(item)
                ctx = binding.make_context(req)
                async with asyncio.timeout(env.cfg.pipeline.timeout_s):
                    raw = await binding.run(req, ctx)
                resp = ResponseView.model_validate(raw)
            except TimeoutError:
                return ItemOutcome(
                    **base, tier_path=[], score=None, usd=0.0, latency_ms=math.nan,
                    latency_estimated=estimated, status="error", error="pipeline timeout",
                )  # fmt: skip
            if env.client is not None:
                env.client.add_spend(resp.total_usd)  # the pipeline's calls count toward the cap
            if not _hit_rate_limit(ctx) or attempt == _rate_limit_attempts(env) - 1:
                break
            await asyncio.sleep(env.cfg.live.rate_limit_wait_s)

    abstained = resp.status == ABSTAIN_STATUS
    score: float | None = None
    err: str | None = None
    mismatch = False
    if not resp.text.strip():
        err = "empty response text" if not abstained else None
    elif env.mode is Mode.REPLAY:
        score, err, mismatch = _replay_score(item, resp, env)
    else:
        # An abstention is still graded: the "abstentions judged" column needs it (Q-A4-3).
        _, judge = env.require_live()
        score, e = await grade(judge, item, resp.text)
        err = e or None
    return ItemOutcome(
        **base,
        tier_path=resp.tier_path,
        score=score,
        answer=resp.text,
        usd=resp.total_usd,
        latency_ms=resp.total_ms,
        latency_estimated=estimated,
        escalations=resp.escalations,
        abstained=abstained,
        status=resp.status,
        confidence=resp.confidence,
        error=err,
        answer_tier=resp.final_tier,
        answer_model=resp.final_model,
        text_mismatch=mismatch,
        # REPLAY: the pipeline caps stored output tokens like the baselines do.
        tokens_capped=resp.replay_tokens_capped > 0,
    )


def _rate_limit_attempts(env: RunEnv) -> int:
    if env.mode is not Mode.LIVE:
        return 1
    return env.cfg.live.max_retries + 1


def _hit_rate_limit(ctx: Any) -> bool:
    """True when any span of this request failed with a provider rate limit (HTTP 429)."""
    return any(
        "RateLimitError" in (getattr(s, "error", None) or "") for s in getattr(ctx, "spans", [])
    )


def _replay_score(
    item: BenchItem, resp: ResponseView, env: RunEnv
) -> tuple[float | None, str | None, bool]:
    """(score, error, text_mismatch) from SPROUT's stored score for the answering model.

    Scoring path (user decision, Q-A4-2): Response.final_model -> stored answer for that
    model on this item. Falls back to Response.final_tier only when final_model is absent.
    Text equality is a check, never the scoring path: a mismatch is flagged, not dropped.
    """
    key = env.stored_key_for_model(resp.final_model) if resp.final_model else None
    if key is None and resp.final_model is None and resp.final_tier in item.stored:
        key = resp.final_tier
    if key is None:
        what = resp.final_model or "no final_model/final_tier"
        return None, f"replay: no stored SPROUT answer for {what}", False
    a = item.stored[key]
    if a.score is None:
        return None, f"replay: stored answer for {key} has no SPROUT score", False
    return a.score, None, not text_matches(a, resp.text)


async def run_pipeline(
    items: list[BenchItem], binding: PipelineBinding, policy: str, env: RunEnv
) -> list[ItemOutcome]:
    """One outcome per item. A pipeline exception propagates: that is a bug, not a result."""
    sem = asyncio.Semaphore(env.cfg.pipeline.concurrency)
    async with asyncio.TaskGroup() as tg:
        tasks = [tg.create_task(_one(it, binding, policy, env, sem)) for it in items]
    return [t.result() for t in tasks]
