"""Span (docs/05), Response and Trace (docs/09 § Stage 7), and the request-start record.

Wire format (docs/14 "What the real pipeline must write"): spans, the request-start record
and the trace are appended to the same JSONL file. Tiers serialise as "T0".."T3".

Additions beyond docs/09:
- `Trace` carries the UI's end-of-request fields at top level (`tier_path`, `final_status`,
  `total_ms`, `total_usd`, `risk`, `degraded`) plus `mode` and `latency_estimated`.
- `Trace.signals`/`verdict` are optional (a T0 hit never runs the estimator).
- `Response.final_model` / `final_tier` (user decision, read by the benchmark): the
  models.yaml model id that produced the returned answer ("t0:template" / "t0:cache" for
  T0 hits, "none" for an ERROR response) and its tier (None only for ERROR).
- `Response.verifier_reasons`, `mode`, `latency_estimated`.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.core.contracts.decision import Attempt
from neuroroute.core.contracts.enums import RouterVersion, RunMode, SpanKind, Status, TierField
from neuroroute.core.contracts.plan import TierChoice
from neuroroute.core.contracts.request import Request
from neuroroute.core.contracts.signals import GateResult, Signals
from neuroroute.core.contracts.verdict import ComplexityVerdict

TRACE_SCHEMA_VERSION = 1


class Span(BaseModel):
    model_config = ConfigDict(frozen=False)

    span_id: str
    request_id: str
    parent_id: str | None = None

    kind: SpanKind
    name: str
    tier: TierField | None = None
    attempt: int = 0

    started_at: float  # epoch ms (the UI aligns spans against the request start)
    duration_ms: float = 0.0

    tokens_in: int = 0
    tokens_out: int = 0
    usd: float = 0.0

    cache_hit: bool = False
    ok: bool = True
    error: str | None = None

    # node (docs/14 graph id), from (predecessors, critical path first), latency_source, ...
    meta: dict[str, Any] = Field(default_factory=dict)


class RequestStart(BaseModel):
    """Optional request-start record for the UI feed (docs/14)."""

    model_config = ConfigDict(frozen=True)

    type: Literal["request"] = "request"
    request_id: str
    text: str
    risk: str | None = None
    modality: list[str]
    started_at: float
    mode: RunMode
    # D-036 / D-046: which router + checker handles the request, so the UI can label a
    # request while it is still running (the trace repeats it at the end).
    version: RouterVersion = RouterVersion.V1


class Response(BaseModel):
    model_config = ConfigDict(frozen=True)

    request_id: str
    text: str
    status: Status
    confidence: float  # binary: 1.0 = verifier PASS (or T0), 0.0 = no PASS
    tier_path: list[TierField]
    final_model: str
    final_tier: TierField | None
    total_ms: float
    total_usd: float
    total_tokens: int
    escalations: int
    degraded: bool
    trace_id: str
    verifier_reasons: list[str] = Field(default_factory=list)
    # D-034: set when the returned answer's final verifier check did not pass (status
    # unverified / low_confidence); None for verified answers and T0 replies.
    alert: str | None = None
    # D-036: v1 = our router + LLM verifier, v2 = Jev routes and verifies.
    version: RouterVersion = RouterVersion.V1
    mode: RunMode
    latency_estimated: bool = False
    # REPLAY: model calls whose stored output was capped (runtime.yaml replay.max_output_tokens).
    replay_tokens_capped: int = 0


class Trace(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["trace"] = "trace"
    schema_version: int = TRACE_SCHEMA_VERSION
    trace_id: str
    request_id: str

    # Top-level fields the DAG UI reads to end a request (docs/14).
    tier_path: list[TierField]
    final_status: Status
    total_ms: float
    total_usd: float
    risk: str | None = None
    degraded: bool = False
    mode: RunMode
    latency_estimated: bool = False

    request: Request
    gate: GateResult | None = None
    signals: Signals | None = None
    verdict: ComplexityVerdict | None = None
    tier_choice: TierChoice | None = None
    attempts: list[Attempt] = Field(default_factory=list)
    response: Response
    spans: list[Span] = Field(default_factory=list)
    config_sha: str
    git_sha: str
    version: RouterVersion = RouterVersion.V1
