"""Estimator-stage protocols (docs/09 § Protocols; contracts agreed with Agents 2 and 3).

The orchestrator runs RiskAssessor, ToolPredictor and TierSuccessEstimator in parallel and
assembles a ComplexityVerdict. Implementations:
- RiskAssessor, ToolPredictor: Agent 2.
- VisionRouter: Agent 3.
- TierSuccessEstimator: trained.py (the LightGBM router, V2).

Embed once (Q-A2-11): the orchestrator embeds the query once with the shared ONNX
TextEncoder (`QueryEmbedder`, the trained router) and passes the result as `embedding` to
the three components. It is None when no embedder is wired or embedding failed; then each
component falls back to its own behaviour (encode for itself, or degrade). The embedded text
is the router's cleaned router_text (see core/encoder.py), available as `embedding.text`.

Failure contract: an implementation may raise; the orchestrator records the failure on the
span, marks the verdict `degraded`, and routes UP (a failed risk assessment or tier
estimate sends the request to T3; a failed tool prediction prefetches nothing).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Protocol

from neuroroute.core.context import Context
from neuroroute.core.contracts.enums import Risk, ToolName
from neuroroute.core.contracts.graded import Graded
from neuroroute.core.contracts.plan import VisionChoice
from neuroroute.core.contracts.request import Request
from neuroroute.core.contracts.signals import Signals
from neuroroute.core.contracts.verdict import ComplexityVerdict, TierOdds
from neuroroute.core.encoder import QueryEmbedding


class RiskAssessor(Protocol):
    """May return a `RiskAssessment` (a Graded[Risk]) to report degradation with reasons."""

    async def assess(
        self, text: str, ctx: Context, embedding: QueryEmbedding | None = None
    ) -> Graded[Risk]: ...


class ToolPredictor(Protocol):
    async def predict(
        self, text: str, ctx: Context, embedding: QueryEmbedding | None = None
    ) -> dict[ToolName, float]: ...


class PrefetchPlanner(Protocol):
    """Arguments for the tools the planner wants prefetched (Q-A1-4; Agent 2's builder).

    Returns {tool: arguments} for the tools that CAN be prefetched; a tool left out of the
    result is not prefetched (e.g. calculator when no arithmetic span was found). The model
    may still call it natively. Pure and fast: called inline, no span.
    """

    def plan_prefetch(
        self, query: str, tools: Sequence[ToolName]
    ) -> Mapping[ToolName, Mapping[str, Any]]: ...


class VisionRouter(Protocol):
    """`extra_text`: ingest-extracted speech transcripts (ASR), scanned for vision keywords."""

    async def choose(
        self,
        request: Request,
        risk: Graded[Risk],
        ctx: Context,
        extra_text: str | None = None,
    ) -> VisionChoice: ...


class TierSuccessEstimator(Protocol):
    """P(tier's answer is good) for T1 and T2, from the trained router."""

    name: ClassVar[str]

    async def predict(
        self, text: str, ctx: Context, embedding: QueryEmbedding | None = None
    ) -> TierOdds: ...


class ComplexityEstimator(Protocol):
    """docs/09's single-estimator seam, kept for V0/V1 estimators that produce a full verdict."""

    name: ClassVar[str]

    async def estimate(self, req: Request, sig: Signals, ctx: Context) -> ComplexityVerdict: ...
