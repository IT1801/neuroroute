"""V0 heuristic detectors: risk (RiskAssessor) and tool needs (ToolPredictor).

Both combine two cheap signals (user decision):

1. Rules: keyword/regex matches from config/base/lexicon.yaml (pipeline/signals/lexicon.py).
2. Nearest examples: the request is embedded with the ONE shared ONNX TextEncoder
   (core/encoder.py, artifacts/encoder.py; the trained router's bge-small) and compared
   (cosine, top-k mean) with hand-written example prompts (config/base/risk_examples.yaml,
   config/base/tool_examples.yaml), embedded with the same encoder at boot.

How the two are combined, and every number involved, was approved by the user on
2026-12-05 (Q-A2-1, Q-A2-2); see docs/02 "V0 risk and tool detection".

Contract (both detectors):
- Never raise. If the encoder is unavailable (files missing at boot), fails or times out,
  the rules alone decide, the result is degraded=True with a reason in degraded_reasons
  (user decision, Q-A2-4), the span is marked ok=False with the reason, the risk
  confidence is scaled down by `encoder_unavailable_factor`, and the risk is floored at
  `encoder_unavailable_floor` (MEDIUM, user decision): degraded risk is never LOW.
- `assess` returns `RiskAssessment` (core/contracts/verdict.py: a Graded[Risk] with
  degraded and degraded_reasons). `predict` returns the agreed dict; `predict_detailed`
  returns the same plus degraded and degraded_reasons. The orchestrator copies the
  reasons into ComplexityVerdict.degraded_reasons.
- One span per call: kind=estimator, name "risk" | "tool_predictor", meta.node="estimator",
  meta.detector=risk|tools, with the matched terms, similarities and degraded reasons.
  `emits_span = True` tells the orchestrator's estimator stage not to add a wrapper span
  (it sets the span's DAG edge through ctx.span_defaults instead).
- `embedding` (optional): the orchestrator's `QueryEmbedding` from the shared encoder
  (embed once, Q-A2-11). When given, the detector does not encode; its `.vector` is used.
- Latency: one encoder forward pass (CPU), or none with `embedding`, plus sub-millisecond
  rules and dot products.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from neuroroute.core.context import Context
from neuroroute.core.contracts.enums import Domain, Risk, SpanKind, ToolName
from neuroroute.core.contracts.verdict import RiskAssessment
from neuroroute.core.encoder import QueryEmbedding, TextEncoder, l2_normalise
from neuroroute.pipeline.signals.lexicon import Lexicon
from neuroroute.providers.tools.base import load_yaml

SPAN_NODE = "estimator"  # UI node id agreed with Agent 4 (docs/14)
_RISK_ORDER = [Risk.NONE, Risk.LOW, Risk.MEDIUM, Risk.HIGH, Risk.CRITICAL]
_NO_TOOL = "__no_tool__"
_MS_PER_S = 1000.0
NO_SHARED_ENCODER = "no shared text encoder (trained router not wired or failed to load)"

Vector = NDArray[np.float32]


# --------------------------------------------------------------------------- encoder
class EncoderConfig(BaseModel):
    """The `encoder:` section of risk_examples.yaml. The encoder itself is the shared one
    (SharedResources.text_encoder); only the per-request encode timeout is ours."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    encode_timeout_ms: int = Field(gt=0)


@dataclass(frozen=True)
class LoadedEncoder:
    """The shared encoder, or None with the reason (the detectors then run on rules only)."""

    encoder: TextEncoder | Any | None  # Any: test fakes returning lists of rows
    encode_timeout_ms: int
    reason: str = ""  # why encoder is None


class ExampleIndex:
    """Labelled example vectors; similarity of a query to a label = mean of its top-k cosines."""

    def __init__(self, groups: dict[str, Vector]) -> None:
        self.groups = groups

    @classmethod
    def build(cls, encoder: Any, examples: dict[str, list[str]]) -> Self:
        """Blocking: embeds every example once (at boot)."""
        labels = list(examples)
        flat = [t for lab in labels for t in examples[lab]]
        vecs = l2_normalise(np.asarray(encoder.encode(flat), dtype=np.float32))
        groups: dict[str, Vector] = {}
        i = 0
        for lab in labels:
            n = len(examples[lab])
            groups[lab] = vecs[i : i + n]
            i += n
        return cls(groups)

    def topk_mean(self, query: Vector, k: int) -> dict[str, float]:
        out: dict[str, float] = {}
        for lab, vecs in self.groups.items():
            if len(vecs) == 0:
                out[lab] = 0.0
                continue
            sims = np.sort(vecs @ query)[::-1][:k]
            out[lab] = float(sims.mean())
        return out


def build_index(
    loaded: LoadedEncoder, examples: dict[str, list[str]]
) -> tuple[ExampleIndex | None, str]:
    """Embed the examples (blocking, at boot). Returns (index, "") or (None, reason)."""
    if loaded.encoder is None:
        return None, loaded.reason or NO_SHARED_ENCODER
    try:
        return ExampleIndex.build(loaded.encoder, examples), ""
    except Exception as exc:  # noqa: BLE001 — reported on every span and as degraded_reasons
        return None, f"example embedding failed: {type(exc).__name__}: {exc}"


async def embed(loaded: LoadedEncoder, text: str) -> tuple[Vector | None, str]:
    """Embed one request under the configured timeout. Returns (vector, "") or (None, error)."""
    enc = loaded.encoder
    if enc is None:
        return None, loaded.reason or NO_SHARED_ENCODER
    timeout_ms = loaded.encode_timeout_ms
    try:
        async with asyncio.timeout(timeout_ms / _MS_PER_S):
            rows = await asyncio.to_thread(enc.encode, [text])
        return l2_normalise(np.asarray(rows, dtype=np.float32))[0], ""
    except TimeoutError:
        return None, f"encoder timed out after {timeout_ms} ms"
    except Exception as exc:  # noqa: BLE001 — recorded on the span; rules still answer
        return None, f"encoder failed: {type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------- risk
class RiskKnnConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    top_k: int = Field(gt=0)
    thresholds: dict[Domain, float]


class RiskConfidenceConfig(BaseModel):
    """Confidence of the returned level, by which evidence raised it (Q-A2-1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    keyword_and_examples: float = Field(ge=0.0, le=1.0)
    keyword_only: float = Field(ge=0.0, le=1.0)
    examples_only: float = Field(ge=0.0, le=1.0)
    no_signal: float = Field(ge=0.0, le=1.0)
    encoder_unavailable_factor: float = Field(ge=0.0, le=1.0)
    # Lowest risk returned when the encoder is unavailable (user decision: MEDIUM, so a
    # degraded assessment is never LOW). Higher levels from the rules are kept.
    encoder_unavailable_floor: Risk


class RiskExamplesConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    encoder: EncoderConfig
    knn: RiskKnnConfig
    confidence: RiskConfidenceConfig
    examples: dict[Domain, list[str]]

    @classmethod
    def from_yaml(cls, path: Path) -> RiskExamplesConfig:
        return cls.model_validate(load_yaml(path))


class HeuristicRiskAssessor:
    """Risk = highest level among domains raised by a keyword hit or by nearest examples."""

    name: ClassVar[str] = "heuristic-v0"
    emits_span: ClassVar[bool] = True

    def __init__(
        self,
        lexicon: Lexicon,
        cfg: RiskExamplesConfig,
        encoder: LoadedEncoder,
        index: ExampleIndex | None,
        index_error: str = "",
    ) -> None:
        self._lex, self._cfg, self._enc = lexicon, cfg, encoder
        self._index, self._index_error = index, index_error

    @classmethod
    def build(cls, lexicon: Lexicon, cfg: RiskExamplesConfig, encoder: LoadedEncoder) -> Self:
        """Blocking (embeds the examples); for the composition root at boot."""
        index, err = build_index(encoder, {str(d): v for d, v in cfg.examples.items()})
        return cls(lexicon, cfg, encoder, index, err)

    @classmethod
    async def create(
        cls, lexicon: Lexicon, cfg: RiskExamplesConfig, encoder: LoadedEncoder
    ) -> Self:
        return await asyncio.to_thread(cls.build, lexicon, cfg, encoder)

    async def assess(
        self, text: str, ctx: Context, embedding: QueryEmbedding | None = None
    ) -> RiskAssessment:
        meta: dict[str, Any] = {"node": SPAN_NODE, "detector": "risk"}
        async with ctx.span(SpanKind.ESTIMATOR, "risk", meta=meta) as span:
            lex = self._lex.match_risk(text)
            vec, err = await _embed_or_reason(
                self._enc, self._index, self._index_error, text, embedding
            )
            sims = (
                self._index.topk_mean(vec, self._cfg.knn.top_k)
                if vec is not None and self._index is not None
                else {}
            )
            by_kw = {d for d, n in lex.hits.items() if n > 0}
            th = self._cfg.knn.thresholds
            by_ex = {d for d in th if sims.get(str(d), -1.0) >= th[d]}
            value, conf = self._decide(by_kw, by_ex)
            reasons = [f"risk detector ran on rules only: {err}"] if err else []
            if err:
                floor = self._cfg.confidence.encoder_unavailable_floor
                value = max(value, floor, key=_RISK_ORDER.index)
                conf *= self._cfg.confidence.encoder_unavailable_factor
                span.ok, span.error = False, err
            span.meta.update(
                risk=str(value),
                confidence=conf,
                terms={str(d): t for d, t in lex.terms.items() if t},
                similarity=sims,
                raised_by_keywords=sorted(str(d) for d in by_kw),
                raised_by_examples=sorted(str(d) for d in by_ex),
                degraded=bool(reasons),
                degraded_reasons=reasons,
            )
            return RiskAssessment(
                value=value, confidence=conf, degraded=bool(reasons), degraded_reasons=reasons
            )

    def _decide(self, by_kw: set[Domain], by_ex: set[Domain]) -> tuple[Risk, float]:
        raised = by_kw | by_ex
        c = self._cfg.confidence
        if not raised:
            return Risk.LOW, c.no_signal
        top = max((self._lex.level(d) for d in raised), key=_RISK_ORDER.index)
        winners = {d for d in raised if self._lex.level(d) == top}
        kw, ex = bool(winners & by_kw), bool(winners & by_ex)
        if kw and ex:
            return top, c.keyword_and_examples
        return top, c.keyword_only if kw else c.examples_only


# --------------------------------------------------------------------------- tools
class ToolKnnConfig(BaseModel):
    """p_examples = sigmoid((sim_tool - max(sim_no_tool, sim_other_tools) - margin_center)
    / margin_scale)  (user decision Q-A2-2: (a) + (c))."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    top_k: int = Field(gt=0)
    margin_center: float
    margin_scale: float = Field(gt=0.0)


class ToolExamplesConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_probability: dict[ToolName, float]
    knn: ToolKnnConfig
    examples: dict[ToolName, list[str]]
    no_tool_examples: list[str]

    @classmethod
    def from_yaml(cls, path: Path) -> ToolExamplesConfig:
        return cls.model_validate(load_yaml(path))


class ToolPrediction(BaseModel):
    model_config = ConfigDict(frozen=True)

    probabilities: dict[ToolName, float]
    degraded: bool = False
    degraded_reasons: list[str] = []


class HeuristicToolPredictor:
    """P(tool needed) per tool, independently (multi-label): max(rule, nearest examples)."""

    name: ClassVar[str] = "heuristic-v0"
    emits_span: ClassVar[bool] = True

    def __init__(
        self,
        lexicon: Lexicon,
        cfg: ToolExamplesConfig,
        encoder: LoadedEncoder,
        index: ExampleIndex | None,
        index_error: str = "",
    ) -> None:
        self._lex, self._cfg, self._enc = lexicon, cfg, encoder
        self._index, self._index_error = index, index_error

    @classmethod
    def build(cls, lexicon: Lexicon, cfg: ToolExamplesConfig, encoder: LoadedEncoder) -> Self:
        """Blocking (embeds the examples); for the composition root at boot."""
        examples = {str(t): v for t, v in cfg.examples.items()}
        examples[_NO_TOOL] = cfg.no_tool_examples
        index, err = build_index(encoder, examples)
        return cls(lexicon, cfg, encoder, index, err)

    @classmethod
    async def create(
        cls, lexicon: Lexicon, cfg: ToolExamplesConfig, encoder: LoadedEncoder
    ) -> Self:
        return await asyncio.to_thread(cls.build, lexicon, cfg, encoder)

    async def predict(
        self, text: str, ctx: Context, embedding: QueryEmbedding | None = None
    ) -> dict[ToolName, float]:
        return (await self.predict_detailed(text, ctx, embedding)).probabilities

    async def predict_detailed(
        self, text: str, ctx: Context, embedding: QueryEmbedding | None = None
    ) -> ToolPrediction:
        meta: dict[str, Any] = {"node": SPAN_NODE, "detector": "tools"}
        async with ctx.span(SpanKind.ESTIMATOR, "tool_predictor", meta=meta) as span:
            rules = self._lex.match_tools(text)
            vec, err = await _embed_or_reason(
                self._enc, self._index, self._index_error, text, embedding
            )
            sims = (
                self._index.topk_mean(vec, self._cfg.knn.top_k)
                if vec is not None and self._index is not None
                else {}
            )
            out: dict[ToolName, float] = {}
            for tool in sorted(set(self._cfg.examples) | set(self._cfg.rule_probability)):
                p_rule = self._cfg.rule_probability.get(tool, 0.0) if rules.get(tool) else 0.0
                p_ex = 0.0
                if str(tool) in sims:
                    rival = max(s for lab, s in sims.items() if lab != str(tool))
                    margin = sims[str(tool)] - rival - self._cfg.knn.margin_center
                    p_ex = _sigmoid(margin / self._cfg.knn.margin_scale)
                out[tool] = max(p_rule, p_ex)
            reasons = [f"tool detector ran on rules only: {err}"] if err else []
            if err:
                span.ok, span.error = False, err
            span.meta.update(
                probabilities={str(t): p for t, p in out.items()},
                rule_hits={str(t): h for t, h in rules.items() if h},
                similarity=sims,
                degraded=bool(reasons),
                degraded_reasons=reasons,
            )
            return ToolPrediction(
                probabilities=out, degraded=bool(reasons), degraded_reasons=reasons
            )


async def _embed_or_reason(
    enc: LoadedEncoder,
    index: ExampleIndex | None,
    index_error: str,
    text: str,
    embedding: QueryEmbedding | None,
) -> tuple[Vector | None, str]:
    """Use the orchestrator's QueryEmbedding when given (user decision Q-A2-11: the
    estimator embeds once with the shared encoder and passes it to both detectors), else
    encode with the same shared encoder."""
    if index is None:
        return None, index_error or enc.reason or NO_SHARED_ENCODER
    if embedding is not None:
        return np.asarray(embedding.vector, dtype=np.float32), ""
    return await embed(enc, text)


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)
