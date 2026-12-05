"""Rule-based VisionRouter: which vision tier and image detail a VISION-route request gets.

User decision: default T2 (gpt-4o-mini) with detail "low"; T3 (gpt-4o) with detail
"high" when risk is high, or when the question needs charts / counting / spatial
reasoning (keyword rules). Escalation after a verifier FAIL is the escalation stage's
job, not this router's. T1 is never returned: the small model is text-only.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from neuroroute.core.context import Context
from neuroroute.core.contracts.enums import Risk, SpanKind, Tier
from neuroroute.core.contracts.graded import Graded
from neuroroute.core.contracts.plan import VisionChoice
from neuroroute.core.contracts.request import Request
from neuroroute.core.errors import ConfigError

_SECTION = "vision_router"
_VISION_TIERS = frozenset({Tier.T2, Tier.T3})
_NODE_FOR_TIER = {Tier.T2: "vision_medium", Tier.T3: "vision_large"}


class VisionRouterConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    default_tier: Tier
    default_detail: Literal["low", "high"]
    escalated_tier: Tier
    escalated_detail: Literal["low", "high"]
    escalate_risk_levels: frozenset[Risk]
    uncertain_risk_confidence_below: float | None = None
    force_tier_hint: str
    keywords: dict[str, list[str]]

    @field_validator("default_tier", "escalated_tier", mode="before")
    @classmethod
    def _tier_name(cls, v: object) -> object:
        return Tier[v] if isinstance(v, str) else v

    @field_validator("default_tier", "escalated_tier")
    @classmethod
    def _vision_capable(cls, v: Tier) -> Tier:
        if v not in _VISION_TIERS:
            raise ValueError(f"{v.name} has no vision model; use T2 or T3")
        return v


def load_vision_router_config(path: Path) -> VisionRouterConfig:
    """Read the `vision_router:` section of a modality YAML. Raises ConfigError."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return VisionRouterConfig.model_validate(raw[_SECTION])
    except (OSError, KeyError, TypeError, yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(f"invalid vision_router config in {path}: {exc}") from exc


def _compile(keywords: dict[str, list[str]]) -> list[tuple[str, re.Pattern[str]]]:
    out = []
    for group, words in keywords.items():
        if not words:
            continue
        alt = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
        out.append((group, re.compile(rf"\b(?:{alt})\b", re.IGNORECASE)))
    return out


class RuleVisionRouter:
    """Deterministic, local, sub-millisecond. Never raises after construction."""

    def __init__(self, cfg: VisionRouterConfig) -> None:
        self._cfg = cfg
        self._patterns = _compile(cfg.keywords)

    def _base(self, request: Request, risk: Graded[Risk], extra_text: str | None) -> VisionChoice:
        cfg = self._cfg
        high = VisionChoice(tier=cfg.escalated_tier, detail=cfg.escalated_detail, reason="")
        if risk.value in cfg.escalate_risk_levels:
            return high.model_copy(update={"reason": f"risk={risk.value.value}"})
        floor = cfg.uncertain_risk_confidence_below
        if floor is not None and risk.confidence < floor:
            reason = f"risk confidence {risk.confidence:.2f} < {floor} (routes up, D-004)"
            return high.model_copy(update={"reason": reason})
        # Q-A3-9: the question text, then ASR transcripts (never OCR text).
        for where, text in (("question", request.text), ("transcript", extra_text or "")):
            for group, pattern in self._patterns:
                m = pattern.search(text)
                if m:
                    reason = f"{where} needs {group} reasoning (matched '{m.group(0)}')"
                    return high.model_copy(update={"reason": reason})
        return VisionChoice(
            tier=cfg.default_tier,
            detail=cfg.default_detail,
            reason=f"default: risk={risk.value.value}, no chart/counting/spatial cue",
        )

    def _decide(
        self, request: Request, risk: Graded[Risk], extra_text: str | None = None
    ) -> VisionChoice:
        """Rules, then the client hint, which may only raise the tier (Q-A3-10)."""
        choice = self._base(request, risk, extra_text)
        hint = request.client_hints.get(self._cfg.force_tier_hint)
        if hint is None:
            return choice
        forced = Tier.__members__.get(hint.strip().upper())
        if forced is None or forced <= choice.tier:
            return choice.model_copy(
                update={"reason": f"{choice.reason}; hint {hint!r} ignored (never lowers)"}
            )
        if forced is not self._cfg.escalated_tier:
            return choice.model_copy(
                update={"reason": f"{choice.reason}; hint {hint!r} ignored (no vision model)"}
            )
        return VisionChoice(
            tier=self._cfg.escalated_tier,
            detail=self._cfg.escalated_detail,
            reason=f"client hint {self._cfg.force_tier_hint}={hint} (was: {choice.reason})",
        )

    async def choose(
        self,
        request: Request,
        risk: Graded[Risk],
        ctx: Context,
        extra_text: str | None = None,
    ) -> VisionChoice:
        """`extra_text`: ASR transcripts (`IngestResult.transcript_text()`), scanned for the
        same keywords as the question. Never pass OCR text."""
        async with ctx.span(SpanKind.PLANNER, "vision_router", meta={"node": "planner"}) as span:
            choice = self._decide(request, risk, extra_text)
            span.meta.update(
                target_node=_NODE_FOR_TIER[choice.tier],
                tier=choice.tier.name,
                detail=choice.detail,
                reason=choice.reason,
            )
            return choice
