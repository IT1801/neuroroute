"""Enums shared by every stage (docs/09 § Enums).

Additions beyond docs/09 (listed in the Agent-1 report):
- `SpanKind.MODALITY`, `CACHE`, `ESCALATION`: the DAG UI (docs/14) already draws these.
- (Modality.VIDEO is NOT added: the user declined it; video attachments travel as
  Modality.IMAGE with a video/* mime.)
- `Domain.SAFETY` (user decision).
- `RunMode`: live (OpenRouter) vs replay (SPROUT's stored answers).
- `RouterVersion`: v1 = our trained router + LLM verifier; v2 = Jev routes and verifies
  (D-036). Chosen per request in the API.
- `TierField`: `Tier` stays an IntEnum for ordinal comparison but serialises as "T0".."T3",
  the form the UI and the trace readers expect.
"""

from __future__ import annotations

from enum import IntEnum, StrEnum
from typing import Annotated, Any

from pydantic import BeforeValidator, PlainSerializer


class Tier(IntEnum):
    T0 = 0
    T1 = 1
    T2 = 2
    T3 = 3


def _parse_tier(v: Any) -> Any:
    if isinstance(v, str) and v in Tier.__members__:
        return Tier[v]
    return v


TierField = Annotated[
    Tier, BeforeValidator(_parse_tier), PlainSerializer(lambda t: t.name, return_type=str)
]


class RouterVersion(StrEnum):
    V1 = "v1"
    V2 = "v2"


class Difficulty(StrEnum):
    TRIVIAL = "trivial"
    SIMPLE = "simple"
    MODERATE = "moderate"
    HARD = "hard"
    EXPERT = "expert"


class Risk(StrEnum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Domain(StrEnum):
    GENERAL = "general"
    CODE = "code"
    MATH = "math"
    LEGAL = "legal"
    MEDICAL = "medical"
    FINANCE = "finance"
    SAFETY = "safety"  # self-harm / safety; a HIGH-risk domain (user decision)
    OTHER = "other"


class Modality(StrEnum):
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"


class ToolName(StrEnum):
    CALCULATOR = "calculator"
    CLOCK = "clock"
    WEB_SEARCH = "web_search"
    DOC_SEARCH = "doc_search"
    HTTP_GET = "http_get"
    CODE_EXEC = "code_exec"


class SpanKind(StrEnum):
    INGEST = "ingest"
    MODALITY = "modality"
    SIGNALS = "signals"
    CACHE = "cache"
    ESTIMATOR = "estimator"
    PLANNER = "planner"
    MODEL = "model"
    TOOL = "tool"
    VERIFIER = "verifier"
    CONFIDENCE = "confidence"
    ESCALATION = "escalation"


class Status(StrEnum):
    OK = "ok"
    LOW_CONFIDENCE = "low_confidence"  # abstained
    # FAIL at the top tier with tiers.yaml top_tier_fail = flag (D-032): the answer is
    # returned, marked as not verified. Not an abstention; never cached.
    UNVERIFIED = "unverified"
    BUDGET_EXHAUSTED = "budget_exhausted"
    ESCALATION_LIMIT = "escalation_limit"
    NO_IMPROVEMENT = "no_improvement"
    ERROR = "error"


class RunMode(StrEnum):
    LIVE = "live"  # real OpenRouter calls
    REPLAY = "replay"  # SPROUT's stored answers; latency is ESTIMATED


class LatencySource(StrEnum):
    """How a span's duration_ms was obtained. Replay model spans are ESTIMATED."""

    MEASURED = "measured"
    ESTIMATED = "estimated"


class VerdictLabel(StrEnum):
    PASS = "PASS"  # noqa: S105 — a verdict label, not a credential
    FAIL = "FAIL"
