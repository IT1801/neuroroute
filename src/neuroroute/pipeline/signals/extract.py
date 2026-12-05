"""Stage 2: cheap local features of the request → docs/09 `Signals`.

Text features come from regex lists and thresholds in the `signals:` section of
config/base/lexicon.yaml. Risk lexicon hits come from `Lexicon.match_risk`, keyed by docs/09
`Domain` (medical, safety, legal, finance), so `risk_lexicon_hits` always has those four keys
(0 = no hit).

Two parts are injected, because they are not this module's to decide:
- `T0Probe` (cache key, cache lookup, template match) is the T0 reflex gate. Agent 1's
  signals/cache.py owns it, including key normalization (user decision Q-A2-15); at merge
  it needs a small adapter exposing `cache_key`, `lookup` and `template`. Without one,
  `NullT0Probe` is used: key = sha256 of the exact text, no hit, no template.
- `LanguageDetector`. Without one, `ScriptLanguageDetector` (user decision Q-A2-14) maps
  the dominant Unicode script to a coarse code from `signals.scripts`: "latin" is a script,
  not a language; see _language.py.

Contract: never raises for any text. Emits one span, kind=signals, meta.node="signals";
that is the stage's only span (the orchestrator sets its DAG edge via ctx.span_defaults).
Wired since the merge (user decision 2026-12-05): runs on every request after ingest, output
recorded in Trace.signals, never used for routing.
Latency: regex only, well under a millisecond, plus whatever the T0 probe costs.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.core.context import Context
from neuroroute.core.contracts.enums import Domain, SpanKind
from neuroroute.core.contracts.graded import Graded
from neuroroute.core.contracts.request import Request
from neuroroute.core.contracts.signals import Signals
from neuroroute.core.errors import ConfigError
from neuroroute.pipeline.signals._language import ScriptLanguageDetector, ScriptRule
from neuroroute.pipeline.signals.lexicon import Lexicon
from neuroroute.providers.tools.base import load_yaml

SPAN_NODE = "signals"  # DAG UI node id (docs/14)
_SENTENCE_SPLIT = re.compile(r"(?:[.!?;\n]+\s*)")
_FIRST_WORD = re.compile(r"[A-Za-z']+")


class LengthBands(BaseModel):
    """Upper bounds (inclusive) on token_count; anything above `medium` is "long"."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tiny: int = Field(gt=0)
    short: int = Field(gt=0)
    medium: int = Field(gt=0)


class SignalsConfig(BaseModel):
    """The `signals:` section of config/base/lexicon.yaml."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    length_bands: LengthBands
    question_marks: list[str] = Field(min_length=1)
    arithmetic_patterns: list[str]
    temporal_patterns: list[str]
    code_patterns: list[str]
    url_patterns: list[str]
    imperative_verbs: list[str]
    scripts: list[ScriptRule] = Field(min_length=1)

    @classmethod
    def from_yaml(cls, path: Path) -> SignalsConfig:
        return cls.model_validate(load_yaml(path)["signals"])


class T0Probe(Protocol):
    def cache_key(self, text: str) -> str: ...
    async def lookup(self, key: str, ctx: Context) -> bool: ...
    async def template(self, text: str, ctx: Context) -> Graded[str] | None: ...


class NullT0Probe:
    """No T0 gate wired: exact-text sha256 key, never a hit, never a template."""

    def cache_key(self, text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    async def lookup(self, key: str, ctx: Context) -> bool:
        return False

    async def template(self, text: str, ctx: Context) -> Graded[str] | None:
        return None


class LanguageDetector(Protocol):
    def detect(self, text: str) -> str:
        """An ISO 639-1 code, a coarse script name ("latin", "cyrillic" …) or "und"."""
        ...


def _compile(patterns: list[str], label: str) -> re.Pattern[str] | None:
    if not patterns:
        return None
    try:
        return re.compile("|".join(f"(?:{p})" for p in patterns), re.IGNORECASE)
    except re.error as exc:
        raise ConfigError(f"signals.{label}: bad pattern: {exc}") from exc


class SignalExtractor:
    _RISK_DOMAINS = (Domain.MEDICAL, Domain.SAFETY, Domain.LEGAL, Domain.FINANCE)

    def __init__(
        self,
        lexicon: Lexicon,
        cfg: SignalsConfig,
        t0: T0Probe | None = None,
        language: LanguageDetector | None = None,
    ) -> None:
        self._lex, self._cfg = lexicon, cfg
        self._t0: T0Probe = t0 if t0 is not None else NullT0Probe()
        self._lang: LanguageDetector = (
            language if language is not None else ScriptLanguageDetector(cfg.scripts)
        )
        self._arith = _compile(cfg.arithmetic_patterns, "arithmetic_patterns")
        self._temporal = _compile(cfg.temporal_patterns, "temporal_patterns")
        self._code = _compile(cfg.code_patterns, "code_patterns")
        self._url = _compile(cfg.url_patterns, "url_patterns")
        self._verbs = {v.lower() for v in cfg.imperative_verbs}

    def _band(self, tokens: int) -> Literal["tiny", "short", "medium", "long"]:
        b = self._cfg.length_bands
        if tokens <= b.tiny:
            return "tiny"
        if tokens <= b.short:
            return "short"
        return "medium" if tokens <= b.medium else "long"

    def _imperatives(self, text: str) -> int:
        n = 0
        for sentence in _SENTENCE_SPLIT.split(text):
            m = _FIRST_WORD.search(sentence)
            if m is not None and m.start() == len(sentence) - len(sentence.lstrip()):
                n += m.group(0).lower() in self._verbs
        return n

    async def extract(self, request: Request, ctx: Context) -> Signals:
        start = ctx.clock.monotonic_ms()
        text = request.text
        meta = {"node": SPAN_NODE}
        async with ctx.span(SpanKind.SIGNALS, "signals", meta=meta) as span:
            risk = self._lex.match_risk(text)
            hits = {d: risk.hits.get(d, 0) for d in self._RISK_DOMAINS}
            terms: list[str] = []
            for d in self._RISK_DOMAINS:
                terms += [t for t in risk.terms.get(d, []) if t not in terms]
            key = self._t0.cache_key(text)
            hit = await self._t0.lookup(key, ctx)
            template = await self._t0.template(text, ctx)
            sig = Signals(
                token_count=request.token_count,
                char_count=len(text),
                length_band=self._band(request.token_count),
                language=self._lang.detect(text),
                has_question_mark=any(q in text for q in self._cfg.question_marks),
                has_arithmetic=bool(self._arith and self._arith.search(text)),
                has_temporal_reference=bool(self._temporal and self._temporal.search(text)),
                has_code_markers=bool(self._code and self._code.search(text)),
                has_url=bool(self._url and self._url.search(text)),
                imperative_count=self._imperatives(text),
                risk_lexicon_hits=hits,
                risk_lexicon_terms=terms,
                cache_key=key,
                cache_hit=hit,
                template_match=template,
                extraction_ms=ctx.clock.monotonic_ms() - start,
            )
            span.cache_hit = hit
            # Compact for the DAG UI's signals node; the full Signals go to Trace.signals.
            flags = {
                "question": sig.has_question_mark,
                "arithmetic": sig.has_arithmetic,
                "temporal": sig.has_temporal_reference,
                "code": sig.has_code_markers,
                "url": sig.has_url,
            }
            span.meta.update(
                risk_lexicon_hits={str(d): n for d, n in hits.items() if n},
                language=sig.language,
                length_band=sig.length_band,
                flags=[k for k, v in flags.items() if v],
                template=template.value if template is not None else None,
            )
            return sig
