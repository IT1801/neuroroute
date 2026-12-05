"""T0 reflex probe: greeting templates and the exact-match answer cache (docs/03 § T0).

- Templates: fixed replies for greetings/thanks (tiers.yaml `t0.templates`). No model call.
- Answer cache: JSONL on disk (tiers.yaml `t0.cache.path_template`, one file per run mode).
  Key = normalised query text (tiers.yaml `t0.normalise`). Only answers that got a
  verifier PASS are written (the orchestrator enforces that; `store` trusts its caller).
- Risk (user decision Q-A1-11): answers whose risk is HIGH/CRITICAL (or unknown) are never
  cached, and an entry is only served if it records a risk outside that set. The probe runs
  before the estimator, so the stored risk is what protects the hit path.
- Requests with attachments never hit T0: the key is text only, so an image question
  would otherwise be answered from a text-only cache entry.

State (the loaded cache) lives on the instance; one instance per runtime, no module state.
"""

from __future__ import annotations

import asyncio
import json
import unicodedata
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from neuroroute.core.config import NormaliseConfig, T0Config, TemplateIntent
from neuroroute.core.context import Context
from neuroroute.core.contracts.enums import Risk
from neuroroute.core.contracts.graded import Graded
from neuroroute.core.contracts.signals import GateResult
from neuroroute.core.errors import ConfigError


def normalise(text: str, cfg: NormaliseConfig) -> str:
    s = unicodedata.normalize(cfg.unicode_form, text)
    if cfg.casefold:
        s = s.casefold()
    if cfg.collapse_whitespace:
        s = " ".join(s.split())
    return s.strip(cfg.strip_chars)


class CacheEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    key: str
    query: str
    answer: str
    tier_path: list[str]
    verifier_model: str
    verifier_reason: str
    mode: str
    risk: str | None = None  # risk at store time; entries without one are never served
    request_id: str
    created_at: float  # epoch ms


class TemplateMatcher:
    def __init__(self, templates: list[TemplateIntent], norm: NormaliseConfig) -> None:
        self._by_phrase: dict[str, TemplateIntent] = {}
        for t in templates:
            for p in t.phrases:
                k = normalise(p, norm)
                if k in self._by_phrase and self._by_phrase[k].intent != t.intent:
                    raise ConfigError(f"t0.templates: phrase {p!r} is in two intents")
                self._by_phrase[k] = t
        self._norm = norm

    def match(self, text: str) -> TemplateIntent | None:
        return self._by_phrase.get(normalise(text, self._norm))


class AnswerCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._entries: dict[str, CacheEntry] | None = None
        self._lock = asyncio.Lock()

    def _load(self) -> dict[str, CacheEntry]:
        out: dict[str, CacheEntry] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    e = CacheEntry.model_validate(json.loads(line))
                    out[e.key] = e  # later entries win
        return out

    async def lookup(self, key: str) -> CacheEntry | None:
        async with self._lock:
            if self._entries is None:
                self._entries = await asyncio.to_thread(self._load)
            return self._entries.get(key)

    async def store(self, entry: CacheEntry) -> None:
        async with self._lock:
            if self._entries is None:
                self._entries = await asyncio.to_thread(self._load)
            self._entries[entry.key] = entry
            await asyncio.to_thread(self._append, entry.model_dump_json() + "\n")

    def _append(self, line: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line)


class ReflexProbe:
    """The T0 gate. `probe()` never raises for a miss; it returns GateResult(hit=None)."""

    def __init__(self, cfg: T0Config, cache: AnswerCache | None, blocked_risks: list[Risk]) -> None:
        self.cfg = cfg
        self.blocked = {r.value for r in blocked_risks}
        self.templates = TemplateMatcher(cfg.templates, cfg.normalise)
        self.cache = cache if cfg.cache.enabled else None

    def key(self, text: str) -> str:
        return normalise(text, self.cfg.normalise)

    async def probe(self, text: str, has_attachments: bool) -> GateResult:
        key = self.key(text)
        if has_attachments:
            return GateResult(cache_key=key)
        t = self.templates.match(text)
        if t is not None:
            return GateResult(cache_key=key, hit="template", intent=t.intent, text=t.reply)
        if self.cache is not None:
            e = await self.cache.lookup(key)
            if e is not None and self.servable_risk(e.risk):
                return GateResult(
                    cache_key=key, hit="cache", text=e.answer, source_tier_path=e.tier_path
                )
        return GateResult(cache_key=key)

    def servable_risk(self, risk: str | None) -> bool:
        return risk is not None and risk not in self.blocked

    def cacheable(self, has_attachments: bool) -> bool:
        return self.cache is not None and not (self.cfg.cache.text_only and has_attachments)


class ReflexT0Probe:
    """Agent 2's `T0Probe` (pipeline/signals/extract.py) over this module's ReflexProbe, so
    signal extraction uses the same key normalisation, cache and templates as the T0 gate
    (user decision Q-A2-15). Read-only: never stores.

    - cache_key: `ReflexProbe.key` (tiers.yaml `t0.normalise`).
    - lookup: True only for an entry the gate would serve (its stored risk is servable).
    - template: the matched intent with confidence 1.0 (exact normalised phrase match).
    """

    def __init__(self, probe: ReflexProbe) -> None:
        self._probe = probe

    def cache_key(self, text: str) -> str:
        return self._probe.key(text)

    async def lookup(self, key: str, ctx: Context) -> bool:
        cache = self._probe.cache
        if cache is None:
            return False
        e = await cache.lookup(key)
        return e is not None and self._probe.servable_risk(e.risk)

    async def template(self, text: str, ctx: Context) -> Graded[str] | None:
        t = self._probe.templates.match(text)
        return None if t is None else Graded[str](value=t.intent, confidence=1.0)
