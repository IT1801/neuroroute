"""Keyword and regex rules over the request text: risk domains and tool needs.

Rules come from config/base/lexicon.yaml. Matching is case-insensitive. A literal `term`
matches as a whole word or phrase (any whitespace between the words of a phrase); a
`pattern` is a regular expression used as written. Pure, synchronous, sub-millisecond:
no I/O, no model.

Risk domains are docs/09 `Domain` values (user decision Q-A2-3): medical, safety, legal,
finance; `RiskLexiconMatch.hits` has the shape of `Signals.risk_lexicon_hits`.

The output keeps the matched strings, because the trace must say *why* a request was
routed up ("matched 'ibuprofen' in the medical lexicon", docs/09 `risk_lexicon_terms`).
"""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from neuroroute.core.contracts.enums import Domain, Risk, ToolName
from neuroroute.core.errors import ConfigError
from neuroroute.providers.tools.base import load_yaml


class RiskDomainRules(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    level: Risk
    terms: list[str] = []
    patterns: list[str] = []


class ToolRules(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    terms: list[str] = []
    patterns: list[str] = []


class LexiconConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    risk: dict[Domain, RiskDomainRules]
    tools: dict[ToolName, ToolRules]

    @classmethod
    def from_yaml(cls, path: Path) -> LexiconConfig:
        data = load_yaml(path)
        # The `signals:` section belongs to signals/extract.py (SignalsConfig).
        return cls.model_validate({k: data[k] for k in ("risk", "tools") if k in data})


class RiskLexiconMatch(BaseModel):
    model_config = ConfigDict(frozen=True)

    hits: dict[Domain, int]  # domain -> number of matches (0 for no match)
    terms: dict[Domain, list[str]]  # domain -> matched text, in order, de-duplicated


class _Matcher:
    def __init__(self, terms: list[str], patterns: list[str], label: str) -> None:
        parts = [_term_regex(t) for t in sorted(terms, key=len, reverse=True)]
        parts += [f"(?:{p})" for p in patterns]
        try:
            self._re = re.compile("|".join(parts), re.IGNORECASE) if parts else None
        except re.error as exc:
            raise ConfigError(f"lexicon {label}: bad pattern: {exc}") from exc

    def find(self, text: str) -> list[str]:
        if self._re is None:
            return []
        return [m.group(0) for m in self._re.finditer(text) if m.group(0)]


def _term_regex(term: str) -> str:
    words = [re.escape(w) for w in term.split()]
    return r"(?<![\w])" + r"\s+".join(words) + r"(?![\w])"


def _dedupe(items: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for s in items:
        seen.setdefault(s.lower(), None)
    return list(seen)


class Lexicon:
    def __init__(self, cfg: LexiconConfig) -> None:
        self.cfg = cfg
        self._risk = {d: _Matcher(r.terms, r.patterns, f"risk.{d}") for d, r in cfg.risk.items()}
        self._tools = {t: _Matcher(r.terms, r.patterns, f"tools.{t}") for t, r in cfg.tools.items()}

    def level(self, domain: Domain) -> Risk:
        return self.cfg.risk[domain].level

    def match_risk(self, text: str) -> RiskLexiconMatch:
        found = {d: m.find(text) for d, m in self._risk.items()}
        return RiskLexiconMatch(
            hits={d: len(v) for d, v in found.items()},
            terms={d: _dedupe(v) for d, v in found.items()},
        )

    def match_tools(self, text: str) -> dict[ToolName, list[str]]:
        """Tool -> matched rule text (empty list when no rule fired), for configured tools."""
        return {t: _dedupe(m.find(text)) for t, m in self._tools.items()}
