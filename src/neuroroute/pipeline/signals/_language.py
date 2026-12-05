"""Script-based language heuristic for `Signals.language` (user decision Q-A2-14).

Counts the request's letters per Unicode script (ranges from the `signals.scripts` table
in config/base/lexicon.yaml, DRAFT) and returns the `code` of the dominant script:

- an ISO 639-1 code only where the script trivially pins down the language
  (Hangul → "ko", Thai → "th", Greek → "el", Tamil → "ta" …);
- otherwise a coarse script name: "latin" means Latin *script* (English, Spanish,
  Indonesian … are not told apart), likewise "cyrillic", "arabic", "devanagari", "han";
- "und" when the text has no letters from any listed script.

A script entry may `absorb` other scripts: when it is present at all, their letters count
towards it. Japanese uses this (kana absorbs Han, since Japanese text mixes kanji and kana;
Han without kana stays "han").

This deviates from docs/09's "ISO 639-1" for `Signals.language` by design: a script is
all this heuristic can know. Pure CPU, linear in the text length.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.core.errors import ConfigError

UNDETERMINED = "und"


class ScriptRule(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    code: str
    ranges: list[tuple[int, int]] = Field(min_length=1)  # inclusive code-point ranges
    absorbs: list[str] = []  # names of scripts counted towards this one when it is present


class ScriptLanguageDetector:
    def __init__(self, scripts: list[ScriptRule]) -> None:
        self._rules = scripts
        names = {r.name for r in scripts}
        for r in scripts:
            unknown = set(r.absorbs) - names
            if unknown:
                raise ConfigError(f"script {r.name!r} absorbs unknown scripts {sorted(unknown)}")

    def _script_of(self, cp: int) -> str | None:
        for r in self._rules:
            for lo, hi in r.ranges:
                if lo <= cp <= hi:
                    return r.name
        return None

    def detect(self, text: str) -> str:
        counts: dict[str, int] = {}
        for ch in text:
            if not ch.isalpha():
                continue
            name = self._script_of(ord(ch))
            if name is not None:
                counts[name] = counts.get(name, 0) + 1
        if not counts:
            return UNDETERMINED
        totals = dict(counts)
        for r in self._rules:
            if counts.get(r.name):
                for other in r.absorbs:
                    totals[r.name] += totals.pop(other, 0)
        best = max(totals, key=lambda n: totals[n])
        return next(r.code for r in self._rules if r.name == best)
