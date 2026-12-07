"""Exact-match grading for the public eval set (D-037): GSM8K numbers, ARC letters.

The prompt asks for a final line ("The answer is <number>." / the option letter). The
grader reads the LAST "answer is X" in the reply; failing that, the last number (GSM8K)
or a reply that is only a letter / starts with one (ARC). Nothing found -> 0.0, recorded
as `no answer found` so extraction failures are visible in the report.
"""

from __future__ import annotations

import re

_NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"
_ANSWER_NUM = re.compile(r"answer\s+is\s*:?\s*\**\s*(" + _NUM + ")", re.IGNORECASE)
_ANY_NUM = re.compile(_NUM)
_BOXED = re.compile(r"\\boxed\{\s*(" + _NUM + r")\s*\}")
# "answer is C", "correct option is:\n\nC. 3000 N", "the choice is (B)"
_ANSWER_LETTER = re.compile(
    r"(?:answer|option|choice)\s+is\s*:?\s*\**\s*\(?([A-E1-5])\)?\b", re.IGNORECASE
)
# "... is:\n\nB. neutralize the solution": a colon, then an option line.
_IS_COLON_LINE = re.compile(r"\bis\s*:\s*\n\s*\**\(?([A-E1-5])\)?[.):*]")
# A reply that starts with the option: "C", "C.", "(C)", "**C**", "C: ...". Not "A car ...".
_LEAD_LETTER = re.compile(r"^\s*\**\(?([A-E1-5])\)?(?:[.):*]|\s*$)")
NO_ANSWER = "no answer found"


def _num(s: str) -> float | None:
    try:
        return float(s.replace(",", "").replace("$", ""))
    except ValueError:
        return None


def extract_number(text: str) -> float | None:
    for pat in (_ANSWER_NUM, _BOXED):
        hits = pat.findall(text)
        if hits:
            return _num(hits[-1])
    hits = _ANY_NUM.findall(text)
    return _num(hits[-1]) if hits else None


def extract_letter(text: str) -> str | None:
    for pat in (_ANSWER_LETTER, _IS_COLON_LINE):
        hits = pat.findall(text)
        if hits:
            return str(hits[-1]).upper()
    m = _LEAD_LETTER.match(text)
    return m.group(1).upper() if m else None


def grade_exact(kind: str, gold: str, text: str) -> tuple[float, str]:
    """(score 1.0 / 0.0, note). `kind` is "number" or "letter"."""
    if kind == "number":
        got_n, want = extract_number(text), _num(gold)
        if got_n is None:
            return 0.0, NO_ANSWER
        return (1.0 if want is not None and abs(got_n - want) < 1e-9 else 0.0), f"got {got_n:g}"
    got = extract_letter(text)
    if got is None:
        return 0.0, NO_ANSWER
    return (1.0 if got == gold.strip().upper() else 0.0), f"got {got}"
