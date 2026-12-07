"""Ground-truth exact-match correctness for SPROUT sources with a checkable final answer.

  lighteval/MATH       last \\boxed{...} in the answer == last \\boxed{...} in the gold solution
                       (no \\boxed: the last number in the answer's tail vs a numeric gold answer)
  TIGER-Lab/MMLU-Pro   the option letter the answer commits to == the gold letter

Returns None when the answer cannot be checked; callers fall back to the judge score.
Measured against SPROUT's judge on the label audit (2026-12-05): >= 92% agreement.
"""

from __future__ import annotations

import re
from collections.abc import Callable

_TAIL_CHARS = 200  # numeric fallback looks only at the answer's final characters


def last_boxed(s: str) -> str | None:
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j = s.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(s)):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                return s[j + 1 : k]
    return None


def norm_math(x: str) -> str:
    x = x.replace("\\left", "").replace("\\right", "").replace("\\!", "").replace("\\,", "")
    x = x.replace("dfrac", "frac").replace("tfrac", "frac")
    x = x.replace("^\\circ", "").replace("^{\\circ}", "")
    x = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", x)
    x = x.replace("$", "").replace(" ", "").rstrip(".").lower()
    return re.sub(r"^([a-z])=", "", x)  # "x=5" -> "5"


def math_correct(ans: str, gold: str) -> bool | None:
    g, a = last_boxed(gold), last_boxed(ans)
    if g is None:
        return None
    if a is not None:
        return norm_math(a) == norm_math(g)
    gn = norm_math(g)
    if not re.fullmatch(r"-?\d+(\.\d+)?", gn):
        return None
    nums = re.findall(r"-?\d+(?:\.\d+)?", ans[-_TAIL_CHARS:].replace(",", ""))
    return bool(nums) and float(nums[-1]) == float(gn)


_LETTER_PATTERNS = [
    r"answer is\s*:?\s*\**\(?([A-J])\)?",
    r"answer\s*:\s*\**\(?([A-J])\)?",
    r"\*\*\(?([A-J])\)?[:.)\s]",
    r"^\(?([A-J])\)[:.\s]",
    r"\(([A-J])\)",
]


def mmlu_letter(ans: str) -> str | None:
    for p in _LETTER_PATTERNS:
        m = re.findall(p, ans, flags=re.IGNORECASE | re.MULTILINE)
        if m:
            return str(m[-1]).upper()
    return None


def mmlu_correct(ans: str, gold: str) -> bool | None:
    g = re.match(r"\s*([A-J])\s*:", gold)
    if not g:
        return None
    a = mmlu_letter(ans)
    return None if a is None else a == g.group(1)


CHECKERS: dict[str, Callable[[str, str], bool | None]] = {
    "lighteval/MATH": math_correct,
    "TIGER-Lab/MMLU-Pro": mmlu_correct,
}
