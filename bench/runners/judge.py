"""LIVE-mode LLM judge: the frozen training/configs/judge_prompt.md, one answer per call.

Same prompt and model as training/experiments/live_check.py (user decision), so live
benchmark scores and the earlier live check are on one scale. The judge sees question, reference and
answer, never which policy produced the answer. max_tokens is higher than live_check's and an
empty reply is retried (D-025, live evaluation).
"""

from __future__ import annotations

import json
import re

from bench.core.contracts import BenchItem
from bench.core.settings import BenchConfig
from bench.runners.live import LiveClient
from bench.scoring.exact import NO_ANSWER, grade_exact

_SCORE_RE = re.compile(r'"correctness_score"\s*:\s*([0-9.]+)')


def parse_score(text: str) -> float | None:
    """The judge's correctness_score in [0, 1], or None when the reply is unusable."""
    try:
        v = float(json.loads(text.strip().strip("`").removeprefix("json"))["correctness_score"])
    except (ValueError, KeyError, TypeError):
        m = _SCORE_RE.search(text)
        if not m:
            return None
        v = float(m.group(1))
    return v if 0.0 <= v <= 1.0 else None


class Judge:
    def __init__(self, cfg: BenchConfig, client: LiveClient) -> None:
        self.cfg = cfg
        self.client = client
        self.template = cfg.repo_path(cfg.judge.prompt_path).read_text()
        self.spent_usd = 0.0

    def render(self, question: str, reference: str, answer: str) -> str:
        return (
            self.template.replace("{question}", question)
            .replace("{reference}", reference)
            .replace("{answer}", answer)
        )

    async def score(self, question: str, reference: str, answer: str) -> tuple[float | None, str]:
        """(score, error). Never raises; score is None when the judge call or parse fails."""
        j = self.cfg.judge
        prompt = self.render(question, reference, answer)
        price = (j.price_in_per_mtok, j.price_out_per_mtok)
        rec = await self.client.chat(j.model, prompt, j.max_tokens, price)
        if not rec.cached:
            self.spent_usd += rec.cost_usd or 0.0
        # An empty reply (seen in the live pilot) is re-sent up to `judge.empty_retries` times
        # (user decision 2026-12-05); still empty afterwards -> unscored, reported as such.
        for _ in range(j.empty_retries):
            if not (rec.ok and not rec.text.strip()):
                break
            rec = await self.client.chat(j.model, prompt, j.max_tokens, price, refresh=True)
            self.spent_usd += rec.cost_usd or 0.0
        if not rec.ok:
            return None, f"judge call failed: {rec.error}"
        s = parse_score(rec.text)
        return s, "" if s is not None else "judge reply had no correctness_score"


async def grade(judge: Judge, item: BenchItem, answer: str) -> tuple[float | None, str]:
    """(score, note) for a LIVE answer: exact match when the item says so (D-037), else
    the judge. For exact match the note is the extracted answer, not an error."""
    if item.grading == "judge":
        return await judge.score(item.prompt, item.golden_answer or "", answer)
    score, note = grade_exact(item.grading, item.golden_answer or "", answer)
    return score, "" if note != NO_ANSWER else note
