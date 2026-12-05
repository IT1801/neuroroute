"""LIVE-mode LLM judge: the frozen training/configs/judge_prompt.md, one answer per call.

Same prompt and model as training/live_check.py (user decision), so live benchmark scores
and the earlier live check are on one scale. The judge sees question, reference and
answer, never which policy produced the answer.
"""

from __future__ import annotations

import json
import re

from bench.live import LiveClient
from bench.settings import BenchConfig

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
        rec = await self.client.chat(
            j.model,
            self.render(question, reference, answer),
            j.max_tokens,
            (j.price_in_per_mtok, j.price_out_per_mtok),
        )
        if not rec.cached:
            self.spent_usd += rec.cost_usd or 0.0
        if not rec.ok:
            return None, f"judge call failed: {rec.error}"
        s = parse_score(rec.text)
        return s, "" if s is not None else "judge reply had no correctness_score"
