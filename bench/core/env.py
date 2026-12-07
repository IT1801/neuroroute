"""Per-run state passed to every policy (docs/06 rule 4: no globals)."""

from __future__ import annotations

from dataclasses import dataclass

from bench.core.contracts import StoredAnswer
from bench.core.settings import BenchConfig, Mode, ModelsConfig
from bench.runners.judge import Judge
from bench.runners.live import LiveClient


@dataclass
class RunEnv:
    cfg: BenchConfig
    models: ModelsConfig
    mode: Mode
    client: LiveClient | None = None
    judge: Judge | None = None

    def role_for(self, tier: str) -> str:
        return self.models.tiers[tier]

    def tokens_out(self, a: StoredAnswer) -> tuple[int, bool]:
        """Stored output tokens capped at live.answer_max_tokens, and whether capping applied.

        SPROUT's stored answers include runaway generations up to 8196 tokens; LIVE calls
        stop at answer_max_tokens, so REPLAY costs and latencies use the same cap (Q-A4-6).
        """
        cap = self.cfg.live.answer_max_tokens
        return min(a.tokens_out, cap), a.tokens_out > cap

    def stored_usd(self, role: str, a: StoredAnswer) -> float:
        return self.models.usd(role, a.tokens_in, self.tokens_out(a)[0])

    def estimated_ms(self, role: str, a: StoredAnswer) -> float:
        """ESTIMATED latency of a stored answer: ttft + capped out_tokens / throughput.

        Speeds come from config/base/models.yaml role `latency` (one set, shared with the
        pipeline's replay client)."""
        lat = self.models.roles[role].latency
        return lat.ttft_ms + self.tokens_out(a)[0] / lat.output_tokens_per_s * 1000

    def stored_key_for_model(self, model: str) -> str | None:
        """Key into BenchItem.stored for a models.yaml model id (tiers first, then verifier)."""
        for t in self.cfg.tiers:
            if self.models.tier_role(t).model == model:
                return t
        v = self.models.roles.get("verifier")
        return "verifier" if v is not None and v.model == model else None

    def require_live(self) -> tuple[LiveClient, Judge]:
        if self.client is None or self.judge is None:
            raise RuntimeError("live mode needs a LiveClient and a Judge")
        return self.client, self.judge


def text_matches(a: StoredAnswer, text: str) -> bool:
    """Fallback check only: does the response text equal the stored answer's text?"""
    return a.text is not None and a.text.strip() == text.strip()
