"""Per-policy metrics with bootstrap CIs, from per-item outcomes.

Quality rules (stated in every report):
  * headline quality scores an abstention as 0 (user decision, Q-A4-3);
  * a second column, "abstentions judged", grades the answer an abstaining request
    returned anyway, like any other answer;
  * other unscored items (call error, judge failure, no stored answer for the answering
    model) are excluded from both and counted in `n_unscored`;
  * pass = score >= `quality.pass_threshold`.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from pydantic import BaseModel, ConfigDict

from bench.core.contracts import ItemOutcome
from bench.core.settings import BenchConfig
from bench.core.stats import Estimate, Stat, bootstrap, mean_stat, paired_delta, pct_stat


class SourceQuality(BaseModel):
    model_config = ConfigDict(frozen=True)

    n: int
    mean_score: float | None
    pass_rate: float | None


class PolicySummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    policy: str
    n: int
    n_scored: int
    n_unscored: int
    mean_score: Estimate  # headline: abstention = 0
    pass_rate: Estimate
    # Same, but abstentions graded on the answer they returned.
    mean_score_abstain_judged: Estimate
    pass_rate_abstain_judged: Estimate
    cost_per_1k_usd: Estimate
    latency_p50_ms: Estimate
    latency_p95_ms: Estimate
    latency_estimated: bool
    tier_mix: dict[str, float]  # share of items by the tier that produced the answer
    escalation_rate: float
    abstain_rate: float
    per_source: dict[str, SourceQuality]
    # REPLAY: answers whose stored output tokens were capped at live.answer_max_tokens.
    n_tokens_capped: int = 0
    # REPLAY: pipeline answers whose text differs from the stored answer scored for them.
    n_text_mismatch: int = 0
    # Versus the reference policy (always-T3 / B0), over items scored by both.
    delta_score_vs_ref: Estimate | None = None
    cost_ratio_vs_ref: float | None = None


def quality_scores(
    outcomes: list[ItemOutcome], judge_abstentions: bool = False
) -> dict[str, float]:
    """item_id -> score used for quality. Headline: abstention = 0; else graded as answered."""
    out: dict[str, float] = {}
    for o in outcomes:
        if o.abstained and not judge_abstentions:
            out[o.item_id] = 0.0
        elif o.score is not None:
            out[o.item_id] = o.score
    return out


def summarize(
    outcomes: list[ItemOutcome], cfg: BenchConfig, ref: list[ItemOutcome] | None = None
) -> PolicySummary:
    st, thr = cfg.stats, cfg.quality.pass_threshold

    def boot(v: np.ndarray, stat: Stat = mean_stat) -> Estimate:
        return bootstrap(v, stat, st.bootstrap_resamples, st.bootstrap_seed, st.ci_level)

    q = quality_scores(outcomes)
    scores = np.array(list(q.values()), dtype=float)
    judged = np.array(list(quality_scores(outcomes, judge_abstentions=True).values()), dtype=float)
    usd = np.array([o.usd for o in outcomes], dtype=float)
    lat = np.array([o.latency_ms for o in outcomes], dtype=float)
    lat = lat[~np.isnan(lat)]
    n = len(outcomes)
    finals = Counter(o.final_tier for o in outcomes if o.final_tier)

    per_source: dict[str, SourceQuality] = {}
    for src in sorted({o.source for o in outcomes}):
        s = np.array([q[o.item_id] for o in outcomes if o.source == src and o.item_id in q])
        per_source[src] = SourceQuality(
            n=sum(o.source == src for o in outcomes),
            mean_score=float(s.mean()) if s.size else None,
            pass_rate=float((s >= thr).mean()) if s.size else None,
        )

    delta, ratio = None, None
    if ref is not None:
        rq = quality_scores(ref)
        common = sorted(set(q) & set(rq))
        delta = paired_delta(
            np.array([q[i] for i in common]),
            np.array([rq[i] for i in common]),
            st.bootstrap_resamples,
            st.bootstrap_seed,
            st.ci_level,
        )
        ref_cost = float(np.mean([o.usd for o in ref])) if ref else 0.0
        ratio = float(usd.mean() / ref_cost) if ref_cost > 0 and n else None

    return PolicySummary(
        policy=outcomes[0].policy if outcomes else "",
        n=n,
        n_scored=len(q),
        n_unscored=sum(o.score is None and not o.abstained for o in outcomes),
        mean_score=boot(scores),
        pass_rate=boot((scores >= thr).astype(float)),
        mean_score_abstain_judged=boot(judged),
        pass_rate_abstain_judged=boot((judged >= thr).astype(float)),
        cost_per_1k_usd=boot(usd * 1000),
        latency_p50_ms=boot(lat, pct_stat(50)),
        latency_p95_ms=boot(lat, pct_stat(95)),
        latency_estimated=any(o.latency_estimated for o in outcomes),
        tier_mix={t: finals[t] / n for t in sorted(finals)} if n else {},
        escalation_rate=float(np.mean([o.escalations > 0 for o in outcomes])) if n else 0.0,
        abstain_rate=float(np.mean([o.abstained for o in outcomes])) if n else 0.0,
        per_source=per_source,
        n_tokens_capped=sum(o.tokens_capped for o in outcomes),
        n_text_mismatch=sum(o.text_mismatch for o in outcomes),
        delta_score_vs_ref=delta,
        cost_ratio_vs_ref=ratio,
    )
