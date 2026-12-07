"""report.json -> README-ready markdown tables (docs/08 "The tables").

Every table states its mode, and every estimated number is marked, because a replay
latency presented as a measurement would break D-012.

Run:  python -m bench.reporting.report runs/bench-<name>-<ts>/report.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from bench.core.stats import Estimate
from bench.reporting.metrics import PolicySummary

# Display order and names (docs/08 baseline ids).
POLICY_LABELS: dict[str, str] = {
    "B0_always_T3": "B0 always-T3 (large)",
    "B1_always_T1": "B1 always-T1 (small)",
    "B2_random": "B2 random, cost-matched",
    "neuroroute_no_escalation": "NeuroRoute, no escalation",
    "neuroroute": "**NeuroRoute**",
    "neuroroute_v2": "**NeuroRoute V2 (Jev)**",
}
REFERENCE_POLICY = "B0_always_T3"


class SampleInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    n: int
    method: str
    seed: int
    min_per_source: int
    per_source: dict[str, int]
    split: str
    near_dups_excluded: bool
    # D-037: set when the prompts come from a frozen item file instead of the SPROUT sample.
    items_file: str | None = None


class SpendInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    answers_usd: float = 0.0
    judge_usd: float = 0.0
    pipeline_usd: float = 0.0


class BenchReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: str
    mode: str
    created_at: str
    git_sha: str | None
    sample: SampleInfo
    tier_models: dict[str, str]
    judge: str
    pass_threshold: float
    # REPLAY: stored output tokens are capped at this for cost and estimated latency.
    replay_tokens_cap: int | None = None
    policies: dict[str, PolicySummary]
    skipped: dict[str, str]
    notes: list[str]
    spend: SpendInfo


def _ci(e: Estimate | None, fmt: str, scale: float = 1.0) -> str:
    if e is None or e.value is None:
        return "—"
    v, lo, hi = (x * scale if x is not None else None for x in (e.value, e.lo, e.hi))
    if lo is None or hi is None:
        return format(v, fmt)
    return f"{v:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]"


def _signed(e: Estimate | None) -> str:
    if e is None or e.value is None or e.lo is None or e.hi is None:
        return "—"
    return f"{e.value:+.3f} [{e.lo:+.3f}, {e.hi:+.3f}]"


def headline_table(r: BenchReport) -> str:
    est = " (est.)" if any(p.latency_estimated for p in r.policies.values()) else ""
    lines = [
        f"| System | Mean score [95% CI] | Pass rate (≥ {r.pass_threshold}) "
        "| Abstentions judged: score / pass | Δ score vs B0 "
        f"| $ / 1k req | Cost ratio | p50 ms{est} | p95 ms{est} | Tier mix T1/T2/T3 "
        "| Escalated | Abstained | n scored |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, label in POLICY_LABELS.items():
        p = r.policies.get(key)
        if p is None:
            if key in r.skipped:
                lines.append(f"| {label} | *not run: {r.skipped[key]}* |" + " |" * 11)
            continue
        mix = "/".join(f"{p.tier_mix.get(t, 0.0):.2f}" for t in ("T1", "T2", "T3"))
        if p.tier_mix.get("T0"):
            mix += f" (T0 {p.tier_mix['T0']:.2f})"
        ratio = (
            "1.00×"
            if key == REFERENCE_POLICY
            else (f"{p.cost_ratio_vs_ref:.2f}×" if p.cost_ratio_vs_ref is not None else "—")
        )
        delta = "—" if key == REFERENCE_POLICY else _signed(p.delta_score_vs_ref)
        judged = (
            "same"
            if p.abstain_rate == 0
            else f"{_ci(p.mean_score_abstain_judged, '.3f')} / "
            f"{_ci(p.pass_rate_abstain_judged, '.1%')}"
        )
        lines.append(
            f"| {label} | {_ci(p.mean_score, '.3f')} | {_ci(p.pass_rate, '.1%')} | {judged} "
            f"| {delta} "
            f"| {_ci(p.cost_per_1k_usd, '.2f')} | {ratio} | {_ci(p.latency_p50_ms, '.0f')} "
            f"| {_ci(p.latency_p95_ms, '.0f')} | {mix} | {p.escalation_rate:.1%} "
            f"| {p.abstain_rate:.1%} | {p.n_scored}/{p.n} |"
        )
    return "\n".join(lines)


def per_source_table(r: BenchReport) -> str:
    sources = sorted(r.sample.per_source)
    lines = [
        "| System | " + " | ".join(f"{s} (n={r.sample.per_source[s]})" for s in sources) + " |",
        "|---|" + "---|" * len(sources),
    ]
    for key, label in POLICY_LABELS.items():
        p = r.policies.get(key)
        if p is None:
            continue
        cells = []
        for s in sources:
            q = p.per_source.get(s)
            cells.append(
                "—"
                if q is None or q.mean_score is None
                else f"{q.mean_score:.2f} ({q.pass_rate:.0%})"
            )
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def mode_banner(r: BenchReport) -> str:
    if r.mode == "replay":
        return (
            "**Mode: REPLAY** — SPROUT eval split, SPROUT's stored answers and SPROUT's judge "
            "scores; no API calls. Cost = stored token counts × config/base/models.yaml "
            "prices. **Latency is ESTIMATED** (time-to-first-token + output tokens ÷ "
            "throughput, role `latency` in config/base/models.yaml), not measured."
        )
    return (
        f"**Mode: LIVE** — OpenRouter, answers graded by `{r.judge}` with the frozen "
        "training/configs/judge_prompt.md. Cost as billed; latency measured wall-clock "
        "(cached responses keep their original latency)."
    )


def render(r: BenchReport) -> str:
    s = r.sample
    src = ", ".join(f"{k} {v}" for k, v in sorted(s.per_source.items()))
    parts = [
        f"### Benchmark `{r.run_id}`",
        "",
        mode_banner(r),
        "",
        (
            f"Sample: {s.n} prompts from the frozen file `{s.items_file}` (not SPROUT; "
            f"exact match for GSM8K / ARC, judge for the rest): {src}. "
            if s.items_file
            else f"Sample: {s.n} prompts from SPROUT `{s.split}`"
            f"{' (near-duplicates of train removed)' if s.near_dups_excluded else ''}, "
            f"{s.method} (seed {s.seed}, min {s.min_per_source}/source): {src}. "
        )
        + f"Tier models: {', '.join(f'{t} {m}' for t, m in r.tier_models.items())}. "
        f"Pass = score ≥ {r.pass_threshold}. Headline quality counts an abstention as 0; "
        "the *abstentions judged* column grades the answer it returned instead. "
        "95% percentile-bootstrap CIs; Δ vs B0 is a paired bootstrap over items scored by "
        "both.",
        "",
        headline_table(r),
        "",
        "Per-source quality — mean score (pass rate):",
        "",
        per_source_table(r),
    ]
    if r.notes:
        parts += ["", *[f"- {n}" for n in r.notes]]
    if r.mode == "live":
        sp = r.spend
        parts += [
            "",
            f"Spend this run: answers ${sp.answers_usd:.2f}, pipeline ${sp.pipeline_usd:.2f}, "
            f"judge ${sp.judge_usd:.2f} (cached calls cost nothing).",
        ]
    return "\n".join(parts) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("report", type=Path, help="runs/bench-*/report.json")
    args = ap.parse_args()
    sys.stdout.write(render(BenchReport.model_validate_json(args.report.read_text())))


if __name__ == "__main__":
    main()
