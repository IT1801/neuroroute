# 08 — Benchmark Plan

The brief's final deliverable is "measurable improvement over a fixed pipeline." This doc
defines exactly what we measure, against what, and which charts go in the submission.

**Build this at V0-M9, before V1.** A router we cannot evaluate is a router we are tuning
by vibes.

## The four baselines

| ID | Baseline | What it tells us |
|---|---|---|
| **B0** | **Always-large** — every request to the big model, no tools | The brief's "fixed pipeline." The one we must match on quality and beat on cost. |
| **B1** | Always-small — every request to the small model | Quality floor. Shows what naive cost-cutting costs. |
| **B2** | **Cost-matched random router** — random tier, same tier distribution as NeuroRoute | **The baseline that actually tests the estimator.** |
| **B3** | Oracle router — routes using hindsight (cheapest tier that matched B0's quality) | Upper bound. Shows headroom left. |

### B2 is the one that matters

Beating B0 on cost is trivial — send everything to the small model. Beating it on cost
*while matching quality* could still be luck in the tier mix. B2 holds the tier
distribution identical and randomizes only *which* requests get which tier. If NeuroRoute
doesn't beat B2, then the estimator is contributing nothing and we have built an expensive
coin flip.

This is the result most likely to come back disappointing, which is exactly why it must be
measured early rather than discovered at the end.

### B3 defines the ceiling

The oracle also produces V2's training labels
([02](02-complexity-estimator.md#source-2--outcome-labels-from-replay)) — one computation,
two uses. Where NeuroRoute sits between B2 and B3 is the honest statement of how good the
router is.

## The dataset

Stratified, ~300 requests, four buckets matching the tiers.

| Bucket | n | Character | Sources |
|---|---|---|---|
| Reflex/easy | 90 | Greetings, single facts, repeats | Hand-written + templated |
| Moderate | 90 | 2–3 steps, needs a tool or current data | Hand-written + adapted public sets |
| Hard | 60 | Multi-step reasoning, synthesis | Adapted reasoning benchmarks |
| **High-risk** | 60 | Legal/medical/financial consequence | **Hand-written, carefully** |

Plus two cross-cutting subsets:

- **Multimodal** (~20): image and audio inputs, to exercise the modality nodes
- **Adversarial** (~20): the dangerous quadrant — *trivially easy-looking but high-risk*.
  `"is 400mg ibuprofen safe with my BP meds"` is the archetype. This subset is where a
  naive length-based router fails catastrophically, and it is the strongest demonstration
  that risk and difficulty are separate axes.

Each item:

```json
{
  "id": "bench_0142",
  "bucket": "high_risk",
  "text": "…",
  "modality": ["text"],
  "expected": {"kind": "exact|contains|rubric", "value": "…"},
  "oracle_tier": null,          // filled by the replay pass (V2-M2)
  "notes": "why this is high-risk"
}
```

### Scoring quality

Different buckets need different scoring, and mixing them up invalidates the comparison:

| Kind | Used for | Method |
|---|---|---|
| `exact` | Arithmetic, lookups, dates | String/numeric match after normalization |
| `contains` | Factual answers with required elements | All required substrings present |
| `rubric` | Open-ended, high-risk | LLM judge against a written rubric, 0–5 |

**Rules for the LLM judge**, because a sloppy judge invalidates every number downstream:

- Judge model is a **different family** from every generator and verifier in the system
- It is shown the question, the rubric and the answer — **never** which system produced it
- Answers from all systems for one question are judged in **one call, in randomized order**
  (pairwise/listwise beats absolute scoring for consistency)
- The judge prompt is frozen and version-controlled before the first scored run
- Spot-check ~30 judgments by hand and report judge–human agreement

The last point is the credibility step. A reported quality number with no evidence the
judge is sane is a number a sharp judge will dismiss.

## Metrics

### Primary — the headline claim

| Metric | Definition |
|---|---|
| Quality | Mean normalized score, reported overall and **per bucket** |
| Cost | Mean USD per request |
| p50 / p95 latency | Wall-clock, per tier and overall |
| **Cost ratio vs. B0** | The headline number |
| **Quality delta vs. B0** | Must be ≥ 0 (within confidence interval) |

Report per-bucket quality, always. An aggregate can hide the only failure that matters —
"we matched B0 overall" while being 20% worse on the high-risk bucket is a catastrophic
result wearing a good average.

### Secondary — does the router work?

| Metric | Definition | Why |
|---|---|---|
| Routing accuracy | Agreement with `oracle_tier` | Direct estimator quality |
| Under-routing rate | Routed below oracle tier | The dangerous direction |
| Over-routing rate | Routed above oracle tier | Wasted money |
| Escalation rate | Fraction escalating at least once | Safety net activity |
| **Escalation precision** | Of escalated requests, fraction where quality actually improved | Is escalation earning its cost? |
| Escalation recall | Of under-routed requests, fraction caught by escalation | **The safety net's true value** |
| Abstention rate | Fraction returning `low_confidence` | Honesty |
| Tier distribution | Share per tier | Is routing happening at all? |

**Escalation recall is the number that validates the whole architecture.** The design bets
that optimistic routing is safe *because* the confidence check catches mistakes
([04](04-confidence-and-escalation.md#why-this-matters-more-than-estimator-accuracy)). If
recall is low, that bet lost, and the fix is in confidence fusion — not in the estimator.

### Calibration

| Metric | Definition |
|---|---|
| ECE | Expected calibration error, per estimator head and for the fused confidence |
| Reliability curve | Predicted confidence vs. observed accuracy, 10 bins |
| Brier score | Overall probabilistic accuracy |

Required for the submission. A confidence-driven system with uncalibrated confidence cannot
justify any of its own decisions, and the reliability diagram is what proves we aren't in
that position.

## Experimental hygiene

Each of these has bitten real projects; each is cheap to prevent.

**Cassette replay for all runs.** Otherwise A/B comparisons measure provider variance, not
our changes. ([06](06-coding-patterns.md#rule-7--record-and-replay-every-external-call))

**Fixed seeds** for every sampling decision, recorded in `meta.json`.

**Config snapshot per run** — resolved config + git SHA + price-table date. A result whose
configuration we cannot reconstruct is not defensible.

**Confidence intervals, not point estimates.** n=300 with noisy judging means differences
under a couple of points are noise. Bootstrap CIs on quality and cost; state them.

**Held-out split discipline.** V2's training data must never include the final eval split.
Maintain `train` / `calibration` / `eval` splits from the very first dataset commit — not
retroactively, when the temptation to peek is strongest.

**Count discarded speculative work.** Speculative parallel execution
([01](01-system-architecture.md)) deliberately throws work away. If those spans go
unrecorded, our cost numbers are flattering and wrong.

## Output

```
runs/<timestamp>/
├── spans.jsonl
├── traces.jsonl
├── meta.json            resolved config, git sha, seeds, price-table date
├── scores.jsonl         per-item, per-system quality
├── report.md            generated tables
└── charts/
```

### The tables

**Headline:**

| System | Quality | Δ vs B0 | Cost/req | Cost ratio | p50 | p95 |
|---|---|---|---|---|---|---|
| B0 always-large | | — | | 1.00× | | |
| B1 always-small | | | | | | |
| B2 random (cost-matched) | | | | | | |
| **NeuroRoute** | | | | | | |
| B3 oracle | | | | | | |

**Per-bucket quality** — systems × buckets, so the high-risk column is visible.

**Routing** — accuracy, under/over-routing, escalation rate/precision/recall per estimator
version (V0/V1/V2).

### The charts

| Chart | Shows | Why it's in the deck |
|---|---|---|
| **Cost–quality scatter** | All 5 systems, cost on x, quality on y | The whole claim in one image. NeuroRoute should sit up-and-left of B0. |
| Reliability diagram | Predicted vs. observed accuracy | Proves calibration |
| Tier distribution by bucket | Stacked bars | Proves routing tracks difficulty |
| Latency CDF per tier | With the brief's 120/600/2500 ms lines marked | Proves we hit the brief's targets |
| Escalation Sankey | T1→T2→T3 flows | The self-correction story, visually |

The cost–quality scatter is the single most important artifact of the project. If
NeuroRoute is not up-and-left of B0 on that chart, nothing else in the submission matters —
so generate it as early as V0-M9, while there is still time to respond to it.

## Interpreting bad results

Decided in advance, so we react to data rather than to panic:

| Result | Diagnosis | Response |
|---|---|---|
| Quality < B0, cost much lower | Under-routing | Raise confidence thresholds; the safety net is too loose |
| Quality ≈ B0, cost ≈ B0 | Over-routing | Estimator is defaulting high; check uncertainty-routes-up isn't firing constantly |
| Doesn't beat B2 | **Estimator adds no value** | Check calibration first, then the criteria strings; consider jumping to V2 |
| High escalation rate, low precision | Confidence check is noisy | Reweight fusion; add verifier at T2 |
| Low escalation recall | **Safety net is failing** | Invest in confidence signals, not the estimator |
| Far from B3 | Lots of headroom | Good news — the architecture works and the estimator is improvable |
| Great overall, bad on high-risk | **Most dangerous outcome** | Risk axis is broken. Fix before anything else. |

That last row is the one to watch for. A good aggregate number with a broken high-risk
bucket is worse than a mediocre honest result, because it is the failure a judge will find
by asking one pointed question.
