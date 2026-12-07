# 08 — Benchmark Plan

The brief's final deliverable is "measurable improvement over a fixed pipeline." This doc
defines exactly what we measure, against what, and which charts go in the submission.

**Build this at V0-M9, before V2.** A router we cannot evaluate is a router we are tuning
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

The oracle also produces V1's training labels
([02](02-complexity-estimator.md#source-2--outcome-labels-from-replay--the-better-signal)) — one computation,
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
| Unverified rate | Fraction returning `unverified` (answered, but the verifier failed the top tier's answer, D-032). Graded like any answer; counted from `status` in `scores.jsonl` (not yet a report column) | Honesty |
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

**Held-out split discipline.** V1's training data must never include the final eval split.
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
version (V0/V2/V1).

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
| Doesn't beat B2 | **Estimator adds no value** | Check calibration first, then the criteria strings; consider jumping to V1 |
| High escalation rate, low precision | Confidence check is noisy | Reweight fusion; add verifier at T2 |
| Low escalation recall | **Safety net is failing** | Invest in confidence signals, not the estimator |
| Far from B3 | Lots of headroom | Good news — the architecture works and the estimator is improvable |
| Great overall, bad on high-risk | **Most dangerous outcome** | Risk axis is broken. Fix before anything else. |

That last row is the one to watch for. A good aggregate number with a broken high-risk
bucket is worse than a mediocre honest result, because it is the failure a judge will find
by asking one pointed question.

## Harness (bench/)

Built for the 6 Dec submission. The values in `config/environments/bench.yaml` were
approved by the user on 2026-12-05. `pipeline.factory` is `neuroroute.runtime:bench_pipeline`
(Agent 1's runtime): the request text is the SPROUT prompt; `escalation=False` applies a
config-level override (every tier `max_escalations: 0`); both NeuroRoute policies run with
the T0 answer cache off (a cached answer has no stored SPROUT score and would flatter cost).
In REPLAY the NeuroRoute verifier is a stand-in that reads SPROUT's judge score, so its
escalation numbers are an upper bound, not a result (the report says so). The pipeline caps
stored output tokens at the same 2048 as the baselines (runtime.yaml
`replay.max_output_tokens`), and its capped answers are counted in the report note. The
pipeline writes its spans and traces to `<run_dir>/spans.jsonl`, never to the live UI file
(user decisions 2026-12-05).

### What runs

| Policy id | docs/08 | How |
|---|---|---|
| `B0_always_T3` | B0 | every prompt straight to the T3 model (GPT-4o), no pipeline |
| `B1_always_T1` | B1 | every prompt straight to the T1 model (Llama 3.1 8B) |
| `B2_random` | B2 | NeuroRoute's tier **counts** copied exactly, assignment shuffled (seeded); each prompt answered directly by its tier's model |
| `neuroroute_no_escalation` | — | the pipeline routed once, no verifier-driven re-plan |
| `neuroroute` | NeuroRoute | the full pipeline |

B3 (oracle) is not in this harness's headline. `training/models/train_tier.py` already reports
it on the full eval split.

**Sample.** 300 prompts from SPROUT's `eval` split, with near-duplicates of train rows
removed (same rows as training's eval numbers). Stratified by SPROUT source, using
proportional allocation (largest remainder) and a floor of `min_per_source`. The sampled
ids are written to `sample.jsonl` in every run.

**Two modes.**

| | REPLAY | LIVE |
|---|---|---|
| Answers | SPROUT's stored answers | OpenRouter calls (cached in `live.cache_dir`) |
| Quality | SPROUT's stored score for the model that produced the answer (`Response.final_model`) | `judge.model` with the frozen `training/configs/judge_prompt.md`, one answer per call |
| Cost | stored tokens × `config/base/models.yaml` prices, output tokens capped at `live.answer_max_tokens` | as billed (`usage.cost`) |
| Latency | **ESTIMATED**: `ttft_ms + capped out_tokens / output_tokens_per_s` (models.yaml role `latency`, shared with the pipeline) | measured wall-clock |
| Cost | free | refuses to start if the upper-bound estimate is above `live.max_usd`. Stops sending new calls once actual spend reaches it. |

Every table and chart states its mode. Replay latency is labelled "(est.)".

**Metrics per policy:**

- Mean judge score and pass rate (score ≥ 0.8). The headline counts an abstention as 0.
- The same two numbers with abstentions graded on the answer they returned ("abstentions
  judged" column)
- Δ score vs B0 (paired bootstrap)
- Cost per 1k requests and cost ratio vs B0
- p50/p95 latency
- Final-tier mix
- Escalation rate
- Abstain rate
- Per-source quality

All have 95% percentile-bootstrap CIs (`stats.*`).

Unscored items are excluded from quality and counted. They include call errors, judge
failures, and replay responses whose `final_model` has no stored answer.

**Token cap.** SPROUT's stored answers include runaway generations up to 8196 output tokens
(about 8% of Llama 3.1 8B answers). LIVE stops at `live.answer_max_tokens`, so REPLAY costs
and estimated latencies cap stored output tokens there too. The report counts capped
answers per policy. The live spend estimate uses the same cap.

### Pipeline seam

`bench/runners/pipeline.py` defines `PipelineBinding` (`make_request`, `make_context`,
`async run(request, ctx)`). `pipeline.factory: "module:function"` names a function
`build(mode, escalation) -> PipelineBinding`. Until it is set, both NeuroRoute policies and
B2 are reported as *not run*, never dropped silently. Only the docs/09 `Response` fields
in `bench.core.contracts.ResponseView` are read, including `final_model` and `final_tier`: the
model and tier that produced `text`, which may be an earlier attempt (`best_of`).

- **REPLAY scoring:** SPROUT's stored score for `final_model` on this item. It falls back
  to `final_tier` only when `final_model` is absent.
- **Text check:** the response text is compared with that stored answer. A mismatch is
  flagged (`n_text_mismatch`), not used for scoring.
- **Abstentions:** an abstaining Response still returns its draft, so it can be graded for
  the "abstentions judged" column.

### Run

```bash
python -m bench.runners.run --mode replay --data-root <checkout with training/cache>
python -m bench.runners.run --mode live --dry-run        # spend estimate only, no key needed
python -m bench.runners.run --mode live --limit 5        # paid pilot
python -m bench.runners.run --mode live --offset 236      # held-out slice of the same seeded sample (D-026)
python -m bench.runners.run --mode live --exclude ids.json   # skip prompts used for tuning (D-032)
python -m bench.runners.run --mode live                  # full run, cap-checked
python -m bench.reporting.report runs/bench-<name>-<ts>/report.json   # markdown for the README
python -m bench.reporting.charts runs/bench-<name>-<ts>               # re-render charts
```

The output goes to `runs/bench-<name>-<ts>/`:

- `report.json`
- `report.md`
- `scores.jsonl` (per item and policy)
- `sample.jsonl`
- `meta.json` (resolved config, models.yaml snapshot, git SHA, seeds)
- `charts/` (cost–quality scatter, latency CDF, tier mix by source, reliability diagram). The escalation Sankey is not built yet.

### Judge spot-check

LIVE grades one answer per call with the training judge, which is a user decision in
place of listwise judging. The spot-check is the credibility step that goes with it:

```bash
python -m bench.reporting.spotcheck make  runs/bench-<name>-<ts>   # spotcheck.csv: ~30 random judged answers
# a human fills human_agrees with y / n (and optionally human_note)
python -m bench.reporting.spotcheck agree runs/bench-<name>-<ts>   # spotcheck_agreement.json
```

- **The sheet:** each row shows the question, reference, answer, judge score and pass/fail
  verdict. Each distinct (item, answer) pair appears once.
- **Blinding:** the sheet never says which policy produced an answer. That mapping is in
  `spotcheck_key.csv`.
- **The output:** `agree` reports overall agreement, agreement separately on judge-pass and
  judge-fail rows, and Cohen's kappa between the judge and the human's implied verdict.
- **REPLAY runs:** the judge being checked is SPROUT's, and the sheet's `judge` column says
  so.

In LIVE, B0, B1 and B2 call the raw tier models directly, not the pipeline with a forced
tier. This is a user decision.

### Config keys (`config/environments/bench.yaml`, under `bench:`)

| Key | Meaning |
|---|---|
| `data.root`, `labels_path`, `eval_parquet_glob`, `split` | read-only SPROUT data; `--data-root` overrides `root` |
| `data.exclude_near_dups`, `near_dup_dir` | drop eval rows near-duplicating train (mask chosen by row count) |
| `sample.n`, `seed`, `method`, `min_per_source` | the 300-prompt sample |
| `tiers`, `models_config` | tier → role → model and prices |
| `quality.pass_threshold` | pass = score ≥ threshold. Abstentions: 0 in the headline, graded in the second column. |
| `stats.bootstrap_resamples`, `bootstrap_seed`, `ci_level` | bootstrap CIs |
| `random_router.seed`, `match_on`, `t0_maps_to` | B2 assignment |
| `pipeline.factory`, `concurrency`, `timeout_s` | pipeline seam |
| `live.*` | OpenRouter transport, spend cap `max_usd`, cache dir; `rate_limit_wait_s`: wait before retrying an HTTP 429 (D-025) |
| `judge.max_tokens`, `judge.empty_retries` | judge reply limit (1000) and how often an empty reply is re-sent (1) (D-025) |
| `judge.*` | judge model, prompt path, prices for the estimate |
| `spotcheck.n`, `spotcheck.seed` | size and seed of the spot-check sheet |
