# 10 — Decisions and Open Questions

Decision log. Each entry records what we chose, when, why, and what would make us change
our mind. Append; don't rewrite history.

---

## D-001 — Tool calls replace RAG in the middle tier

**Date:** 2026-11-28 · **Status:** Accepted

The brief specifies "RAG + medium model" for the moderate tier. We implement "tool calls +
medium model," with retrieval as the `doc_search` tool.

**Why:** retrieval is one tool among several, and the brief already requires a tool layer
(decision 4 of seven). Building both is more work for less generality. Real failure modes
include arithmetic, current time, and live API state — none of which retrieval addresses,
and all of which the always-large baseline gets wrong. It also deletes the vector DB,
embedding host, and chunking pipeline from the critical path.

**Cost:** reactive tool calling needs a second model turn, where RAG retrieves before a
single turn. Mitigated by **planner-declared prefetch** — the estimator predicts needed
tools, so they run in parallel ahead of the model turn.

**Reversal condition:** if prefetch precision is poor (we fetch tools we don't need, or
miss ones we do) *and* `doc_search` dominates the tool mix, a dedicated retrieval path may
be worth it. Measure prefetch precision in the benchmark.

Full reasoning: [03](03-routing-tiers-and-tools.md#why-tool-calls-instead-of-rag)

---

## D-002 — Jev is the judgment layer, not an encoder

**Date:** 2026-11-28 · **Status:** Accepted · **Corrects an earlier assumption**

The original plan described using Jev "for the encoder." Jev is not an encoder and emits no
embeddings. Per TypeSafe AI's published posts it is a "System One Model": unstructured
state in, typed values with calibrated probabilities out, via a parallel sampler, trained
with RLCD. It deliberately does not generate strings.

**Consequence:** V2 uses Jev *directly* as the stage-3 judgment layer — no embedding step,
no head to train. The encoder-plus-heads design moved to V1. This makes the two versions
genuinely distinct architectures rather than two flavours of one, which strengthens the
comparison in the submission.

**Reversal condition:** none; this is a factual correction.

Detail: [02](02-complexity-estimator.md#what-jev-actually-is)

---

## D-003 — Difficulty and risk are separate axes

**Date:** 2026-11-28 · **Status:** Accepted

The estimator outputs difficulty and risk independently; the planner checks **risk first**.

**Why:** `"is 400mg ibuprofen safe with my BP meds"` is trivially easy to parse and
dangerous to get wrong. A single "complexity" score routes it cheaply. Difficulty governs
how much compute; risk governs how much verification and how high the confidence bar.

**Reversal condition:** none expected. This is the design's core insight and the
adversarial benchmark subset exists to demonstrate it.

Detail: [02](02-complexity-estimator.md#why-two-decisions-not-one)

---

## D-004 — Uncertainty routes upward

**Date:** 2026-11-28 · **Status:** Accepted

When `difficulty.confidence < 0.6`, route to a higher tier, never lower.

**Why:** a confidently-wrong cheap answer costs more (in quality, and in the submission's
credibility) than a mildly wasteful expensive one. Asymmetric loss justifies asymmetric
policy.

**Reversal condition:** if over-routing dominates the cost in the benchmark and escalation
recall is high, the threshold can drop — the safety net would then be doing the work.

---

## D-005 — Hand-written tier table, not a learned policy, for V2/V1

**Date:** 2026-11-28 · **Status:** Accepted

Tier selection is a readable decision table in config.

**Why:** auditability. We can explain any routing decision to a judge, which is worth more
in a presentation than marginal accuracy. A learned policy also needs logged reward data
that only exists *after* this version runs.

**Reversal condition:** V3, once sufficient traces exist and V1 is demo-ready.

---

## D-006 — Telemetry before everything else

**Date:** 2026-11-28 · **Status:** Accepted

Spans, cost table and JSONL sink are V0-M2, before any estimator work.

**Why:** the headline claim is arithmetic over span data. Telemetry added late means the
final numbers are reconstructions. It also means the traces that train V1 exist from the
first request onward.

---

## D-007 — Benchmark harness before V2

**Date:** 2026-11-28 · **Status:** Accepted

V0-M9 (harness + baselines B0–B3) completes before `JevEstimator` is written.

**Why:** without a benchmark we cannot tell whether Jev improved routing or merely added
latency — the central question of V2. More generally, any tuning done before the harness
exists is tuning by vibes.

---

## D-008 — Verifier must be a different model family than the generator

**Date:** 2026-11-28 · **Status:** Accepted

**Why:** a model reviewing its own output agrees with itself regardless of correctness,
because it shares its own blind spots. Cross-family disagreement is the actual signal.

**Reversal condition:** none. If only one provider is available, we must say so plainly and
discount the verifier signal's weight rather than pretend it works.

---

## D-009 — V1a (shared frozen encoder + heads) before V1b (separate fine-tunes)

**Date:** 2026-11-28 · **Status:** Accepted

Build one frozen encoder with six light heads. Promote a single head to a dedicated
fine-tune only if the benchmark shows it is the bottleneck.

**Why:** at hackathon data scale, six separately fine-tuned models will likely *lose* to
V1a through overfitting, at six times the training cost and six forward passes of latency.
One pass, minutes to train, independently swappable and independently calibrated heads.

**Reversal condition:** V2-M7's comparison table. The likely promotion candidate is the
risk head, since risk errors are the expensive ones.

Detail: [02](02-complexity-estimator.md#v1b--fully-separate-fine-tuned-model-per-signal)

---

## D-010 — Abstention is a valid outcome

**Date:** 2026-11-28 · **Status:** Accepted

At T3 with confidence below the risk threshold, return `status=low_confidence` rather than
a low-confidence answer. Abstention rate is a reported headline metric.

**Why:** at critical risk, "I'm not confident enough to answer reliably" is the correct
answer. A system that never abstains on a high-risk set is guessing, and reporting the rate
openly is more credible than hiding it.

---

## D-011 — Record/replay cassettes for all external calls

**Date:** 2026-11-28 · **Status:** Accepted

**Why:** reproducible benchmarks (otherwise A/B runs measure provider variance), a demo
that survives a bad conference network, deterministic golden tests, and insurance against
Jev early-access lapsing mid-event. Cheap to build early, impossible to retrofit the night
before.

---

## D-012 — Only our own measurements appear in the submission

**Date:** 2026-11-28 · **Status:** Accepted

No vendor-published performance figures in our report, including TypeSafe's "193.6× faster,
444.6× cheaper" and 0% hallucination numbers.

**Why:** their posts state plainly that reference answers are averaged from two vendors'
models (biasing toward them), that latency was measured "from our laptops on the West
Coast," and that the hallucination figure is a schema guarantee rather than an empirical
result. Those claims may be true; they are not evidence we can borrow. Quoting them would
be the easiest way to lose credibility with a technical judge.

---

## D-013 — Tier models match the SPROUT dataset (resolves Q-001 in part)

**Date:** 2026-11-29 · **Status:** Accepted

| Role | Model (OpenRouter) | Family |
|---|---|---|
| `small` (T1) | `meta-llama/llama-3.2-3b-instruct` | llama |
| `medium` (T2) | `openai/gpt-4o-mini` | gpt |
| `large` (T3) | `openai/gpt-4o` | gpt |
| `verifier` | `meta-llama/llama-3.3-70b-instruct` | llama |

Concrete values, prices and SPROUT column names: `config/base/models.yaml`.

**Why:** `CARROT-LLM-Routing/SPROUT-o3mini` holds ~43K prompts, each answered by these exact
models and graded by an LLM judge. Matching our tiers to its models turns those grades into
**outcome labels for our own tiers** ("cheapest tier that scored ≥ 0.8"), which is the
expensive oracle replay of D-M9 already done at ~140× the planned scale. All four models
expose logprobs (confidence signal 2), and the verifier is a different family from `large`
(D-008).

**Cost:** these are 2024-generation models. The routing method is what we are judged on, and
the model list is config, so newer models are a swap plus a re-labelling run.

**Still open under Q-001:** `tiny` (T0), and the benchmark judge — which must be a family
other than llama and gpt. T1's 120 ms budget with Llama 3.2 3B via OpenRouter is
**unmeasured**; probe it before relying on it.

**Reversal condition:** measured T1 latency far over budget, or a label-transfer check
showing SPROUT's grades disagree with our own judge on a sample of our benchmark.

---

## D-014 — Tier head trained on SPROUT before the benchmark exists (deviation from D-007)

**Date:** 2026-11-29 · **Status:** Accepted

The tier head (`training/models/train_tier.py`) is trained now, before V0-M9. D-007 orders the
benchmark first so that we do not tune by vibes.

**Why the deviation is acceptable:** the work lives entirely in `training/` (not shipped,
nothing in `pipeline/` changes), and it is evaluated against SPROUT's own held-out split
using real per-model outcomes, not against impressions. It de-risks V2's data and
architecture questions early.

**Guard rails:** SPROUT eval numbers are a *training diagnostic*, never a submission
result (D-012 spirit). Thresholds chosen on SPROUT are re-tuned once the benchmark exists.
Only the **tier** head is trained; risk, domain and tools heads still need the docs/12
dataset, because SPROUT has no such labels and almost no high-risk content.

---

## D-015 — T1 is Llama 3.1 8B, not Llama 3.2 3B (amends D-013)

**Date:** 2026-11-29 · **Status:** Accepted

`small` (T1) changes from `meta-llama/llama-3.2-3b-instruct` to
`meta-llama/llama-3.1-8b-instruct`. The 3-tier design is kept.

**Why:** with the 3B model, T1 cost $0.294 per 1k requests against T2's $0.338 (its answers
are longer and its output price higher), so a router gained almost nothing by choosing
T1 and the two-step router sent only 2–12% of traffic there. On SPROUT's validation split
(not eval), with real token counts and OpenRouter prices:

| Model | Mean score | Cost / 1k requests | vs T2 |
|---|---|---|---|
| llama-3.2-3b (old T1) | 0.641 | $0.294 | 1.2× cheaper |
| **llama-3.1-8b (new T1)** | **0.697** | **$0.085** | **4.0× cheaper** |
| gpt-4o-mini (T2) | 0.814 | $0.338 | — |

It dominates the old choice: stronger and cheaper. It is the only cheaper option that keeps
SPROUT labels valid; SPROUT's other small models (Llama 3.2 1B, Granite 2B/8B, Mixtral,
Titan) are not on OpenRouter.

**Unverified:** T1's 120 ms latency budget. Probe before relying on it.

**Reversal condition:** measured latency far over budget, or a cheaper SPROUT-covered model
becomes available.

## D-016 — Router heads: embedding + hand features + TF-IDF score into LightGBM; RAG stays a tool

**Date:** 2026-11-30 · **Status:** Accepted (replaces TF-IDF LogReg as the default head
once wired into `pipeline/`)

The design plan (plan.pdf, "Complexity and risk estimator") specifies one LightGBM per head
over the 384-d bge-small embedding plus cheap hand features. `training/models/train_lgbm.py`
trains it on the same filtered SPROUT splits as v5 (run `sprout-lgbm-v1-20261129T230925Z`,
eval n = 5,526, knobs chosen on `selection`):

| Head input → model | AUC small | AUC medium | ECE small | ECE medium |
|---|---|---|---|---|
| TF-IDF → LogReg (v5, shipped) | 0.777 | 0.780 | 0.055 | 0.073 |
| Embedding → LogReg | 0.769 | 0.764 | 0.061 | 0.074 |
| Embedding + 11 hand features → LightGBM | 0.783 | 0.792 | 0.049 | 0.072 |
| **+ out-of-fold TF-IDF LogReg probability → LightGBM** | **0.791** | **0.797** | **0.048** | 0.073 |

Two-step routing at the 98 % target: $1.90 / 1k (−62 % vs always-T3, target met) against
$2.31 (−54 %) for v5. At 99 % it reached 98.5 % on eval at $2.11 (missed by 0.5 pt; v5 met
it at $2.73). Single-request routing on M1 CPU, one thread: 1.2 ms for v5; 16 ms p50 /
71 ms p95 for the LightGBM path, almost all of it the torch embedding of long prompts.

**Retrieval is not a router head.** The plan's `needs_retrieval` head and `M+RAG` label are
dropped: RAG remains the `doc_search` tool (D-001), chosen by the future `tool` head.

**Why:** +0.014 / +0.017 AUC and better calibration on a 5.5K eval set; the TF-IDF score
and the embedding carry different signal (gain shares: TF-IDF prob 38–56 %, embedding
30–48 %, hand features ~14 %).

**Open:** the embedding's p95 must come down for T1's 120 ms budget — ONNX export and a
shorter `max_seq_length` for routing are the first things to try. Not yet measured.

**Reversal condition:** the latency work fails to bring routing p95 under ~20 ms, or the
benchmark (V0-M9) shows no cost gain over TF-IDF LogReg.

## D-017 — Router embeds only the first 128 tokens (amends D-016)

**Date:** 2026-11-30 · **Status:** Accepted

The D-016 router embeds `router_text` truncated to **128 tokens**
(`encoder.routing_max_seq_length`), not 512. Stored 512-token embeddings remain for
near-duplicate removal, so splits are unchanged. Served with torch on CPU, one thread, on
the M1 for now; the ONNX exports stay as the candidate for the deployment CPU.

**Evidence:** `training/export/onnx_router.py` (run `sprout-onnx-v1-20261130T014644Z`) and the
retrained heads (run `sprout-lgbm-v2-route128-20261130T020654Z`), eval n = 5,526:

| Router (LightGBM, emb + hand + TF-IDF prob) | AUC small | AUC medium | ECE small | ECE medium |
|---|---|---|---|---|
| 512-token embedding (D-016) | 0.791 | 0.797 | 0.048 | 0.073 |
| **128-token embedding** | **0.791** | **0.802** | **0.033** | **0.072** |

| Single request, M1 CPU, 1 thread (200 requests) | p50 | p95 |
|---|---|---|
| Embedding, 512 tokens | 14.4 ms | 63.2 ms |
| Embedding, 128 tokens | 15.2 ms | 23.0 ms |
| Router total, 128 tokens (embed + hand + LightGBM heads) | 17.4 ms | 25.4 ms |
| plus TF-IDF LogReg column | +1.2 ms | +1.5 ms |

ONNX Runtime was slower than torch on Apple Silicon (fp32 p95 83 ms, int8 32 ms at 128
tokens; CoreML provider 54 ms): torch's CPU path uses Apple Accelerate. int8 changes AUC by
≤ 0.005. Re-measure on the deployment CPU, where ONNX int8 is the expected winner.

**Two-step routing (knobs on selection, scored on eval):** 98 % target $2.14 / 1k, reached
97.8 %; 99 % target $2.18 / 1k, reached 98.6 %. Both missed by ≤ 0.4 pt. TF-IDF LogReg met
both, at $2.31 and $2.73. At these margins the miss is threshold-selection noise on 2,742
selection rows; AUC and ECE are the reliable comparison. The benchmark (V0-M9) decides.

**Why:** difficulty is decided in the opening of a prompt. The tail of long prompts cost
40 ms of p95 and carried no signal.

**Still open:** D-016's 20 ms p95 target is missed by about 7 ms. Next levers: 64 tokens,
and computing the embedding concurrently with the TF-IDF column.

**Reversal condition:** benchmark traffic with long prompts where the question comes after
token 128 and the router misroutes them. Question-first cleaning (docs/13 §12) is the
mitigation already in place.

## D-018 — TF-IDF removed; the router is LightGBM over embedding + hand features (amends D-016)

**Date:** 2026-11-30 · **Status:** Accepted

TF-IDF is dropped from the project: as the standalone router (v5 `tfidf_logreg`) and as an
input column of the LightGBM router. Each head is now a LightGBM over the 128-token
bge-small embedding (D-017) plus the 11 hand features, isotonic-calibrated.

**Cost of the change (eval n = 5,526, same splits):**

| Router | AUC small | AUC medium | ECE small | ECE medium | Routing p50 / p95 (M1, 1 thread) |
|---|---|---|---|---|---|
| D-017: emb + hand + TF-IDF prob | 0.791 | 0.802 | 0.033 | 0.072 | ~18.6 / ~26.9 ms |
| **D-018: emb + hand** (run `sprout-lgbm-v3-20261130T021514Z`) | **0.788** | **0.791** | **0.037** | **0.072** | **17.3 / 25.4 ms** |
| Reference: embedding → LogReg | 0.760 | 0.764 | 0.060 | 0.072 | — |

Two-step routing (knobs on selection, scored on eval): 98 % target $1.68 / 1k, reached
97.8 %; 99 % target $2.21 / 1k, reached 98.7 %. Both missed by ≤ 0.3 pt, as with D-017.

**Why:** one model family and one input pipeline instead of two. No 50K-term vocabulary
to fit, version and ship next to the encoder. TF-IDF overfit badly (train AUC 0.92–0.96
vs eval 0.78). The accuracy cost is 0.003 / 0.011 AUC.

**Removed with it:** `training/train_improved.py` (TF-IDF stacking and difficulty
regression; superseded by D-016). Its `improve:` config and the `tfidf:` config are gone.
`train_tier.py` keeps only the embedding linear probe. `live_check` and `jev_eval` now load
the LightGBM artifact through `training/models/router.py`.

**Watch:** this router's train AUC is 0.90 / 0.95 against 0.79 on eval. That is more
overfitting than the D-017 router, which stopped early at 17–156 trees. Regularisation
(`num_leaves`, `min_child_samples`, `feature_fraction`) is the first tuning lever. Tune it
on `selection`, never on `eval`.

**Reversal condition:** the benchmark (V0-M9) shows the TF-IDF column's +0.011 medium-head
AUC is worth a measurable cost saving.

## D-019 — Router regularisation tuned per head; the train/eval gap is label noise, not the target

**Date:** 2026-11-30 · **Status:** Accepted

`training/experiments/tune_lgbm.py` searched 36 regularisation settings per head (`num_leaves` 7/15/31,
`min_child_samples` 40/150/400, `feature_fraction` 0.2/0.5, `lambda_l2` 1/10). Settings
were ranked by raw AUC on calibration + selection (5,254 rows); eval was never used to
choose. Winners went into `lgbm.head_params`. The main change is `feature_fraction` 0.5 →
0.2 (column subsampling) for both heads.

| Router (run) | AUC small | AUC medium | ECE small | ECE medium | Train AUC s / m |
|---|---|---|---|---|---|
| D-018 (`sprout-lgbm-v3-…021514Z`) | 0.788 | 0.791 | 0.037 | 0.072 | 0.897 / 0.950 |
| **Tuned (`sprout-lgbm-v4-tuned-20261130T022342Z`)** | **0.789** | **0.794** | **0.029** | **0.072** | 0.892 / 0.964 |

Two-step routing (knobs on selection, scored on eval): the 98 % target is now **met**, at
$1.80 / 1k (−64 %). The 99 % target reached 98.9 % at $2.46 (missed by 0.1 pt). Routing
p50 / p95 is 16.8 / 24.6 ms on M1, one thread.

**Finding: stronger regularisation shrank the gap but lowered held-out AUC.** The most
regularised settings (7 leaves, 400 rows per leaf) cut the train/select gap to about 0.03
but scored 0.76–0.78 on selection. The best settings sit at the flexible edge of the grid.
Training labels are single noisy pass/fail outcomes, so a flexible model "fits" noise on
train while held-out ranking still improves. Early stopping already guards held-out
performance. **We optimise held-out AUC, not the train/eval gap.**

**Caveat:** the AUC gains (+0.001 / +0.003) are within selection noise (about ±0.006).
The real wins are calibration (small-head ECE 0.037 → 0.029) and meeting the 98 % target.
Early stopping on a 2.5K-row train slice is itself noisy: neighbouring settings stopped at
14 vs 306 trees.

**Next levers if needed:** average several seeds or bags (variance reduction without
underfitting), or a larger early-stopping slice. Do not tighten regularisation further.

## D-020 — Each router head averages 5 LightGBMs with different seeds

**Date:** 2026-11-30 · **Status:** Accepted

Each head is now the mean of `lgbm.n_seeds` = 5 LightGBMs (seeds 13–17), isotonic-calibrated
on the average (`SeedEnsemble` in `training/models/train_lgbm.py`). Each seed changes LightGBM's
row and column sampling **and** which train rows form the early-stopping slice. Across 10
seeds, early stopping chose 265–580 trees (small head) and 74–427 (medium head). That spread
is the variance being averaged out.

**Choosing K** (`training/experiments/tune_seeds.py`, run `sprout-lgbm-tune-v1-seeds-20261130T023055Z`):
raw AUC on calibration + selection for K = 1, 3, 5, 10, keeping the smallest K within 0.001
of the best. The small head chose 5 (0.7895 → 0.7934) and the medium head chose 3 (0.8011 →
0.8052; K = 5 scores 0.8048). One shared K = 5 is used. Eval was not used to choose.

| Router (run) | AUC small | AUC medium | ECE small | ECE medium | Routing p50 / p95 (M1, 1 thread) |
|---|---|---|---|---|---|
| D-019, 1 seed (`sprout-lgbm-v4-tuned-…022342Z`) | 0.789 | 0.794 | 0.029 | 0.072 | 16.8 / 24.6 ms |
| **5 seeds (`sprout-lgbm-v5-seeds-20261130T023400Z`)** | **0.797** | **0.799** | 0.046 | 0.072 | 19.4 / 27.3 ms |

**Costs, recorded rather than hidden:**
- Small-head ECE rose from 0.029 to 0.046. It is still within the 0.10 target, but it got worse.
- Two-step routing: 98 % target $2.07 / 1k, reached 97.4 % (missed; v4 met it at $1.80);
  99 % target $2.29 / 1k, reached 98.6 % (missed). These pass/miss flips track
  threshold-selection noise on 2,742 rows (D-017). AUC on 5,526 rows is the more reliable
  comparison, and it improved by +0.008 / +0.005.
- The heads take 5.1 ms instead of 2.2 ms per request: routing p95 is 27.3 ms against the
  20 ms target.

**Reversal condition:** the benchmark (V0-M9) shows no cost gain over 1 seed, or the latency
budget cannot absorb +3 ms. K = 3 is the fallback: it gives most of the AUC gain for 1 ms.

---

## D-021 — The DAG UI animates simulated spans until the pipeline writes real ones

**Date:** 2026-12-03 · **Status:** Accepted

The live DAG UI (`ui/`, [14](14-dag-ui.md)) needs per-edge latency and cost, but no pipeline
code exists yet. Until it does, a span simulator generates docs/05 `Span`s that follow the
docs/01 stages and the docs/04 `decide()` rules. Its numbers come from
`config/base/dag_ui.yaml` and the prices in `models.yaml`. The estimator latency is the
measured `router_total` of the latest `train_lgbm` run.

The UI reads `runs/live/spans.jsonl` whenever the file is fresh. The real pipeline only has
to write Span/Trace JSONL there, and the UI changes no code.

**Guard (D-012):** every simulated view says SIMULATED DATA (badge + banner). Nothing from
simulated mode goes in a report or the submission.

**Reversal condition:** the pipeline writes spans. Then the simulator is only for offline demos.

---

## D-022 — Router adds nearest-neighbour outcome features

**Date:** 2026-12-04 · **Status:** Accepted (2026-12-04). Router run
`sprout-lgbm-v6-knn-20261203T211201Z`: eval AUC 0.802 / 0.809, ECE 0.029 / 0.070, two-step
98 % target met at $2.15 / 1k, 99 % met at $3.24; routing p95 30.1 ms on M1, one thread
(+1.4 ms for kNN, +1.3 ms for heads that now see 14 more columns).

Add 14 kNN outcome features (mean T1/T2/T3 pass and `difficulty_frac` over the 10 / 50 /
200 most similar train prompts, plus similarities) to the D-020 router. Evidence in
[13 §12](13-model-architecture.md#how-high-can-router-auc-go-trainingexperimentsceilingpy-trainingexperimentsknn_routerpy):
eval AUC 0.797 → 0.802 (small) and 0.799 → 0.805 (medium), small-head ECE 0.046 → 0.032,
+1.2 ms per request. The ceiling run puts a practical limit near 0.89 / 0.91, so 0.85
needs more than router features.

Code: `training/features/knn.py` (index + features), `lgbm.use_knn`, the index saved in the router
artifact and used by `training/models/router.py`. Artifacts before v6 load without it.

**Cost:** the train index (25K × 384 float32, ~38 MB) and its outcome table
ship with the router artifact. Every retrain rebuilds it. New train data changes the
features of held-out rows.

**Reversal condition:** the benchmark (V0-M9) shows no cost gain, or the gain does not
hold on real traffic, where neighbours from SPROUT may not be similar.

---

## D-023 — Stage 6 includes a learned post-generation answer check (proposed)

**Date:** 2026-12-04 · **Status:** Proposed. Experiment only (`training/experiments/postgen.py`); nothing
in the pipeline uses it yet.

After a tier model answers, a LightGBM over the router's prompt features plus answer
features and an answer-tail embedding predicts whether that answer suffices. Run
`sprout-postgen-v1-20261203T212629Z`: eval AUC 0.852 (T1 answer) / 0.850 (T2 answer)
against 0.802 / 0.809 for the router on the same labels, +0.050 / +0.041 by paired bootstrap.
It would be one input to confidence fusion (docs/04), next to logprobs, which it does not yet use.

**Not yet shown:** that it lowers cost. In SPROUT simulation the hybrid policy (router decides
whether to try T1, the check decides whether to keep the answer) ties the router at the 98 %
target ($2.15 / 1k). At 99 % it costs $2.88 instead of $3.24 but misses by 0.1 pt
([13 §12](13-model-architecture.md#post-generation-answer-check-trainingexperimentspostgenpy-stage-6)).

**Before accepting:** re-measure on our own live answers (`live_check`, real provider, real
judge), with logprobs added, because SPROUT's generations are not ours.

**Reversal condition:** on live answers the gain over the router falls inside noise, or the
benchmark (V0-M9) shows no cost or quality gain from using it in fusion.

---

## D-024 — Runtime pipeline design for the submission (amends D-006, D-007, D-023)

**Date:** 2026-12-05 · **Status:** Accepted

**Context:** the submission is due 2026-12-06 and `src/neuroroute/` was empty. The V0-M1…M9
milestone order (D-006, D-007) cannot finish in time. Four parts are built in parallel
instead: the core, risk + tools, modality, and benchmark + UI. All follow the docs/11 layout
and docs/06 rules in full.

**Decisions:**

| Area | Decision |
|---|---|
| Estimator | Trained router v6 (`sprout-lgbm-v6-knn-20261203T211201Z`), knobs for the **98 % target** (a = 0.99, b = 0.85) |
| Risk | Keyword rules + nearest examples. Medical and self-harm/safety → HIGH. Legal and financial → MEDIUM. |
| Planner order | High risk → T3; vision input → vision rules; needs a tool → T2 + tools; P(T1) ≥ a → T1; P(T2) ≥ b → T2; else T3 |
| Tools | calculator, clock, doc_search (keyword search over `docs/`), web_search (DuckDuckGo, no key). Predicted tools are prefetched in parallel **and** offered through native function calling. |
| Tool / risk detection | Rules + nearest examples. Example prompts and test sets are drafted, then reviewed by the user. |
| Confidence | A cross-family **verifier at every tier** returns PASS/FAIL + a reason. T1 (Llama) is checked by GPT-4o-mini; T2/T3 (GPT) by Llama 3.3 70B; image/video answers by Llama 4 Maverick. The D-023 answer check is not used at runtime. |
| Replay mode | SPROUT's stored answers. The verifier's stand-in is SPROUT's judge score ≥ 0.8, labelled as a stand-in. Latency is estimated and labelled so. Free-text queries must exactly match a SPROUT prompt. |
| Escalation | One tier at a time, up to T3. If T3 fails: abstain, returning the T3 answer flagged low confidence. |
| T0 | Greeting templates, plus an exact-match answer cache on disk (JSONL) holding only PASS-verified answers |
| Modality | Image, OCR (Tesseract), video (ffmpeg keyframes + faster-whisper base), audio (faster-whisper base). Vision tier by rules on question + risk: T2 GPT-4o-mini at low detail by default, T3 GPT-4o at high detail when risky or for charts, counting or spatial questions. |
| Entry point | CLI (`python -m neuroroute ask`) + a Python API. No HTTP API for now. |
| Benchmark | 300 eval prompts. Full NeuroRoute vs always-T3, always-T1, a cost-matched random router, and NeuroRoute without escalation. Replay first; live (OpenRouter, Haiku 5.5 judge) once a key is added. |
| Numbers | Every tunable value is marked `PROPOSED` in config until the user approves it |

**Why D-008 shapes the verifier map:** a verifier of the same family tends to approve its own
family's mistakes. Using Llama 3.3 70B for every tier would check Llama 3.1 8B with Llama.

**Cost:** the verifier adds one model call per attempt, which likely breaks T1's 120 ms budget.
Replay escalation is optimistic, because the stand-in verdict is the ground-truth label.

---

## D-025 — Follow-up decisions on the runtime pipeline (amends D-024)

**Date:** 2026-12-05 · **Status:** Accepted

**Core**

- **Router inference moves into `src/`.** The router is re-saved in a format that doesn't need
  `training/`, and is served with an ONNX text encoder, so PyTorch isn't needed at runtime.
  The change is accepted only if:
  - the eval AUC is unchanged, and
  - the ONNX embeddings match the PyTorch ones (min cosine ≥ 0.999).

  The same encoder is shared with risk/tool detection, and each query is embedded once.
- **Tools in replay.** The free local tools (calculator, clock, doc_search) run and are marked
  "answer ignores tool". web_search is skipped.
- **T0 cache.** High- and critical-risk answers are never cached or served.
- **Budget and escalation limits.** Running out ends with status `budget_exhausted` or
  `escalation_limit`, not abstain.
- **Verifier failures.** An unparseable or unavailable verifier counts as FAIL.
- **Escalation prompt.** The failed answer and the reviewer's reason are carried into the
  escalated prompt.
- **CLI.** Defaults to replay mode.
- **Shared types.** `Domain.SAFETY` is added. `Modality.VIDEO` is not: video stays image + audio.

**Risk and tools**

- **web_search.** DuckDuckGo first, falling back to the library's multi-engine mode when blocked.
- **Encoder failure.** Detection falls back to rules only and marks the result degraded, with a
  reason.
- **Calculator.** `x + y%` means x + y % of x (240 + 10 % = 264).
- **Tool comparison.** Each tool is also compared against the other tools, to cut wrong-tool
  picks.

**Media**

- **Downloads.** Links and URL attachments are downloaded over http/https only. Private,
  loopback and link-local addresses are blocked, including after redirects. Two retries on
  network or 5xx errors.
- **Bad attachments.** A bad attachment is dropped with a note and the request continues. It
  fails only if nothing usable is left.
- **Low OCR confidence.** A low-confidence OCR image goes to vision instead.
- **Over-long media.** Only the first N seconds are processed, and the result is flagged as
  truncated.
- **Default vision tier.** Stays T2 / low detail until a small live measurement decides it,
  because OpenAI's published token counts suggest GPT-4o-mini image input may cost more than
  GPT-4o's.

**Benchmark**

- **Replay scoring.** Uses the stored score of the model that produced the final answer
  (`Response.final_model`).
- **Abstentions.** Scored 0 in the headline, with a second column grading the returned answer.
- **Random baseline (B2).** Copies NeuroRoute's final-tier mix.
- **Runaway answers.** In replay, stored answers are capped at 2,048 output tokens.
- **Judging.** One answer at a time, plus a ~30-item human spot-check before publishing.

The agents' remaining smaller recommendations were accepted as a batch on the same date.

**Later the same day:**

- **Router threads.** The router runs with 4 CPU threads. On one thread the ONNX encoder's
  p95 is 87 ms, against a 30 ms target. With 4 threads the encoder's p95 is 26 ms, and the
  outputs are identical.
- **Replay latency.** One set of estimated model speeds is used everywhere, in
  `models.yaml`, labelled estimated. It is replaced by live measurements once a key exists.
- **Encoder failure.** When the encoder is unavailable, risk is floored at MEDIUM. On the
  draft test set, keyword rules alone missed 13 of 42 risky prompts.
- **web_search timeout** is 4 s. The fallback engine took 2.7 s live.
- **Proposed values.** All values marked PROPOSED (about 180) were approved as proposed.
- **Verifier prompt** approved as drafted. The example prompts, keyword lists and test sets
  stay DRAFT until the user reviews them. Detection accuracy is not reported before then.

**After the merge:**

- **Replay token cap.** The pipeline's replay applies the same 2,048-token cap as the
  baselines, so every row is costed the same way.
- **Benchmark spans** go to each run's own directory, never to the live file the UI tails.
- **Spans.** One span per stage; the ingest and detector duplicates are removed.
- **Signal extraction** runs on every request and is recorded in the trace and on the UI's
  signals node. It does not affect routing.
- **README results.** All five replay rows are shown. The full-NeuroRoute row is marked as an
  upper bound, because the replay verifier stand-in sees the same score that grades the
  answer. The headline claim comes from routing without escalation. Live results replace the
  table when available.

**Live evaluation (user decisions, 2026-12-05):**

- **Budget.** Total live spend has a hard cap of $3.90 on the account. `live.max_usd` is $3.70,
  because $0.15 was already spent on pilots. The run uses the largest `--limit` whose
  worst-case estimate fits under the cap: 236 of the 300 sampled prompts, all five policies.
  The sample order is shuffled, so the first 236 keep the dataset mix.
- **Verifier prompt revised.** In the live pilot the verifier failed correct answers as
  "not in JSON format", because it applied its own reply format to the answer it was checking.
  Now the reply format appears only in the system message, and format is judged only when
  the user's request asks for a specific one. Verifier `max_tokens` went from 200 to 300.
- **Judge.** `max_tokens` went from 400 to 1000, because some Haiku replies were empty at the
  limit. An empty reply is re-sent once (`judge.empty_retries: 1`). If it is still empty, the
  item stays unscored and is reported as unscored. The judge prompt and model are unchanged.
  `max_tokens` now differs from `training/experiments/live_check.py`.
- **Rate limit.** In the first live run, 98 of the B0 calls hit OpenRouter's new-account limit
  of 20 requests per minute for gpt-4o. A pipeline call was also rate-limited on 8 of the 472
  NeuroRoute requests. Only B0 was re-run, at concurrency 1, and its rows were merged into
  the report (`runs/bench-live236-merged-*`, merge script kept in the run directory). The 8
  NeuroRoute requests are disclosed and were not re-run. On HTTP 429 the client now waits
  `live.rate_limit_wait_s` (30 s) before retrying.

## D-026 — Planner re-tuned on live grades (amends D-024 rule 3 and the router knob)

**Status:** accepted 2026-12-05 (user decisions). The held-out check did **not** confirm it (below).
Kept as the default by user decision 2026-12-06.

**Context.** The live 236-prompt run scored 0.630, against 0.716 for always-GPT-4o. A free
diagnosis on cached live answers found two causes:
- **Rule 3 bypassed the router.** On 304 of 472 requests, rule 3 ("a tool is predicted → T2 +
  tools") picked the tier before the router was consulted. The calculator alone triggered it
  244 times.
- **The 0.85 threshold trusted GPT-4o-mini too much.** That threshold was calibrated on
  SPROUT's judge. On the 188 prompts routed to mini, mini scored 0.640 and GPT-4o 0.728.

Answers through the pipeline scored about the same as plain answers from the same model
(within 0.03). The loss comes from tier choice, not from the pipeline's handling of the answer.

**Decision.**
- `planner.tools_force_t2: false`. Predicted tools are still prefetched at every tier, and
  the router picks the tier. Risk-first (rule 1) and vision (rule 2) are unchanged.
- `planner.router_knob_override: {a: 0.99, b: 0.95}`. T1 stays on at a = 0.99 (user's choice).
- **Escalation stays in the code.** In the 236-prompt run it added cost but no quality, so the
  held-out check measures routing only (no escalation).

**How b was chosen.** Planner settings were simulated on cached live answers: plain T1, T2 and
T3 answers, each graded by Haiku. This is in-sample on the same 236 prompts and therefore
optimistic. The current setting simulated to 0.632, matching the real 0.630.
- With a = 0.99 and b = 0.95, the simulation gave 0.701 at 0.68× GPT-4o's cost.
- A random router with the same tier mix scored 0.676.

**Held-out check.** The 64 sampled prompts not used for tuning (`bench.runners.run --offset 236`), run
on B0 and NeuroRoute without escalation. At this size the 95 % CI is about ±0.08, so the check
can show "no significant difference from GPT-4o" but cannot prove "better".

**Held-out result** (`runs/bench-heldout64-20261205T143102Z`). The laptop slept during the
run, and 17 of 64 requests failed with network timeouts. On the 47 clean requests:

| | Quality | Δ vs GPT-4o [95 % CI] | Cost / 1k | p50 / p95 latency |
|---|---|---|---|---|
| NeuroRoute | 0.600 | −0.068 [−0.164, +0.023] | $5.23 | 5.3 s / 14.8 s |
| Always GPT-4o | 0.668 | — | $4.00 | 2.6 s / 4.9 s |

The simulation was optimistic because it used plain answers and so missed two effects:
- **Abstentions at T3:** with no higher tier to escalate to, a verifier FAIL on a T3 answer
  becomes an abstention. This happened on 17 % of requests, and an abstention scores 0.
- **Costlier GPT-4o calls:** 14 of 62 requests made a second generation call for a tool round
  trip, and prefetched tool output lengthens prompts. This made NeuroRoute's GPT-4o spend
  higher than plain GPT-4o's.

**User decision 2026-12-06:** stop paid runs (total spend $3.32 of the $3.90 cap). Keep this
planner setting as the default and report the result as measured.

Candidate fixes, none of them tested:
- Return the T3 answer flagged low-confidence instead of abstaining at the top tier. This
  would amend D-010 for the no-higher-tier case.
- Offer native tool calling only when a tool is predicted.
- Retrain the router heads on labels from the live judge.

## D-027 — Query box in the DAG UI, served by a small API

**Status:** accepted 2026-12-06 (user decisions).

**Decision.**
- **API.** `src/neuroroute/api/app.py` is a FastAPI app (`make serve`) with `POST /v1/ask
  {text, mode}`. It keeps one runtime per mode loaded, so only the first query in each mode
  pays the boot cost. Chosen over having the UI server run the CLI for every query.
- **Error codes.** Replay misses return 422 with a hint to switch to live. Auth errors return
  401, and config or not-wired errors return 503.
- **Proxy.** The UI dev server proxies `/v1` to `query.api_url` (`config/base/dag_ui.yaml`).
- **Query box.** A bar at the top of the pipeline view with a Replay/Live toggle. Replay is the
  default because live calls are paid.
- **What a query shows.** It switches the graph to Live, shows the answer card (status, tier
  path, cost, latency, planner rule and rationale), and keeps a session history.
- **Source switch.** Both data sources stay. An Auto / Live / Simulated switch in the top bar
  replaces automatic-only selection, and Auto keeps the old rule.
- **Minimap.** The React Flow minimap is removed (user request).

**Readability pass (user decisions, 2026-12-06):**
- **Story-first layout.** A query's card shows the answer next to a numbered "What happened"
  list in plain English: cache, risk, router odds, decision and why, each answer with model,
  time and cost, the verifier's verdict, escalation or abstention, and the result.
  `api/explain.py` builds the list from the Trace only.
- **Path highlight.** The graph stays below the KPIs. In Live, the focused request's path is
  lit and the other nodes and edges are dimmed.
- **Media collapsed.** Modality, OCR, ASR and Keyframes are one **Media** node. Vision answers
  use the same gpt-4o-mini / gpt-4o models, so they are drawn on the Medium / Large nodes.
- **Simulation controls** (pause, speed, arrival rate, estimator note) are hidden in Live.
- **Unchanged by choice:** all 10 KPI tiles, the source badge, edge labels and the timing
  waterfall.
- **Query dock.** The query box is pinned to the bottom of the window, highlighted with an
  accent border and glow. The answer card and History open just above it, like a chat; the
  card can be closed.

## D-028 — Deployment: one container on a Hugging Face Space

**Status:** accepted 2026-12-06 (user decisions). Guide: [15](15-deployment.md).

**Decision.**
- **Host:** a Hugging Face Space (Docker, free CPU tier) with a public URL. One container
  runs everything on port 7860.
- **One server.** The UI's data streams moved from the Vite dev plugin into the FastAPI app
  (`api/ui_data.py`), which also serves the built UI. The simulator runs **in the browser**:
  the stream's `hello` carries its config. `make ui` now proxies `/api` and `/v1` to the API,
  so development and production share one code path.
- **Live access:** live queries need a passcode when `NEUROROUTE_LIVE_PASSCODE` is set.
  Replay and simulated stay open. Live is rate limited to 10 per minute and 100 per day across
  all visitors (`config/base/api.yaml`). The OpenRouter key's credit limit is the hard stop.
- **Replay data:** a 1 MB extract with the 300 benchmark prompts and the 4 model columns the
  runtime reads (`training/data/export_replay_subset.py`). It replaces the 589 MB SPROUT files in
  the image. The query box shows example prompts from it plus a greeting.
- **Router artifact (171 MB):** uploaded with the Space files (`hf upload` stores it as
  LFS/Xet), not added to the GitHub repo.
- **Packaging:** `faster-whisper` is declared as the `media` extra (it was used but
  undeclared). The image installs `tesseract-ocr` and `ffmpeg` and bakes in Whisper `base`.

## D-029 — Deployment host: Google Cloud Run (amends D-028)

**Status:** accepted 2026-12-06 (user decisions). Guide: [15](15-deployment.md).

**Why.** Around July 2026 Hugging Face started requiring a paid plan (PRO) to create Docker
and Gradio Spaces on personal accounts. Only Static Spaces stay free, and they cannot run
the API. That removed D-028's host. Everything else in D-028 stands: one container, streams
in the API, passcode-gated live mode, the replay extract.

**Decision.**
- **Host:** Google Cloud Run, region `asia-south1`, public (`--allow-unauthenticated`).
  Alternatives considered: HF PRO ($9/month), the local container behind a Cloudflare tunnel
  (only up while the Mac is), and an Oracle Always Free VM (more setup, arm64 build).
- **Build:** `gcloud run deploy --source deploy/space` builds amd64 with Cloud Build. The
  local image on Apple Silicon is arm64 and cannot run on Cloud Run.
- **Sizing:** 2 GiB, 1 vCPU, 0 to 1 instances. Measured: ~54 MB idle, ~430 MB after a replay
  query. One instance at most keeps the in-memory rate limit and the live span file in one
  place. Scale to zero accepts a cold start of a few seconds.
- **Secrets:** `OPENROUTER_API_KEY` and `NEUROROUTE_LIVE_PASSCODE` live in Secret Manager and
  are mounted as env vars, not set as plain env vars.
- **Streams:** request timeout 3600 s. The UI's EventSource reconnects when Cloud Run cuts a
  stream, and the server re-sends `hello`.
- **Staging:** `scripts/stage_space.sh` writes `.gcloudignore` (so the upload does not
  inherit `.gitignore`, which ignores the router and replay data) and no longer writes the
  HF Space card.

## D-030 — Jev (V2) tested as the router and not adopted; V1 runs directly (resolves Q-002)

> **Corrected by [D-033](#d-033--correction-to-d-030-jev-was-never-accessed-the-tested-models-were-local-stand-ins):**
> Jev was never accessed. The numbers below are from **laya**, an open-source Jev-like
> model run locally, not from Jev. The text below is left as originally written.

**Status:** recorded 2026-12-06 (user decision to record it). The test ran 2026-11-29.

**What was tested.** `training/experiments/jev_eval.py` asked Jev the two routing questions
(`small_suffices`, `medium_suffices`) for 900 held-out SPROUT prompts (300 each for
calibration, selection and eval), at three context levels. Its P(yes) was calibrated and
scored exactly like our router's. Run: `runs/laya-eval-20261129T183055Z`.

**Result (eval AUC, small / medium):**

| System | small_suffices | medium_suffices |
|---|---|---|
| Our router at the time | 0.778 | 0.762 |
| Jev alone, best context level (`profiles`) | 0.684 | 0.669 |
| Jev alone, other levels | 0.62–0.65 | 0.55–0.57 |
| Hybrid (ours + Jev, logistic), best | 0.789 | 0.765 |

Jev's latency: p50 190–460 ms, p95 620–930 ms per call, against ~30 ms for our router.

**Decision.** V2 is not used. The runtime goes from V0 (risk and tool detection) to V1 (the
trained router) directly, the "no access / not useful" branch of docs/07. The hybrid's gain
(at most +0.01 AUC) does not pay for an extra network call of several hundred ms on every
request. V1 was trained on SPROUT outcome labels only, not on Jev soft labels.

**Consequence.** Q-002 is resolved. D-002 (how Jev would be used) stays as the record of the
design that was tested.

## D-031 — CI/CD: GitHub Actions deploys main to Cloud Run

**Status:** accepted 2026-12-06 (user decisions). Guide: [15](15-deployment.md#7-cicd-d-031).

**Decision.**
- **Workflow** `.github/workflows/ci-cd.yml`. Pull requests run checks only. A push to `main`
  runs the checks and, if all pass, deploys and smoke-tests. Pushes that change only `.md`
  files skip the deploy.
- **Checks:** `make lint`, `make types`, `make test` (with the `dev` and `bench` extras) and
  the UI build. `ruff format` now skips `docs/**/*.md`: the Python snippets in the design
  docs are hand-aligned, and ruff reformatting them failed 7 files.
- **Build inputs** git does not hold (router, replay extract, run reports) live in the
  private bucket `gs://neuroroute-demo-build-inputs`. `make upload-inputs` refreshes it;
  CI downloads it and stages with `stage_space.sh --from-inputs`. Sliced downloads are off,
  because they hung on the 134 MB encoder.
- **Auth:** Workload Identity Federation, no stored key. The provider accepts only
  `repository == IT1801/neuroroute` and `ref == refs/heads/main`. The deployer service
  account has the four narrow grants listed in docs/15.
- **Smoke test after deploy** (`scripts/smoke_test.sh`): free requests only.
- **One settings file:** `deploy/cloudrun/cloudrun.env` feeds the scripts, the Makefile and CI.

**Known gap.** `docs/` is in the image (the `doc_search` tool reads it), so a docs-only push
leaves the deployed `doc_search` corpus stale until the next code push or a manual run.

## D-032 — No abstention at the top tier, tools offered only when predicted, b = 0.94 (amends D-010, D-024, D-026)

**Status:** accepted 2026-12-06 (user decisions). Live-tested the same day.

**Why.** The D-026 held-out run lost mostly to two pipeline effects, not routing: 17 % of
requests abstained (scored 0) when the verifier failed GPT-4o's answer, and tool round trips
raised GPT-4o's cost. Cached live data showed GPT-4o's failed answers still average 0.374,
and that a verifier FAIL on a T2 answer does mark a bad answer (0.31 vs 0.71 for PASS), so
T2 → T3 escalation is worth keeping.

**Decision.**
- `tiers.yaml top_tier_fail: flag`: FAIL at T3 returns T3's answer with the new status
  `unverified` (graded by the benchmark, never cached, shown as a warning in the UI and
  CLI). With no answer at all (every generation failed) it is still an abstention
  (`low_confidence`). `abstain` restores D-010.
- `tiers.T*.tools.offer_only_when_predicted: true`. A bug had offered native tool calling
  on every T2/T3 request (the check used the whole catalogue, not the prediction).
- Router knob: a = 0.99 (user kept T1), b = 0.94: the cheapest b whose quality on a
  99-prompt calibration split of the live-graded 236 was within 0.02 of always-GPT-4o.
- Bench: `--exclude ids.json`; a pipeline request that hit an HTTP 429 is re-run after
  `live.rate_limit_wait_s`, at most `live.max_retries` times.

**Checked before spending.** Simulation on cached live answers (plain answers per tier,
verifier verdicts from the spans), with the tuning procedure cross-validated: on the 135
held-out live-graded prompts it predicted Δ −0.016 vs always-GPT-4o (95 % interval −0.039 to
+0.007) at 0.73× cost.

**Live result** (200 prompts never used for tuning; 33 lost to OpenRouter's new-account rate
limit and then the account's credit limit, all routed to GPT-4o; 167 scored):
quality 0.712 vs 0.739, Δ −0.027 [95 % CI −0.070, +0.018]; cost 0.94×; p50/p95 4.9/10.6 s vs
2.8/6.4 s. Quality matched the prediction; cost did not, because the simulation priced
plain answers. In the pipeline a GPT-4o answer costs 1.39× a plain one (tool definitions
and prefetched output in the prompt, 10 % second calls, the verifier). Spend: $0.93.

**Consequence.** The headline claim is still not met: quality is statistically
indistinguishable from GPT-4o on this sample, but the saving is 6 % and latency is worse.
Next candidates (untested): send only the predicted tools' definitions, trim prefetched
output, skip the T3 verifier when it cannot change the answer.

## D-033 — Correction to D-030: Jev was never accessed; the tested models were local stand-ins

**Status:** recorded 2026-12-06. Corrects D-030 and the Q-002 note. Found when the user
pointed out the project never had Jev API access; the run logs confirm it.

**What D-030 got wrong.** It says "asked Jev" and that Q-002 was resolved because access was
obtained. Neither is true. `training/experiments/jev_eval.py` has three backends (`jev`, `laya`,
`startlux`); the hosted `jev` backend was never run. The two real runs:

| Run | Model that actually answered | Where |
|---|---|---|
| `runs/laya-eval-20261129T183055Z` (the run D-030 cites) | **laya 0.5.7** (Convai Innovations, Apache-2.0, `convaiinnovations/laya`), an open-source "System 1" decision model with calibrated probabilities, i.e. Jev-like | in-process on the laptop (MPS), 0 tokens billed |
| `runs/startlux-eval-20261129T211206Z` | **startlux-4b-instant** (4-bit MLX), served by `startlux-decide` | local server, `127.0.0.1:8090` |

**Corrected results** (eval split, 300 prompts; AUC for small_suffices / medium_suffices):

| System | AUC small | AUC medium | Latency per call |
|---|---|---|---|
| Our router at the time | 0.778 | 0.762 | ~30 ms |
| laya, best context level (`profiles`) | 0.684 | 0.669 | p50 462 ms, p95 932 ms |
| laya, other levels | 0.625–0.651 | 0.546–0.566 | p50 191–292 ms |
| ours + laya (logistic), best | 0.789 | 0.765 | both |
| startlux (`profiles`) | 0.636 | 0.664 | p50 6.0 s, p95 14.3 s |
| ours + startlux (logistic) | 0.809 | 0.813 | both |

D-030's "combining added at most +0.01 AUC" holds for laya only; with startlux the hybrid
gained +0.03 / +0.05 AUC, at seconds of latency per request.

**Decision.** Unchanged in substance, corrected in reason: V2 (Jev) is not built because
there is **no Jev access**, the "no access" branch of docs/07 (V0 → V1). The laya and
startlux runs are reported as tests of *Jev-like* open models, never as Jev results. The
only TypeSafe offering reachable today is `typesafe/jev-router` on OpenRouter (checked
2026-12-06): a complete router that picks a model and returns its answer, not the judgment
model D-002 describes, so it cannot serve as V2. No claim is made about Jev's own accuracy.

**Consequence.** Q-002 is answered "no access" rather than "resolved by testing". README's
estimator table names laya. D-030 keeps its text with a pointer here (append, don't rewrite).

## D-034 — The verifier always runs; an unverified answer is returned with a visible alert

**Status:** accepted 2026-12-07 (user decisions). Amends D-032.

**Context.** On the 200 D-032 live-test prompts, the router's own first answers cost 0.63×
of always-GPT-4o, but the full pipeline cost 0.82×: tool-round extra calls 11 %, the verifier
on GPT-4o answers 6 %, on lower tiers 4 %, escalations 3 % (`runs/jev-200/`). Skipping the
verifier on GPT-4o answers was proposed (D-032 returns them either way). Rejected: the
verifier is necessary. Evidence: of the 16 answers it failed at T3, the independent judge
scored 12 wrong (mean 0.24 vs 0.76 for verified answers).

**Decision.**
- The verifier runs on every answer, every tier, as before. No verifier skipping.
- An answer whose final check did not pass is still returned (D-032 `flag` unchanged), but
  `Response.alert` now carries a visible warning with the verifier's reason, at any tier:
  "⚠ Low confidence: an independent model checked this answer and could not confirm it.
  Reason: …". No answer at all → a "⚠ No answer" alert. Text in tiers.yaml `alerts`.
- The UI shows the alert as a banner above the answer; "What happened" still shows every
  draft. The CLI prints it above the answer. The answer cache already stores only PASSed
  answers, so nothing unverified is ever reused.

**Consequence.** Benchmark scores are unchanged (the same answers are returned). The cost
gap to the router's own 0.63× stays; the remaining candidate is removing tool-round extra
calls (untested, needs a live run).

## D-035 — Versions renumbered (V1 = trained router, V2 = Jev); real Jev tested, not used per request

**Status:** accepted 2026-12-07 (user decisions). Resolves Q-002.

**Renumbering.** The trained router (encoder + LightGBM heads) is **V1**; Jev is **V2**;
the learned-policy stretch stays V3 in the docs and is dropped from the README table. All
docs were renumbered (V1↔V2, V2a/V2b→V1a/V1b, link anchors to match); docs/12 and docs/13
already used the new numbering and were left as they were. Milestone IDs (V0-M1, V1-M0,
V2-M1, …) and code names (`trained-v2-lgbm`, `heuristic-v0`) keep their original form, so
`V1-M0` is the Jev latency gate and `V2-M*` are trained-router milestones.

**Jev access and setup.** TypeSafe key in `.env` (`JEV_API_KEY`), `JEV_BASE_URL =
https://api.typesafe.ai/v1/systemone`, model `jev-latest` (released 2026-10-22). One call
asks six questions (config/base/jev_router.yaml): difficulty (trivial…expert, phrased as
"cheapest of our models that answers correctly"), risk, needs_fresh_data (none /
current_time_or_date / live_web_info), needs_computation, needs_document_lookup,
needs_verification, with our three tier models' measured SPROUT pass rates and prices in
`state.routing_context`. Answers map to a route in pipeline order (risk first, D-003); the
tier knobs (a, b) are chosen on calibration per cost budget (training/jev/jev_router_eval.py).

**Results** (scored on SPROUT's stored answers):

| Run | Finding |
|---|---|
| Probe, 5 calls (`runs/jev-probe-20261206T185333Z`) | 4/5 intents right; hard competition math called "simple". First call 19.3 s (cold), then 295–411 ms |
| 600 calibration + 600 eval prompts (`runs/jev-router-eval-20261206T191046Z`) | at ≈0.37× cost Jev ties our route classifier: −0.005 [−0.025, +0.017]; macro-F1 0.50 vs 0.63; intent routes 97.5 % vs 99.4 %; p50 283 ms, p95 333 ms |
| The 200 D-032 live-test prompts (`runs/jev-200/`) | Jev best 0.765 (−0.013 vs GPT-4o) at 0.39×; deployed V1 router 0.777 (−0.000) at 0.69×; route classifier 0.770 at 0.27×; Jev tags 44 % of prompts (mostly math) as calculator; p50 267 ms, p95 489 ms |

Total: 1,968,461 Jev input tokens (≈ $0.08 at TypeSafe's published $0.042 / M).

**Decision.** V1 stays the router. Jev (V2) is not used per request: no measured gain in
quality or cost, ~9× the latency (≈280 ms vs ≈30 ms). The calculator over-tagging is a
criteria-wording issue and could be fixed, but would not change the latency verdict.
Reversal condition: a Jev configuration that beats V1 at equal cost on the 200-prompt test
set, or a use limited to requests where 280 ms is negligible (T3-bound, high-risk).

## D-036 — V2 runs in the pipeline, chosen per request: Jev routes and Jev verifies

**Status:** accepted 2026-12-07 (user decisions). Amends D-035 ("not used per request"):
V1 stays the default and the deployed behaviour; V2 is now an option per request.

**Why.** The user asked for Jev as the verifier to cut latency: the LLM verifier
(Llama-3.3-70B, or GPT-4o-mini for Llama answers) took p50 872 ms, p95 1,920 ms per
check, 17 % of request time in the D-032 live test. The user then scoped it: **V2 only;
V1 keeps the LLM verifier.**

**Offline test of Jev as verifier** (`training/jev/jev_verifier_eval.py`,
`runs/jev-verifier-eval-20261207T110214Z`, 1,168 calls, 1.80 M input tokens ≈ $0.08).
Jev sees the request and the answer (never the gold answer), as the live verifier does,
and answers three yes/no questions in one call (config/base/jev_verifier.yaml): correct,
complete, safe. Score = P(correct) × P(complete) × P(safe), rule and threshold picked on
500 calibration answers (SPROUT stored answers, 250 right + 250 wrong; right = score ≥ 0.8).
User decision: the threshold passes 96 % of right answers, the LLM verifier's level.

| Set | Jev: right passed | Jev: wrong caught | LLM verifier | Jev AUC |
|---|---|---|---|---|
| SPROUT eval, 500 answers | 97.2 % | 22.4 % [17.2, 27.6] | — | 0.82 |
| D-032 live answers, 168 (Haiku judge) | 100 % | 6.9 % [1.7, 13.8] | 96.4 % / 20.7 % | 0.91 |

Latency p50 282 ms, p95 352 ms. Jev ranks answers well (AUC 0.91) but the 96 % rule puts
the threshold at 0.0046, where it catches fewer wrong answers than the LLM verifier
(−13.8 points [−24.1, −3.4]). Looser thresholds were shown to the user (calibration 85 %:
live 97 % / 59 %, chosen after seeing the live numbers, so optimistic); **the user kept
the 96 % rule.**

**V2 in the pipeline** (user decisions):
- Selected per request: `POST /v1/ask {"version": "v1" | "v2"}`, default v1; UI switch
  next to replay/live. One runtime per (mode, version). `Response.version` and
  `Trace.version` record it.
- Live mode only (400 in replay). Without `JEV_API_KEY`: 503 for V2, V1 unaffected.
- Routing: one Jev call per request (`ctx.once`) feeds risk, tools and tier odds, with
  exactly the evaluated rules: P(high)+P(critical) ≥ 0.5 → T3; a tool ≥ 0.5 → T2 +
  that tool (`tools_force_t2`); else knob a = b = 1.0 (the budget ≤ 0.5 setting). Jev
  "trivial" no longer means T0: the shared reflex stage handles greetings, and trivial
  counts toward T1. Jev failure (1.5 s, no retry) → degraded → T3 (D-004). The V1 router
  is not loaded.
- Verifying: Jev for every text answer at every tier; image / video answers keep the LLM
  vision verifier. Jev failure or unusable reply (1.5 s, no retry) → the LLM verifier
  checks that answer. Jev gives no reason, so a FAIL shows the "no reason" alert.
- D-008 holds: Jev (TypeSafe) is a different family from every generator.
- Separate answer cache: `runs/cache/answers-{mode}-v2.jsonl`.
- Cost: every Jev span records tokens_in × $0.042 / M (config/base/jev.yaml).
- Cloud Run: `JEV_API_KEY` from Secret Manager (`jev-api-key`, docs/15).

**Not measured yet.** V2 has not been run live end to end; its quality, cost and latency
in the pipeline are unknown. The offline numbers above are the only evidence.

## D-037 — A public eval set outside SPROUT; pilot: V1 vs V2 vs always-GPT-4o

**Status:** accepted 2026-12-07 (user decisions).

**Why.** 135 of the old 200 test prompts were in the 236-prompt live run whose results
informed D-026, so V1's numbers on them could be flattering. The user asked for prompts
neither router was built or tuned on.

**The set** (`bench/datasets/build_public.py`, frozen in
`bench/datasets/public/public_eval_300.jsonl`, seed 20261207): 75 prompts each from GSM8K
(test), ARC-Challenge (test), TruthfulQA (generation, validation) and Natural Questions
(nq_open, validation). GSM8K and ARC get one answer-format line and are graded by exact
match (`bench/scoring/exact.py`); TruthfulQA and NQ by the Haiku judge against the gold
answers. Run with `python -m bench.runners.run --mode live --items <file>`; `--chunk N` runs
every policy on each chunk and stops before the spend cap, so a stopped run stays paired.
V2 is the bench policy `neuroroute_v2`.

**Pilot** (first 40 prompts, 10 per dataset; `runs/bench-public-pilot-20261207T130607Z`,
$0.09). A first attempt was stopped: a VPN made every TLS handshake take 3.5–20 s, so all
Jev calls failed (V2 then ran as T3 + LLM verifier); that run is not used. Two V1 ARC
answers ("The correct option is: C.") were missed by the first letter grader; the grader
was fixed, tested, and every policy's answers regraded (`scores_regraded.jsonl`; only those
two changed, 0 → 1).

| Policy | Quality [95% CI] | vs GPT-4o | Cost vs GPT-4o | p50 / p95 |
|---|---|---|---|---|
| Always GPT-4o | 0.863 [0.769, 0.943] | — | 1.00× | not valid (28 cached answers from the slow-network run) |
| V1 | 0.888 [0.800, 0.961] | +0.026 [−0.008, +0.062] | 1.23× | 4.7 s / 9.3 s |
| V2 (Jev cutoff 0.0046) | 0.742 [0.610, 0.861] | −0.121 [−0.210, −0.045] | 0.39× | 4.2 s / 8.0 s |

V2 − V1: −0.146 [−0.243, −0.059]. V2 answered 78 % at GPT-4o-mini and Jev passed 39 of 41
answers, so wrong cheap answers were rarely escalated (TruthfulQA 0.27 vs 0.59). Jev
calls: routing p50 507 ms, verifying 368 ms (LLM verifier 1,242 ms). V1 matched GPT-4o's
quality but cost more than it on this set. A pilot, not a verdict: 40 prompts.

## D-038 — V2's Jev verifier made stricter: cutoff 0.3625 (80 % of right answers pass)

**Status:** accepted 2026-12-07 (user decision: "it will add some cost but the quality will
improve"). Amends D-036's 96 % rule.

The cutoff passes 80 % of the right calibration answers (`runs/jev-verifier-eval-*`).
Offline: SPROUT eval passes 84 % of right answers and catches 71 % of wrong ones; the 168
live answers 94 % / 69 % (LLM verifier 96 % / 21 %). Estimated on the pilot, treating an
escalated answer as GPT-4o's answer to the same prompt: 6 of 40 escalate, V2 quality ≈
0.84 at ≈ 0.59× GPT-4o's cost (was 0.74 at 0.39×). An estimate, not a run.

**Run on the 40 pilot prompts** (`runs/bench-public-pilot-v2strict-20261207T131940Z`,
$0.033): V2 0.823 [0.710, 0.916], −0.039 [−0.100, +0.003] vs GPT-4o, at 0.67× its cost;
+0.082 [+0.020, +0.158] over the lenient V2; −0.065 [−0.134, −0.009] vs V1 (TruthfulQA 0.50
vs 0.59). Jev failed 9 of 45 checks (5 escalated to GPT-4o, 4 returned with the alert).
p50 4.4 s, p95 10.7 s.

Because the cutoff was chosen looking at the pilot, those 40 prompts are tuning data
(`bench/datasets/public/tuning_pilot40.json`). The comparison that counts uses the other
260 prompts (`--exclude` that file); estimated ≤ $2.90 for V1 + V2 + GPT-4o.

## D-039 — Repository layout: training/, bench/ and deploy scripts grouped by stage

**Status:** accepted 2026-12-07 (user decisions: group by stage; finished experiments kept
in `training/experiments/`; file paths in earlier entries updated, wording unchanged).

`src/neuroroute/` is unchanged. Thirty flat `training/` scripts and fifteen flat `bench/`
modules made it hard for a new developer to tell what builds the shipped router from
what was a one-off study. Files were moved with `git mv` (history kept); every import,
`python -m` command and path in code, config and docs now uses the new location.

| Old | New |
|---|---|
| `training/{prepare_sprout,clean,exact_match,build_route_dataset,export_replay_subset}.py` | `training/data/` |
| `training/{embed,features,knn}.py` | `training/features/` |
| `training/{train_lgbm,train_tier,train_route_models,router}.py` | `training/models/` |
| `training/{export_router,onnx_router,verify_router_export}.py` | `training/export/` |
| `training/{jev_probe,jev_router_eval,jev_verifier_eval}.py` | `training/jev/` |
| `training/{ceiling,knn_router,postgen,label_pilot,live_check,tune_lgbm,tune_seeds,jev_eval}.py` | `training/experiments/` |
| `bench/{contracts,settings,env,stats,dataset}.py` | `bench/core/` |
| `bench/{run,pipeline,live,judge,eval_detectors}.py` | `bench/runners/` (`python -m bench.runners.run`) |
| `bench/{report,charts,metrics,spotcheck}.py` | `bench/reporting/` |
| `deploy/*.sh` | `scripts/` |
| `deploy/cloudrun.env` | `deploy/cloudrun/cloudrun.env` |
| `Dockerfile`, `.dockerignore` | `deploy/docker/`; `scripts/stage_space.sh` copies both to the root of the staged build folder |

`training/settings.py` stays at the top of `training/` so `REPO_ROOT` and every cache path
are unchanged. Run directories under `runs/` keep their names. Local clean-up at the same
time (not in git): old router weights other than the deployed v6, stub runs, logs, the
failed first public pilot (`bench-public-pilot-20261207T115939Z`) and old agent worktrees.

## D-040 — uv manages Python, dependencies and the environment

**Status:** accepted 2026-12-08 (user decisions: uv for project management; dev tools as
a dependency group, bench / train / media stay extras; `uv.lock` and `.python-version`
3.13 committed; uv in the Makefile, CI, the Docker image and the pre-commit mypy hook).

Before this, the repo had no environment of its own: work ran in a virtualenv in another
folder, with `PYTHONPATH=src:.`, and versions floated (`>=` ranges, no lockfile), so CI,
the image and each laptop could install different versions.

- `pyproject.toml`: `dev` moved from `[project.optional-dependencies]` to
  `[dependency-groups]` (installed by `uv sync`, never by the image). `uv.lock` pins all
  138 packages; `.python-version` = 3.13 (same as the image); `requires-python` stays
  `>=3.11`.
- `make install` = `uv sync --extra bench` + hooks; every Makefile command runs through
  `uv run`; `make lock` and `make sync-all` added.
- CI: `astral-sh/setup-uv` with cache, `uv sync --locked --extra bench` (fails when
  `uv.lock` is stale).
- Image: uv 0.11.29 copied from `ghcr.io/astral-sh/uv`, `uv sync --locked --no-dev
  --extra media` into `/opt/venv`; dependencies in their own cached layer.
- Pre-commit mypy hook: `uv run mypy src/neuroroute`.

## D-041 — API hardening: readiness, request ids, typed JSON errors, draining; no free calls

**Status:** accepted 2026-12-08 (user decisions, each the recommended option).

- **Health:** `/v1/health` stays liveness (always 200). New `/v1/ready`: 200 only once the
  runtimes in `api.yaml warm_on_start` (replay V1) are loaded; they are built in the
  background at startup so the first visitor does not wait. Cloud Run's startup probe
  points at it (`STARTUP_PROBE` in `cloudrun.env`), so a revision that cannot load its
  router never receives traffic.
- **One request id end to end:** `X-Request-ID` from the caller (if it matches
  `request_id_pattern`) or `r_<ULID>`; it is the pipeline's request id (spans, trace),
  echoed in the response header and every error body, and on a JSONL `http_request`
  access-log line (method, path, status, ms) for `/v1/` and `/api/` paths.
- **Errors keep `detail`** (the UI reads it) and add `code` and `request_id`. Typed errors
  map to statuses (table in docs/15); an unexpected exception is a 500 with a generic
  message and the stack trace only in the log. Before this, it was a plain-text 500 that
  the UI misreported as "API is not running".
- **Draining:** on shutdown `/v1/ready` turns 503, new `/v1/ask` calls get 503, in-flight
  ones get `drain_timeout_s` (8 s) before runtimes close; uvicorn
  `--timeout-graceful-shutdown 8` (Cloud Run kills 10 s after SIGTERM).
- **No free calls:** an OpenRouter reply without token usage was recorded as 0 tokens =
  $0, understating cost. Tokens are now estimated (characters ÷
  `usage_estimate_chars_per_token`, 4), the span gets `meta.usage_estimated=true` and a
  warning is logged.
- **Clock:** the rate limiter, the UI stream keep-alive, the UI's file-age and timestamp
  reads, and Whisper load timing now use the injected `Clock` (docs/06); the rate
  limiter's windows are tested with `ManualClock`.

## D-042 — Pinned images and actions, security scans in CI, image `base` built on every PR

**Status:** accepted 2026-12-08 (user decisions: digest/SHA pins + Dependabot; pip-audit,
npm audit, gitleaks and Trivy in CI; block on HIGH/CRITICAL with a fix; build the image
without private data on PRs; patch the base image in the Dockerfile).

- **Pins:** `python:3.13-slim`, `node:20-slim` and `ghcr.io/astral-sh/uv:0.11.29` by sha256
  digest; every action by commit SHA, at the newest release of the major already in use
  (major upgrades come as Dependabot PRs). Dependabot: weekly, for actions, image digests,
  `uv.lock` and npm.
- **Gate:** Trivy on `uv.lock` + `ui/package-lock.json` and on the built image, and
  `npm audit --audit-level=high`, fail on HIGH/CRITICAL findings that have a fix. pip-audit
  runs as a second opinion but only reports: it cannot filter by severity. gitleaks scans
  the tree in CI (the local hook still cannot build on this network).
- **Image on PRs:** the Dockerfile has a `base` stage (code, dependencies, config, UI) and
  a final stage that adds the router and replay data. PRs build `base` from a plain
  checkout, start it, check `/v1/health`, then scan it. The deploy job now also needs the
  scan jobs to pass.
- **Base image patched:** the first local scan of the pinned `python:3.13-slim` found 5
  HIGH findings with fixes: openssl / libssl3 / libzstd (Debian) and urllib3, msgpack and
  setuptools bundled in the image's own pip. The Dockerfile runs `apt-get upgrade` and
  removes that pip (the app runs from uv's `/opt/venv`). Lockfile scans (Trivy) and
  `npm audit` were clean at HIGH/CRITICAL on 2026-12-08.
- **gitleaks allowlist** (`.gitleaks.toml`): the first CI run failed on 22 false positives,
  the `dataset_key` cache hash in `artifacts/manifest.json`. The allowlist matches only
  that exact `dataset_key": "<hex>"` shape; a planted key in the same file is still caught.

## D-043 — Dependabot proposes minor/patch only; majors are planned upgrades

**Status:** accepted 2026-12-08 (user decisions after triaging the first 12 Dependabot PRs).

- **Why:** the first run opened PRs for Python 3.13 → 3.15 and Node 20 → 26 (bundled into
  one image-digest PR), vite 5 → 8, framer-motion 11 → 15, react-dom 19 without react 19,
  `@types/node` 26 for a Node 20 runtime, and a uvicorn floor bump that would have
  *downgraded* the lock (0.56.0 → 0.55.0). Each was either broken alone or a decision
  dressed as a bump.
- **Rule:** in `.github/dependabot.yml`, npm and Python ignore `semver-major`; the Docker
  `python` and `node` images ignore major and minor, so they get digest refreshes on the
  same tag only. Security updates are unaffected: `ignore` rules with only `update-types`
  apply to version updates, not security updates (GitHub docs).
- **Majors still allowed** for GitHub Actions: a new major of an action PR CI runs
  (checkout, setup-node, setup-uv) is proven by a green PR. `google-github-actions/auth`
  and `setup-gcloud` run only in the deploy job, so they are merged on their own and the
  deploy watched; a failed deploy leaves the previous revision serving, and the merge is
  reverted.
- **Planned instead:** one UI upgrade task (react + react-dom 19, vite, plugin-react,
  framer-motion together, tested), and Python/Node version changes as their own decisions
  (`.python-version`, `uv.lock`, Dockerfile tags, CI together).

## D-044 — UI on React 19, vite 8, plugin-react 6, `motion` 15; React Flow stays on 12

**Status:** accepted 2026-12-08 (user decisions: the planned set only, `@xyflow/react` 13
separately later; switch `framer-motion` to its new name `motion`; verify with build and
before/after screenshots; deliver as a PR).

- **Versions:** react / react-dom 19.3.1 (+ types 19.3), vite 8.4.1, @vitejs/plugin-react
  6.3.1, `motion` 15.0.1 replacing `framer-motion` (imports now `motion/react`, same API).
  vite 8 needs Node ^20.19 or ≥22.12; CI and the Dockerfile use Node 20.x latest.
- **Regression found and fixed:** after the upgrade the whole pipeline graph went blank as
  soon as a request was focused. `PipelineView`'s `onNodesChange` kept only position and
  selection changes and dropped React Flow's `dimensions` changes; `shownNodes` copies
  every node when a request is focused, so the copies had no `measured` size, and React
  Flow 12 renders unmeasured nodes with `visibility: hidden` and does not re-measure (the
  DOM did not change). It worked under React 18 by timing. The handler now stores
  `measured`. Checked headless, 3 runs per build: old build drawn, upgraded build blank,
  upgraded + fix drawn and identical to the old build.
- **Found, not fixed here:** in the source switch's **Auto** mode the UI opens the live
  stream only after a query is sent; a replay answer takes ~3 ms, so its spans are often
  missed (Requests stays 0). Same in the React 18 build. Selecting **Live** first avoids it.

## D-045 — The DAG UI follows the orchestrator, and never presents stand-in runs as Jev

**Status:** accepted 2026-12-08 (user decisions: remove the speculative path; draw the
model's own tool calls as separate edges; fix both graphs; price stand-in runs at $0 with
stand-in labels; simulate tool-call rounds). `simulator.reactive_tool_share: 0.30` is an
**assumption pending user approval**.

- **Pipeline graph** now matches `pipeline/orchestrator.py`: Signals → Reflex cache →
  Estimator (every request is probed at T0; a miss continues), so `signals → estimator` is
  replaced by `cache → estimator`. The speculative `signals → small` path is removed: the
  pipeline has none (the simulator's `speculative_share` and the legend entry go too).
  `small → confidence` / `medium → confidence` are removed: the planner always adds the
  verify node and Confidence is the verifier's PASS / FAIL alone. New dotted "tool call"
  edges `medium → tools` / `large → tools` show the executor's reactive tool rounds (T2 ≤ 1,
  T3 ≤ 2; T1 has none), separate from planner prefetch.
- **Labels** updated to the code: Signals are trace-only; Estimator subtitle is
  "V1 · ours" (D-035 numbering, was "V2"); Verifier "other family (V1) · Jev (V2)";
  Response "verified or flagged" and Abstain "no answer at all" (D-032).
- **Training graph:** adds the `knn` step (D-022, ships with the router); `Estimator V2` →
  `Estimator V1 (ours)` (config key `onnx_router->estimator_v1`); the Jev nodes are
  relabelled **Jev stand-ins (local)** since those runs used laya and startlux (D-030,
  D-033).
- **Stand-in runs cost $0.** `api/ui_data.py` priced jev_eval runs as input tokens × Jev's
  price and labelled their latencies "Jev p50 / p95"; nothing was billed and the
  latencies were the stand-ins'. They now count $0 with "stand-in" labels, so Training's
  API spend is only billed money; `training.jev_price_in_per_mtok` is removed.

## D-046 — UI names V1 "Trained router"; graph labels follow the request's version

**Status:** accepted 2026-12-08 (user decisions: name V1 "Trained router" instead of
"(ours)"; the graph's labels follow the focused request's version, else the query bar's
choice; label the routing step "Router (Jev)" in V2; fix the Training tab's wording).

- **Names:** the query bar reads "V1 · Trained router" / "V2 · Jev"; the answer header
  "V1 · Trained router + LLM check" (live), "V1 · Trained router" (replay, where the check
  is a stored score, not an LLM) or "V2 · Jev routes and checks".
- **Graph:** the Estimator / Verifier subtitles were fixed to V1 even for V2 requests. They
  now show the version the focused request ran, else the query bar's choice; simulated
  requests model V1. For in-flight requests, `RequestStart` now carries `version` (default
  v1, so older span files still read).
- **What happened:** in V2 the routing step is labelled "Router (Jev)".
- **Training tab:** "ours AUC" → "V1 router AUC"; the jev_eval blurb compares stand-ins with
  the V1 router; the stub-run note no longer implies other runs called Jev.

---

## D-047 — Replay plays back the 40 recorded pilot prompts, V1 and V2

**Status:** accepted 2026-12-08 (user decisions: replay uses the 40 prompts the evals ran
on, not SPROUT; play back the recording rather than re-run the pipeline; real recorded
timing; show the benchmark grade; a picker with all 40; commit the recordings; keep SPROUT
replay for the CLI and benchmark only; greetings run the real T0 path; no GPT-4o baseline
in replay).

- **What replay is now:** the API's replay mode answers one of the 40 pilot prompts by
  playing back that prompt's recorded benchmark run: V1 from
  `bench-public-pilot-20261207T130607Z` (scores from `scores_regraded.jsonl`) and V2 from
  the strict run `bench-public-pilot-v2strict-20261207T131940Z` (D-038). Fresh ids and
  timestamps; each span is written when it finished in the recording
  (`api.yaml replay_set.time_scale`). Latency, cost, escalations and verifier verdicts are
  real, because they are the recorded ones. The V2 recordings called the real Jev
  (`jev-latest` through OpenRouter), so V2 now works in replay with no new Jev calls.
- **Grade:** the answer card shows the benchmark's score for the recorded answer against
  the dataset's reference answer, so a wrong answer that the verifier passed is visible.
- **Everything else:** greetings get the T0 template from a T0-only runtime
  (`build_runtime(..., t0_only_miss=...)`), which loads no router, no Jev key and no SPROUT
  and has the answer cache off. Any other text is a `replay_miss` 422 that asks for Live.
- **Data:** `deploy/replay/pilot40.jsonl.gz` (80 recordings, ~130 kB), written by
  `bench/reporting/export_replay_set.py`, is committed. The image's `base` stage copies it.
  The SPROUT demo extract left the image and the build-inputs bucket sync, and its
  exporter `training/data/export_replay_subset.py` was deleted. A test checks
  the set still reproduces the pilot quality (V1 0.888, V2 strict 0.823).
- **Unchanged:** `neuroroute ask --mode replay` and the benchmark's replay mode still answer
  from SPROUT with the stand-in verifier.
- **Matching** ignores whitespace, because the single-line query box drops the prompts'
  line breaks.

---

## D-048 — V3 (future work): a home-grown Jev-like judgment model

**Status:** planned, not started (user decision 2026-12-08).

V3 would replace Jev with our own model of the same kind (D-002: a judgment model that
returns typed answers with probabilities, not an encoder), trained from scratch and run
inside NeuroRoute, answering the routing and checking questions in one local call.

- **Why:** V2 depends on an outside service, and every request pays Jev's network calls
  (pilot p50: routing 507 ms, checking 368 ms). V3 would remove the dependency.
- **Goal, not a measurement:** route and check locally in tens of milliseconds, as V1's
  router already does (~30 ms).
- **Blocked on:** far more labelled training data and GPU time than the project has.
- The README lists V3 in the Versions table as future work.

---

## D-049 — README results: pilot only, plus a labelled 300-prompt projection

**Status:** accepted 2026-12-08 (user decisions: remove the 167-prompt SPROUT results;
reword the GPT-4o latency footnote; add a 300-prompt projection, clearly labelled, instead
of running the 260 unrun prompts).

- **Removed:** the D-032 167-prompt table. It was SPROUT, not the public set the pilot
  uses. The numbers stay in D-032.
- **Footnote:** all 40 prompts were answered and scored for every policy; only GPT-4o's
  latency is invalid (28 answers reused from the slow-network run).
- **Projection** (`bench/reporting/project_n.py`): pilot point estimates with interval
  widths at n = 300, from a paired bootstrap that draws 75 prompts per dataset from that
  dataset's 10 pilot prompts. Projected: GPT-4o 0.863 [0.841, 0.884]; V1 0.888 [0.867,
  0.909], vs GPT-4o +0.026 [+0.013, +0.038] (+0.0255); V2 strict 0.823 [0.792, 0.851], vs GPT-4o
  −0.039 [−0.060, −0.021]. These intervals are too narrow (10 prompts per dataset cannot
  represent 75), and V2's cutoff was tuned on the pilot. **Not results**, and never to be
  cited as results.
- **Cost to run the other 260:** about $0.90 at the pilot's billed cost per prompt
  (GPT-4o $0.31, V1 $0.38, V2 strict $0.22, judging included).

---

## D-050 — README states results without the prompt count; result files are committed

**Status:** accepted 2026-12-08 (user decisions: the README names the datasets, not how many
prompts were run; the projection leaves the README; commit the result files, unlinked from
the README; reword the count-bearing footnote).

- **README:** the results table and text name the four datasets and keep the 95 % intervals,
  without prompt counts. The 300-prompt projection section is removed; it remains in D-049
  and `bench/reporting/project_n.py`. The GPT-4o footnote now says "some of its answers"
  were reused.
- **Results:** `results/pilot/` holds both pilot runs' reports, per-answer scores and the
  sample, so every number can be checked. It shows the real count (40 prompts).

---

## D-051 — The website no longer shows the Training tab

**Status:** accepted 2026-12-08 (user decisions: the tab is of no use to visitors; hide it
rather than delete the code).

- The header's Request pipeline / Training tab bar is removed; the app always shows the
  pipeline view.
- Kept, unused by the UI: `ui/src/training/`, the `/api/stream/training` endpoint, its
  tests and the run reports in the image (the measured router latency still reads them).
- README "Try it" and the deployment smoke-test steps no longer mention the tab.

---

# Open questions

Each needs an owner and a date. Blockers are marked.

## Q-001 — Which concrete models? **(blocker for V0-M3)**

> **2026-11-29:** `small`, `medium`, `large` and `verifier` resolved by D-013. `tiny` and
> the judge remain open.

Need provider and model for `tiny`, `small`, `medium`, `large`, `verifier`, plus the LLM
judge. Constraints:

- `verifier` must be a **different family** from `large` (D-008)
- Judge must be a different family from every generator *and* verifier
- `small` must be fast enough that T1 total stays under 120 ms — which in practice means
  the provider's own latency, not just the model's size, is the deciding factor
- Needs logprobs exposed, or confidence signal 2 is unavailable
  ([04](04-confidence-and-escalation.md#signal-2--token-logprobs))

**Depends on:** which API keys the team actually has. Resolve first.

## Q-002 — Jev access **(blocker for V2)**

> **2026-12-06 (corrected by D-033):** answered "no access". Jev API access was never
> obtained, so V2 is not built (V0 → V1). A Jev-like open model, laya, was tested locally
> as a stand-in and predicted worse than the trained router. (An earlier note here said
> access was obtained; that was wrong.)
>
> **2026-12-07: resolved (D-035).** A TypeSafe API key was obtained; `GET /v1/models` lists
> `jev-latest` and `jev-preview`. Jev was tested as V2 on the real API.

Early access with a waitlist. Who has applied? When?

Until granted, V2 cannot start. V1-M0's latency probe needs real access.
[07](07-version-plan.md#v1-m0-is-a-gate-not-a-task) lists the decision table for each
possible outcome, including "no access granted" — in which case we go V0 → V1 directly and
document the vendor-access risk.

## Q-003 — Which modalities do we actually implement?

The brief lists vision and audio. Both add a latency floor above the easy tier by
construction ([01](01-system-architecture.md#modality-nodes)).

Options: (a) both, ~20 benchmark items each; (b) vision only; (c) stub both with a
clearly-labelled passthrough and spend the time on routing quality.

Recommendation: **(b) vision only**, properly, plus an audio stub. One working modality
demonstrates the capability; two half-working ones demonstrate neither. Decide by V0-M4.

## Q-004 — `doc_search` corpus and backend

What documents? BM25 or a vector index?

Recommendation: BM25 over a small hand-assembled corpus (a fictional company's policies —
easy to write, easy to verify answers against, and makes the demo narrative coherent).
Swap in a vector index only if the benchmark shows retrieval quality is the bottleneck;
the tool interface makes that a drop-in change.

## Q-005 — Deadline and team split?

Not in the brief PDF. Needed to decide whether V1 is realistic and whether V3 is worth
mentioning. The milestone list in [07](07-version-plan.md) is ordered but not dated.

Also: who owns which stage? The repo is structured so stages are independently buildable
behind protocols — but only if owners are assigned and the contracts in
[09](09-data-contracts.md) are frozen early.

## Q-006 — Demo surface?

A judge watching the tier distribution shift as they type easy vs. hard questions
understands the project in seconds. Options: CLI with live output, a small web dashboard,
or a side-by-side NeuroRoute-vs-always-large comparison view.

Recommendation: **side-by-side comparison**, showing both answers with cost, latency and
tier for each. It demonstrates the claim rather than describing it. `client_hints.force_tier`
([09](09-data-contracts.md#stage-1--request)) exists to support exactly this.

## Q-007 — Does the dataset need human quality labels?

The LLM judge needs validation ([08](08-benchmark-plan.md#scoring-quality)). Plan: hand-score
~30 items and report judge–human agreement. Who does that, and when?
