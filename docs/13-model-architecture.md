# 13 — Model Architecture and Training (V1)

How the trained estimator is built. Pairs with
[12 — Dataset Plan](12-dataset-plan.md), which covers where the data comes from.

**Companion to, not a replacement for,
[02 — Complexity Estimator](02-complexity-estimator.md).** Doc 02 says what the estimator
must output; this doc says how we learn it.

---

## 1. What "our own model" means here

A frozen pretrained encoder with trained heads **is** our own model. We design the
architecture, build the dataset, train the heads on our labels, calibrate them, and ship
the weights.

The encoder is a `text → vector` function. It is infrastructure, in the same sense that
numpy is infrastructure for matrix math.

The real question is not *whose model* but **how much of the stack do we train** — and
that is decided by one thing: how much labelled data we have.

---

## 2. The architecture ladder

| # | Approach | Trainable params | Data needed | At our ~2,400 rows |
|---|---|---|---|---|
| 0 | Rules (V0) | 0 | none | works, weak |
| 1 | TF-IDF + LogReg / GBM | ~5K | ~500 | **strong — do not skip** |
| 2 | Frozen encoder + linear probe | ~2K / head | ~500 | **strong** |
| 3 | Frozen encoder + MLP heads | ~50K / head | ~2,000 | **recommended** |
| 4 | Fine-tune top 2 encoder layers | ~7M | ~8,000 | overfits |
| 5 | Full fine-tune | ~23M | ~15,000+ | badly overfits |
| 6 | Train from scratch | ~23M | ~1,000,000+ | **fails completely** |

### Why from-scratch fails

A from-scratch model must learn **English first**, then our task. That is where the
millions of examples go — learning that "ibuprofen" and "paracetamol" are related, that
"is X safe" asks about risk, that "15% of $240" implies arithmetic. That is language
understanding, and it is ~99% of the work.

At 2,400 rows a from-scratch transformer learns keyword matching. It would **lose to our
V0 heuristics** and cost a week.

Rough intuition on data-to-parameter ratio — not a law, but directionally right:

```
linear probe     2,400 examples /   2K params  ≈ 1.2 examples per parameter   ✅
MLP heads        2,400          /  50K         ≈ 0.05   ⚠️ fine on frozen features
full fine-tune   2,400          /  23M         ≈ 0.0001 ❌
```

**A GPU does not fix this.** Data is the binding constraint, not compute. Unlimited GPU
hours would only overfit 23M parameters faster. The pretrained encoder is precisely how we
*skip* needing a million examples: someone already spent that compute learning English, and
we spend our 2,400 rows learning the routing task on top.

### When we climb higher

Rung 4 becomes right at ~10,000 labelled rows. The honest path there: ship V1 with frozen
heads, log real traffic, label it with oracle replay
([12](12-dataset-plan.md#4-oracle-labels-expensive-ground-truth--for-oracle_tier-only)),
then fine-tune. That is a later version of V1 — earned by having the data, not assumed.

---

## 3. What each head predicts

Four heads ([12](12-dataset-plan.md#what-we-actually-predict--four-heads-not-six) explains
why four and not six). They are **three different problem types**, and conflating them is
the most common bug in this kind of system.

| Head | Classes | Problem type | Output | Loss |
|---|---|---|---|---|
| `domain` | 7 | plain multi-class | softmax | cross-entropy |
| `difficulty` | 5 | multi-class, **ordered** | softmax | CE + distance weighting |
| `risk` | 5 | multi-class, **ordered**, imbalanced | softmax | CE + class weights |
| `tools` | 6 | **multi-label** | **sigmoid** | BCE |

### The multi-label trap

`tools` is the one that breaks if treated like the others. Softmax forces outputs to sum
to 1 — it assumes exactly one class is true. But a request can need `calculator` **and**
`doc_search` simultaneously.

```python
# ✗ WRONG — softmax cannot express "both"
nn.Linear(D, 6) + CrossEntropyLoss()
#   → calculator 0.50, doc_search 0.50   ("half of each" — meaningless)

# ✓ RIGHT — six independent yes/no questions
nn.Linear(D, 6) + BCEWithLogitsLoss()
#   → calculator 0.93, doc_search 0.79, clock 0.02
```

The downstream planner reads
`any(p > 0.5 for p in needs_tools.values())`
([03](03-routing-tiers-and-tools.md#tier-selection)), which only makes sense with
independent per-tool probabilities.

### Ordinality — real, but do not over-engineer first

`trivial < simple < moderate < hard < expert` is ordered, and routing cost is roughly
proportional to tier distance. Predicting `expert` when the truth is `simple` is a worse
error than predicting `moderate`, and plain cross-entropy treats them as equally wrong.

**Start with plain cross-entropy anyway.** Then read the confusion matrix:

| Confusion pattern | Action |
|---|---|
| Errors mostly **adjacent** (trivial↔simple) | Leave it. Ordinal loss buys little. |
| Errors **distant** (trivial↔expert) | Add distance weighting, or CORAL. |

One plot decides whether the complexity is earned. Do not pay for it up front.

### Risk needs an asymmetric loss

Under-predicting risk (routing a critical question cheap) costs far more than
over-predicting it. Weight the loss accordingly.

This is the training-time expression of D-004, *uncertainty routes upward*. If the loss and
the routing policy disagree, the model fights the router.

Also: **report per-class recall for `risk`**, never overall accuracy. 97% accuracy with 40%
recall on `critical` is a system that will eventually hurt someone.

---

## 4. The rejected alternative: one head that predicts the tier directly

```python
nn.Linear(D, 4)     # → T0 | T1 | T2 | T3
```

Tempting: one head, four classes, and oracle replay gives exactly this label.

**Rejected**, for one structural reason: `risk` is not used only to pick a tier. It also
sets the **confidence threshold** that decides when to stop
([04](04-confidence-and-escalation.md#thresholds-scale-with-risk)):

```yaml
thresholds:  none: 0.50   low: 0.70   medium: 0.80   high: 0.90   critical: 0.95
```

Predict only the tier and there is no risk value, so the escalation controller loses its
main input and the two-axis insight (D-003) collapses.

Secondary loss: explainability. "T3" is an answer; "risk=high, domain=medical, needs
web_search" is an explanation a judge can interrogate.

**Keep it as a baseline anyway.** It is one more row in the comparison table, it costs
twenty lines, and if direct tier prediction beats the composed pipeline that is something
we need to know.

---

## 5. Architecture

```
                      request text
                           │
         ┌─────────────────▼──────────────────┐
         │   FROZEN encoder                   │   bge-small-en-v1.5
         │   ~33M params, CPU, ~10 ms         │   or all-MiniLM-L6-v2
         └─────────────────┬──────────────────┘
                           │ 384-d
                           │
                  ┌────────▼─────────┐
                  │  concat Signals  │   length band, has_arithmetic,
                  │  features (~20d) │   risk_lexicon_hits, has_url …
                  └────────┬─────────┘
                           │ ~404-d
       ┌───────────┬───────┴────┬────────────┬──────────────┐
       ▼           ▼            ▼            ▼              ▼
  ┌─────────┐ ┌────────┐  ┌─────────┐  ┌─────────┐   ┌────────────┐
  │difficulty│ │  risk  │  │ domain  │  │  tools  │   │ tier       │
  │ softmax5 │ │softmax5│  │softmax7 │  │sigmoid6 │   │ (baseline) │
  └────┬─────┘ └───┬────┘  └────┬────┘  └────┬────┘   └────────────┘
       └───────────┴────────────┴────────────┘
                           │
              per-head calibration (isotonic / temperature)
                           │
                   ComplexityVerdict
```

**Concatenate the `Signals` features.** They are already computed in stage 2, they are
free, and explicit features help a lot at small N. Discarding them wastes work the pipeline
has already done.

### Heads are independent

With a frozen encoder there is no gradient interaction between heads. Each is a separate
model over the same precomputed features. That gives three properties worth protecting:

- retrain one head without touching the others
- swap one head in production independently
- calibrate each head on its own

---

## 6. Precompute the embeddings once

The single biggest iteration-speed win:

```python
# ONCE — ~30 s for 2,400 rows on CPU
emb = encoder.encode(df.text.tolist(), batch_size=64)     # (2400, 384)
X   = np.hstack([emb, signals_matrix])                    # (2400, ~404)
np.save("cache/embeddings.npy", X)
```

After this, **every head trains in seconds**. The risk head can be retrained fifty times in
a coffee break. Cache keyed by encoder name + dataset hash so a dataset change invalidates
it.

---

## 7. Start with scikit-learn, not PyTorch

Rungs 1–2 need no deep-learning framework:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.calibration import CalibratedClassifierCV

# --- multi-class heads -------------------------------------------------
difficulty = LogisticRegression(max_iter=1000, class_weight="balanced")
risk       = LogisticRegression(max_iter=1000, class_weight="balanced")
domain     = LogisticRegression(max_iter=1000)

# --- multi-label head --------------------------------------------------
tools = OneVsRestClassifier(LogisticRegression(max_iter=1000))

# --- fit on train ------------------------------------------------------
risk.fit(X_train, y_train["risk"])

# --- calibrate on the HELD-OUT calibration split -----------------------
risk_cal = CalibratedClassifierCV(risk, method="isotonic", cv="prefit")
risk_cal.fit(X_calibration, y_calibration["risk"])
```

Why this first:

- `class_weight="balanced"` handles the `critical` imbalance in one argument
- `CalibratedClassifierCV` delivers the calibration the entire confidence architecture
  depends on, without hand-implementing temperature scaling
- coefficients are inspectable — you can *show* which features drive a high-risk prediction
- trains in seconds; no CUDA, no environment problems the night before a demo

Move to torch MLP heads only when the linear probes measurably underperform.

---

## 8. Calibration

Non-negotiable, and it needs its own split.

1. Fit heads on `train`
2. Fit calibration on `calibration` — **never used for training, never for eval**
3. Report **ECE per head**; target < 0.10
4. Ship a reliability diagram

Temperature scaling fit on training data is meaningless: the model is already overconfident
there. A confidence-driven architecture whose confidences are uncalibrated cannot justify
any of its own decisions, and the reliability diagram is the artifact that proves we are
not in that position.

---

## 9. What we train and report

Train all five. They cost minutes in total, and the comparison *is* a result.

| Estimator | Routing acc. | Risk recall (critical) | ECE (risk) | p95 latency | Train time |
|---|---|---|---|---|---|
| V0 rules | | | — | < 1 ms | — |
| TF-IDF + LogReg | | | | ~2 ms | 10 s |
| TF-IDF + GBM | | | | ~3 ms | 60 s |
| Frozen + linear probe | | | | ~10 ms | 30 s |
| Frozen + MLP heads | | | | ~10 ms | 3 min |
| *(baseline)* direct tier head | | — | | ~10 ms | 30 s |

"We tested five approaches at our data scale, here is what won, with calibration curves" is
a substantially stronger submission than asserting one architecture. It also de-risks the
build: if the MLP overfits, two working fallbacks are already measured.

> **Done, then removed (D-018).** The TF-IDF baseline was run (v1–v5, §12). It lost to the
> LightGBM router and was removed from the project.

**Do not skip the TF-IDF baseline.** At this data scale classical ML frequently matches
neural approaches, it is interpretable, and it calibrates trivially. If it wins, that is an
interesting finding, not an embarrassment.

Also required, per head:

- confusion matrix (decides the ordinal question — §3)
- reliability diagram
- per-class recall, especially `risk`
- performance broken down by `label_source` — see §11

---

## 10. Pipeline

```
training/
├── embed.py              encoder + Signals → cache/embeddings.npy
├── train_heads.py        all five estimators, all heads
├── calibrate.py          isotonic / temperature on the calibration split
├── evaluate.py           tables, confusion matrices, reliability diagrams
└── export.py             → artifacts/ + manifest entry
```

### Milestones

| ID | Deliverable | Exit criterion |
|---|---|---|
| M-M1 | `embed.py` + cached embeddings | 2,400 rows embedded in < 60 s, cache invalidates on dataset change |
| M-M2 | TF-IDF + LogReg, all heads | Beats V0 rules on routing accuracy |
| M-M3 | Frozen + linear probe | Beats TF-IDF, or we learn it does not |
| M-M4 | Direct-tier baseline | One more row in the table |
| M-M5 | `calibrate.py` + ECE report | ECE < 0.10 on every head |
| M-M6 | MLP heads | Only if M-M3 leaves headroom |
| M-M7 | `TrainedEstimator` behind the protocol | Contract suite passes; p95 < 15 ms |
| M-M8 | Full comparison table + charts | §9 filled with measured numbers |

M-M7 is the integration point: the estimator must satisfy the `ComplexityEstimator`
protocol and pass the **same contract suite** as V0
([06](06-coding-patterns.md#rule-8--three-test-layers)). That suite is what actually
guarantees the estimators are swappable.

---

## 11. Failure modes to watch

**Learning provenance instead of the task.** Harvesting from MedQA and labelling it all
`risk=high` teaches *"medical vocabulary ⇒ high risk"*. Approximately right; will not
generalize.

Detection: report performance split by `label_source`. Strong on `rule`-labelled rows and
weak on `human`-labelled ones means the shortcut was learned.
Defence: the hand-written adversarial subset — high-risk items that do not look like
MedQA, and low-risk items that use medical words.

**Leakage through the shared encoder.** One split assignment per row, used by every head.
Per-head splits leak ([12](12-dataset-plan.md#splits--one-assignment-shared-by-every-head)).

**Near-duplicate inflation.** Public datasets repeat themselves. Dedupe before splitting, or
eval scores are fiction.

**Overconfident `critical`.** The rarest class with the highest cost of error. Watch
per-class recall and the reliability diagram in that bin specifically, not the aggregate.

**Silent encoder change.** Swapping `bge-small` for `MiniLM` changes the feature space and
invalidates every trained head and every calibration. The encoder name belongs in
`artifacts/manifest.json` and in the embedding cache key.

---

## 12. SPROUT tier head

The first trained head. Decisions D-013 (tier models) and D-014 (trained before the
benchmark).

**Labels.** `CARROT-LLM-Routing/SPROUT-o3mini` grades our exact T1/T2/T3 models on ~43K
prompts. Label = the cheapest tier whose judge score ≥ `labels.sufficient_score`; rows no
tier solves get `labels.unsolved_label` (T3, per D-004). This is the §4 direct-tier head,
trained on real outcomes. It does **not** replace the risk head (§4's objection still
holds); risk, domain and tools need the [12](12-dataset-plan.md) dataset.

**Splits.** SPROUT train / validation / test → our train / calibration / eval. Exact
duplicates are removed across splits (train wins), and calibration/eval rows whose cosine
similarity to any train row is ≥ `dedupe.near_dup_cosine` are excluded.

**Routing rule evaluated.** Cumulative probability: send to the cheapest tier `t` with
P(cheapest sufficient tier ≤ t) ≥ τ. Higher τ routes up more. The τ sweep gives a
cost/quality curve against always-T1/T2/T3 and the oracle, using SPROUT's real per-model
scores and token counts with prices from `config/base/models.yaml`.

**Cleaning** (`training/data/clean.py`, keys under `cleaning:` in the config). The estimator
sees `router_text`; the raw `prompt` is kept beside it.

| Problem found in SPROUT | Fix | Applies to |
|---|---|---|
| Source-identifying instruction templates (every MMLU-Pro row, all RAGBench, MuSR) | strip regex prefixes (`strip_prefixes`) | all splits |
| Question at the end of 3–87K chars of context; encoder truncation cut it | move the trailing `Question:` part to the front (`question_first_*`) | all splits |
| Asymptote `[asy]` diagram source in MATH | replace with `[diagram]` (`replace_patterns`) | all splits |
| Inputs far beyond the encoder window | cap at `max_chars` (the router further truncates to 128 tokens, D-017) | all splits |
| Rows no tier solves (~8%): every routing choice fails | drop (`drop_unsolved`) | train + calibration |
| Partial-credit judge scores | drop (`partial_credit_band`) | train + calibration |
| Near duplicates within train | keep the first (`dedupe.near_dup_cosine`) | train |

Label filters never touch eval, so routing numbers reflect real traffic.

**Second head — `medium_suffices`.** Binary: does T2's answer score ≥ `sufficient_score`?
Routed as "escalate T2 → T3 when P(yes) < threshold" and compared with *random* escalation at
the same rate, which is the fair baseline for any escalation policy.

**Two-step 3-way routing** (run `sprout-tier-v3-twostep`). The 3-class head could not learn
the middle class ("T1 fails *and* T2 succeeds"), so the 3-way choice is made from two binary
heads instead: `small_suffices` (T1 ok?) and `medium_suffices` (T2 ok?). Route T1 if
P(small ok) ≥ a, else T2 if P(medium ok) ≥ b, else T3. Every (a, b) on
`routing_eval.two_step_grid` is evaluated; the report gives the cost/quality Pareto frontier,
random routing with the same tier shares at each frontier point, and the cheapest point
reaching each of `routing_eval.quality_targets` × always-T3 quality.

**Soft labels** (`labels.peers`, `labels.peer_self_weight`). Each binary head is also trained
on its own outcome smoothed with two similar-accuracy SPROUT models; calibration and eval
still use the tier model's own hard outcome. Measured result: no improvement over hard
labels (AUC within ±0.01), so hard labels remain the default.

**Knob selection is held out** (fixed in run `sprout-tier-v5-heldout-select`). SPROUT's
validation split is halved by row id (`calibration.selection_fraction`): `calibration` fits
isotonic calibration, `selection` chooses τ / thresholds / two-step (a, b) for each quality
target, and eval only scores the choice and reports `met_on_eval`. Earlier runs chose knobs on
eval and over-stated savings by a few percent; several targets that looked "met" now miss by
≤ 1.1 points of quality, which is the honest size of selection noise with ~2.7K selection rows.

Held-out results (T1 = Llama 3.1 8B; always-T3 = 0.837 at $4.99 / 1k on eval):

| Policy | 95 % target | 98 % target | 99 % target |
|---|---|---|---|
| Escalate T2 → T3 only (TF-IDF LogReg) | $0.35 (−93 %) met | $2.75 (−45 %) met | $2.75 (−45 %) met |
| Two-step 3-way (TF-IDF LogReg) | $0.32 missed (94.5 %) | $2.31 (−54 %) met | $2.73 (−45 %) met |
| Two-step 3-way (GBM stack) | $0.59 missed (95.0 %) | $2.35 (−53 %) met | $2.94 missed (98.8 %) |

The 95 % row is essentially "always T2" (95.2 % of T3 quality at $0.35). Better AUC (GBM) does
not yet translate into reliably cheaper targets.

**Not yet included:** the stage-2 `Signals` features (§5); stage 2 isn't built yet.

```
python -m training.data.prepare_sprout   # parquet -> training/cache/sprout_labels.parquet
python -m training.features.embed            # bge-small embeddings + near-dup mask, cached
python -m training.models.train_tier       # train, calibrate, evaluate, export
```

Outputs: `runs/<run_id>/report.json`, `reliability.png`, `cost_quality.png` (gitignored),
heads under `artifacts/heads/<run_id>/` (gitignored), and an entry in the committed
`artifacts/manifest.json`.

Config: `training/configs/sprout_tier.yaml`. Raw SPROUT parquet goes in
`training/cache/sprout/` (gitignored); download the five `data/*.parquet` files from the
dataset repo.

### Improving the heads (`training/train_improved.py`, removed by D-018)

> **Historical.** This script and TF-IDF were removed by D-018. The results below are kept
> as the record of what was tried.

Run `sprout-improve-v1`, T1 = Llama 3.1 8B (D-015). Config under `improve:` and
`labels.difficulty_models`.

**Ceiling check first.** On SPROUT test, predicting a tier model's pass/fail from the *actual
outcomes* of the other 13 models reaches AUC ≈ 0.90 (T1) / 0.91 (T2); from the single most
similar model, ≈ 0.78 / 0.76. A prompt-only router at 0.78 is already at the
"one similar model" level; the rest of the gap to 1.0 is single-attempt luck that no
pre-generation router can see.

| Method | AUC small | AUC medium |
|---|---|---|
| LogReg on TF-IDF (baseline) | 0.778 | 0.781 |
| LogReg on bge-small | 0.771 | 0.765 |
| Idea 1: regress fraction-of-14-models-passing (bge-small) | 0.772 | 0.763 |
| Idea 1: same, TF-IDF | 0.788 | 0.775 |
| **Idea 2: gradient boosting on embeddings + text features + stacked OOF predictions** | **0.798** | **0.806** |

Idea 2 is the best ranker (+0.02 / +0.025 AUC; eval n ≈ 5.5K, so roughly 3 standard errors).
Idea 1 alone is mixed but feeds idea 2 as a feature. Two-step routing cost at 98–99 % of
always-T3 quality barely moves (≈ $2.30 / $2.65 per 1k for both GBM and TF-IDF LogReg): at
those targets cost is dominated by T3 escalations, and differences of this size are within
the grid-selection noise noted above.

### The router: LightGBM heads (`training/models/train_lgbm.py`, D-016 → D-018)

Per head, a LightGBM over the bge-small embedding of the first
`encoder.routing_max_seq_length` = 128 tokens (D-017) plus the 11 hand features in
`training/features/features.py`. There is no TF-IDF input (D-018). Early stopping uses a 10 %
stratified slice of **train**. Isotonic calibration is fit on `calibration`, knobs are
chosen on `selection`, and scores are reported on `eval`. The reference baseline is
`lr_emb`, logistic regression on the same embedding.

Config: `lgbm:` in `training/configs/sprout_tier.yaml` (`n_estimators`, `learning_rate`,
`num_leaves`, `min_child_samples`, `feature_fraction`, `bagging_fraction`, `bagging_freq`,
`lambda_l2`, `early_stopping_rounds`, `early_stopping_fraction`, `latency_samples`,
`latency_budget_p95_ms`, `head_params`). `head_params` holds per-head overrides of
`num_leaves`, `min_child_samples`, `feature_fraction`, `bagging_fraction`, `lambda_l2` and
`learning_rate`, set by `training/experiments/tune_lgbm.py` (config `lgbm_tune:` with `run_name`,
`select_on` and `grid`). The tuner ranks settings on calibration + selection, never on
eval (D-019).

Artifact: `artifacts/heads/<run>/lgbm.joblib` = `{heads: {small_suffices, medium_suffices}
→ calibrated LightGBM, encoder, routing_max_seq_length, hand_features}`. Load it with
`training.models.router.LgbmRouter(cfg, run_id, target="99%")`: `.probs(texts)` and
`.route_one(text)`.

Each head averages `lgbm.n_seeds` = 5 LightGBMs with consecutive seeds (`SeedEnsemble`,
D-020); `training/experiments/tune_seeds.py` chooses the count on calibration + selection
(`lgbm_tune.seed_counts`, `lgbm_tune.seed_auc_tolerance`).

Current run `sprout-lgbm-v5-seeds-20261130T023400Z`: AUC 0.797 / 0.799 (small / medium),
ECE 0.046 / 0.072, train AUC 0.942 / 0.980. Routing on M1 CPU, one thread, takes 19.4 ms
p50 and 27.3 ms p95. Numbers and history are in D-016 to D-020.

There is no retrieval head: RAG is the `doc_search` tool (D-001).

The 512-token embeddings are used only for near-duplicate removal. The router's
128-token embeddings come from `training.features.embed.routing_embeddings` and are cached like
the full-length file.

**macOS gotcha:** LightGBM and torch each load their own `libomp`. A multi-threaded torch
op in the same process after LightGBM has trained deadlocks in the OpenMP join barrier.
The latency check sets `torch.set_num_threads(1)` and runs last, after the report is saved.

### Routing latency (`training/export/onnx_router.py`)

Tries to bring D-016's routing p95 under 20 ms. The encoder is exported to ONNX
(`torch.onnx.export(dynamo=True)`; the legacy exporter segfaults with torch 2.15 on macOS)
and dynamic-quantized to int8. Each (routing length, precision) is refit and scored. Train
rows are embedded with torch; held-out rows with the serving encoder. Config: `onnx_router:`
in `training/configs/sprout_tier.yaml` (`export_dir`, `opset`, `seq_lengths`, `precisions`,
`serve_threads`, `bulk_threads`, `bulk_batch_size`, `embeddings_dir`, `fidelity_samples`,
`latency_samples`, `latency_budget_p95_ms`).

Run `sprout-onnx-v1-20261130T014644Z`, eval n = 5,526, M1 CPU, one thread, 200 requests:

| Encoder | AUC small / medium | Embed p50 / p95 (ms) |
|---|---|---|
| torch fp32, 512 tokens (D-016) | 0.791 / 0.797 | 14.4 / 63.2 |
| **torch fp32, 128 tokens** | 0.791 / 0.802 (ONNX-fp32 run; identical outputs) | **14.6 / 22.8** |
| ONNX fp32, 128 tokens | 0.791 / 0.802 | 42.9 / 83.1 |
| ONNX int8, 128 tokens | 0.790 / 0.800 | 16.3 / 31.7 |
| ONNX int8, 512 tokens | 0.788 / 0.799 | 16.3 / 111.4 |
| ONNX + CoreML EP, int8, 128 tokens | — | 32.8 / 53.5 |

- **Shorter inputs and int8 cost no accuracy.** Every configuration is within ±0.005 AUC.
  ONNX fp32 matches torch exactly (cosine 1.0); int8 drifts slightly (mean cosine 0.978).
- **On Apple Silicon, torch beats ONNX Runtime.** torch's CPU path uses Apple Accelerate,
  which ONNX Runtime's CPU kernels do not. This is a property of the M1, not of the model.
  Measure again on the deployment CPU before choosing a backend.
- **p95 is set by long prompts.** Capping the routing input at 128 tokens is the main lever.
- The router heads add about 2.5 ms (hand features + 2 LightGBM + calibration). TF-IDF was
  in this path when it was measured; it was removed by D-018 (about 1.2 ms less).

### How high can router AUC go? (`training/experiments/ceiling.py`, `training/experiments/knn_router.py`)

**Ceiling** (run `sprout-ceiling-v1-20261203T210418Z`, filtered eval n = 5,526, bootstrap
95 % CI). Each head's label is predicted from the outcomes of the *other 13* SPROUT models
on the same prompt; the tier model itself is excluded.

| Eval AUC | small_suffices | medium_suffices |
|---|---|---|
| Other 13 models, logistic regression (fit on train) | 0.881 [0.872, 0.890] | 0.902 [0.893, 0.910] |
| Other 13 models, share that passed | 0.888 [0.879, 0.896] | 0.907 [0.899, 0.916] |
| Best single other model (chosen on selection) | 0.770 [0.757, 0.783] | 0.749 [0.734, 0.764] |
| **Router, D-020** | **0.797 [0.785, 0.808]** | **0.799 [0.787, 0.811]** |

What these mean: about 0.89 / 0.91 of the label is predictable from the prompt's real
difficulty for 13 models; the rest is single-attempt luck. A prompt-only router sees far
less than 13 models' outcomes, so 0.89 / 0.91 is a practical ceiling, not a target.

**kNN outcome features** (run `sprout-knn-v1-20261203T210713Z`). For each prompt, the
k ∈ {10, 50, 200} most similar train prompts (128-token embedding, cosine;
leave-one-out on train) give mean T1 / T2 / T3 pass and mean `difficulty_frac`, plus top-1
and mean similarity: 14 columns. Same D-020 seed ensemble. Chosen on selection.

| Variant | AUC small (eval) | AUC medium (eval) | Within-source AUC s / m | ECE small |
|---|---|---|---|---|
| base (D-020) | 0.797 | 0.799 | 0.727 / 0.715 | 0.046 |
| **+ kNN (selected)** | **0.802** | **0.805** | **0.739 / 0.732** | **0.032** |
| hand + kNN, no embedding | 0.799 | 0.809 | 0.732 / 0.746 | 0.038 |

Paired bootstrap, + kNN vs base on eval: small +0.006 [0.001, 0.011], medium +0.006
[−0.000, 0.013]. Within-source AUC rises more than overall AUC, so the gain is not just
"which dataset". kNN takes 38–45 % of split gain. Query cost: 1.2 ms p50 / 1.4 ms p95
(numpy, 25K × 384 index).

Two-step routing (knobs on selection, scored on eval): 98 % target met at $1.84 / 1k
(base: $2.07, missed at 97.4 %); 99 % met at $3.28 (base: $2.29, missed at 98.6 %).

**Reading:** kNN is a real but small gain. It does not move the router near 0.85; the
gap between 0.80 and the 0.89 ceiling is the information only a generation (or other
models' generations) contains. Post-generation confidence (stage 6) is where that lives.

### Post-generation answer check (`training/experiments/postgen.py`, stage 6)

The router's v6 kNN version (D-022) reaches 0.802 / 0.809 eval AUC. The ceiling study puts
the labels' predictable part near 0.89 / 0.91, and most of the gap is information that
exists only after a model has answered. This predicts the same labels from the prompt
**and the tier model's actual answer** (SPROUT's own generations; no logprobs):

- the router's inputs (prompt embedding, hand features, kNN);
- 15 answer features (`RESPONSE_FEATURES`: length, hedges, refusals, final-answer marker,
  self-correction, 4-gram repetition, clean ending, digits / LaTeX, options named, ...;
  lexicons under `postgen:`);
- bge-small over the answer's last 800 characters, and its cosine to the prompt.

Run `sprout-postgen-v1-20261203T212629Z` (selected on selection, scored once on eval,
paired bootstrap vs the router):

| Eval AUC | T1 answer → small_suffices | T2 answer → medium_suffices |
|---|---|---|
| Router (prompt only, v6) | 0.802 | 0.809 |
| Answer only | 0.839 (+0.037 [0.026, 0.047]) | 0.829 (+0.020 [0.009, 0.031]) |
| **Prompt + answer** | **0.852 (+0.050 [0.042, 0.058])** | **0.850 (+0.041 [0.034, 0.049])** |

ECE 0.023 / 0.064. The 0.85 target is reached by the *post-generation* check, not the router.

**Does it save money?** (simulated on SPROUT outcomes; knobs on selection, eval reported; every
attempt is paid)

| Policy | 95 % | 98 % | 99 % |
|---|---|---|---|
| Router two-step (v6) | $0.46 missed (94.6 %) | $2.15 met | $3.24 met |
| Cascade: always T1, then checks | $0.51 missed (94.8 %) | $2.24 met | $2.99 met |
| Hybrid: router decides whether to try T1, then checks | $0.42 missed (94.8 %) | $2.15 met | $2.88 missed (98.9 %) |

Plain cascade tries T1 on every request and throws away 92 % of those answers: more latency,
no saving. The hybrid tries T1 on 12 % and wastes 3.6 %, and matches or beats the router on cost,
but within the ~1-point selection noise seen since v5. As in D-019 / D-020, higher AUC has not
yet become a clearly cheaper target: at 98–99 % the bill is set by the T3 share.

**Caveats.** The answers are SPROUT's generations; ours (other provider, decoding, system
prompt) will differ, so this must be re-measured on live answers (`live_check`) before it is
trusted. Logprobs (docs/04 signal 2) are not included yet; SPROUT has none.

## 13. Label pilot: do SPROUT labels transfer to our models?

**Why.** Router AUC still rises about +0.01 per doubling of training prompts (learning
curve on v5 features, 2026-12-04: 0.761 at 2.5k → 0.797 at 25k on eval, small head). Public
routing datasets grade other models with other judges, so they can't be merged as labels.
More data means labelling prompts with our own T1/T2 and our judge. Before paying for
that, `training/experiments/label_pilot.py` labels prompts SPROUT has already labelled and compares the
two.

**What it does.** 2,000 prompts are drawn from calibration + selection, stratified by
source with a per-source floor. Eval is not touched. For each prompt, T1 and T2 answer on
OpenRouter with token logprobs (`provider.require_parameters` so routing only picks
providers that return them). The `live_check` judge then grades every answer. Reported per
tier and per source:

- agreement and kappa with SPROUT's labels
- router AUC on our labels vs on SPROUT's
- AUC of the answer's mean / min token logprob for our label

Answers and logprobs are saved in `results.jsonl` so they can retrain the D-023 check.

**Config (`label_pilot`):**

| Key | Meaning |
|---|---|
| `n_prompts`, `seed`, `splits`, `min_per_source` | which prompts are labelled |
| `tiers` | which tier models answer |
| `require_logprobs` | only route to providers that return logprobs |
| `concurrency` | parallel API calls |
| `max_usd` | refuse a run whose estimate exceeds this |
| `judge_price_*`, `judge_out_tokens_est`, `chars_per_token_est` | judge cost estimate |
| `cache_dir` | every response is cached, so reruns don't pay twice |

Transport settings (endpoint, key, timeout, retries, judge model) come from `live_check`.
