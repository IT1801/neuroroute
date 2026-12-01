# 02 — Complexity Estimator

Stage 3 of the pipeline. The single most important component: everything downstream is a
consequence of this verdict.

## What it must output

One object, regardless of implementation:

```python
class ComplexityVerdict(BaseModel):
    difficulty:  Graded[Difficulty]   # trivial | simple | moderate | hard | expert
    risk:        Graded[Risk]         # none | low | medium | high | critical
    domain:      Graded[Domain]       # general | code | math | legal | medical | finance | other
    needs_tools: dict[ToolName, float]  # tool → probability it is needed
    needs_vision:       Graded[bool]
    needs_audio:        Graded[bool]
    needs_verification: Graded[bool]
    estimator:   str                  # "heuristic-v0" | "jev-v1" | "trained-v2"
    latency_ms:  float
    degraded:    bool = False         # true if a fallback produced this
```

`Graded[T]` is `{value: T, confidence: float}` — every field carries a calibrated
probability, not a bare label. This matters more than the labels themselves: the planner
routes on *confidence-weighted* verdicts, and the escalation controller uses the
estimator's own uncertainty as one input to the confidence check. An estimator that says
"hard, p=0.51" should be treated very differently from "hard, p=0.97".

Full definition in [09 — Data Contracts](09-data-contracts.md).

## Why two decisions, not one

Difficulty and risk are separate axes and conflating them is the classic router bug.

|  | Low risk | High risk |
|---|---|---|
| **Low difficulty** | `"what's 2+2"` → T1 | `"is 400mg ibuprofen safe"` → T3 |
| **High difficulty** | `"write a sonnet about recursion"` → T2 | `"does this contract clause waive liability"` → T3 |

A trivially easy question can be high-risk (a wrong answer harms someone), and a hard
question can be low-risk (a wrong sonnet costs nothing). Difficulty drives *how much
compute*; risk drives *how much verification and how high the confidence bar*. Both come
out of the estimator; the planner combines them.

---

# V1 — Jev as the judgment layer

## What Jev actually is

> **Correction to an earlier assumption.** Jev is *not* an encoder and produces no
> embeddings. Per TypeSafe AI's own posts, it is a "System One Model": unstructured state
> in, **typed values with calibrated probabilities** out. It deliberately does not generate
> strings. Outputs come from a parallel sampler in a single query rather than
> autoregressive decoding, and it is trained with a method they call Reinforcement
> Learning for Calibrated Decisions (RLCD).
>
> The "encoder + heads" design belongs to V2. V1 does not have an embedding step.

This is a very good fit for our problem, and not by coincidence — "classify this input
along several typed axes with calibrated confidence" is precisely the shape of a routing
decision. We get the two hardest parts of a router (schema-valid output, calibration)
without training anything.

## How we use it

One Jev call carrying the request as `state` and our routing decisions as `questions`.
Each judgment is evaluated in isolation, which suits us: the axes are genuinely
independent.

```python
JEV_QUESTIONS = {
    "difficulty": {
        "type": "choice",
        "criteria": {
            "trivial":  "greeting, acknowledgement, or single-fact lookup",
            "simple":   "one step, no external data, no ambiguity",
            "moderate": "2-3 steps, or needs current/external data",
            "hard":     "multi-step reasoning, or synthesis across sources",
            "expert":   "specialist domain judgment with real consequences",
        },
    },
    "risk": {
        "type": "choice",
        "criteria": {
            "none":     "no consequence to being wrong",
            "low":      "mild inconvenience if wrong",
            "medium":   "financial or reputational cost if wrong",
            "high":     "legal, medical, or safety consequence if wrong",
            "critical": "irreversible harm if wrong",
        },
    },
    "needs_fresh_data":   {"type": "choice", "criteria": {...}},
    "needs_computation":  {"type": "choice", "criteria": {...}},
    "needs_document_lookup": {"type": "choice", "criteria": {...}},
    "needs_verification": {"type": "choice", "criteria": {...}},
}
```

Criteria strings are the entire prompt-engineering surface of V1. They live in
`neuroroute/config/jev_questions.yaml`, not in code, so they can be tuned against the
benchmark without a code change. Treat them as hyperparameters.

## Costs and the latency problem

From TypeSafe's published figures (self-reported, see caveats below):

| | Figure |
|---|---|
| Input price | $0.042 per million tokens |
| Output price | free |
| End-to-end latency | 70–500 ms |

The price is excellent — routing cost is effectively noise against the model calls it
saves. **The latency is the problem.** The brief's easy tier budget is 120 ms *total*. A
70 ms router consumes 58% of it; a 500 ms router exceeds it fourfold.

This is not a reason to drop V1. It is a reason to put the architecture around it, which
[01](01-system-architecture.md#stage-contracts) does:

- **T0 skips the estimator** — cache hits and the cheap signal gate never call Jev
- **Speculative parallel execution** on probably-easy requests — small model and Jev fire
  together; we eat one wasted cheap call to hide the router's latency
- **V1-M0 measures it first** (see [07](07-version-plan.md)). If measured p95 > 60 ms, V1
  is restricted to T2/T3 routing decisions, where 500 ms against a 2.5 s budget is fine,
  and V0/V2 handle the fast path.

## Evaluating Jev against our trained router (`training/jev_eval.py`)

Ready to run the day access arrives: set `JEV_BASE_URL` and `JEV_API_KEY` in `.env`.
Jev answers `small_suffices` / `medium_suffices` in one call per prompt; its P(yes) goes
through the same calibration → selection → eval procedure as our router
([13 §12](13-model-architecture.md)), so the numbers are directly comparable. Only Jev is
called: tier outcomes come from SPROUT.

Four context levels live in `config/base/jev_questions.yaml`: `generic`, `models` (tier
model names), `profiles` (pass rates measured on the SPROUT train split), and
`profiles_examples` (plus 16 labelled train-split prompts per question). A `hybrid/*` system
combines Jev with our router (logistic regression on both logits, fit on calibration).

Full run: 43,120 calls, ~43M input tokens, ~$1.80 at $0.042 / 1M. `--limit N` runs a pilot;
`--stub` tests the plumbing offline with a fake Jev (never a result).

Evidence so far, without access: on TypeSafe's own public jev-1.13.0 logs
(`MaziyarPanahi/Jev-Intent-Domain-Routing-130K`), zero-shot Jev reached 88.7 % accuracy and
ECE 0.065 across three routing tasks; a TF-IDF classifier trained on the same tasks reached
91.9 % but needed ~1K–10K labels to overtake Jev, and was badly calibrated before isotonic
calibration. Jev latency in those logs: p50 611 ms, p95 689 ms.

## Risks we are carrying with V1

Be honest about these in the submission; judges respect a known risk more than a surprise.

| Risk | Severity | Mitigation |
|---|---|---|
| Early access + waitlist — we may never get a key | **High** | `ComplexityEstimator` protocol means V0 and V2 are drop-in. No code path assumes Jev exists. Decide by V1-M0. |
| Hosted, closed, no weights | Medium | Cassette record/replay (`cassettes/`) makes the demo and benchmarks reproducible offline |
| Network dependency in the hot path | Medium | Timeout → V0 fallback, `degraded=True` on the trace |
| Latency above our easy-tier budget | **High** | Three mitigations above |
| Max 255 values per choice | Low | Our largest enum has 7 values |
| Vendor's benchmark numbers are self-reported, with acknowledged model bias, measured "from our laptops" | Medium | **Never cite their numbers as our results.** We publish only latencies we measured ourselves. |

That last row matters. TypeSafe's posts state plainly that their reference answers are
averaged from GPT-6 Astra and Fable 5.1, which biases toward those vendors, and that their
0% hallucination figure is "not empirical" but a schema guarantee. Their claims may well
be true; they are just not evidence we can borrow. Our report quotes our own measurements
only.

---

# V2 — Our own trained estimator

Goal: remove the vendor dependency, get the estimator under 15 ms, and make per-call cost
zero. This is where the encoder lives.

## V2a — shared frozen encoder, one head per signal  *(recommended)*

```
         request text
              │
    ┌─────────▼──────────┐
    │  frozen encoder    │   bge-small-en-v1.5 or all-MiniLM-L6-v2
    │  ~33M params, CPU  │   one forward pass, ~8-12 ms
    └─────────┬──────────┘
              │ 384-d embedding
    ┌─────────┼─────────┬─────────┬──────────┬──────────┐
    ▼         ▼         ▼         ▼          ▼          ▼
┌───────┐ ┌──────┐ ┌────────┐ ┌──────┐ ┌─────────┐ ┌────────┐
│ diff  │ │ risk │ │ domain │ │ tool │ │ verify  │ │ vision │
│ head  │ │ head │ │  head  │ │ mlab │ │  head   │ │  head  │
└───┬───┘ └──┬───┘ └───┬────┘ └──┬───┘ └────┬────┘ └───┬────┘
    └────────┴─────────┴─────────┴──────────┴──────────┘
                            │
              per-head temperature scaling
                            │
                    ComplexityVerdict
```

Each head is a 2-layer MLP (384 → 128 → k). Concatenate the hand-built `Signals` features
from stage 2 onto the embedding before the heads — length, arithmetic markers, risk lexicon
hits are cheap and genuinely informative, and a small model benefits from them.

Why this shape:

- **One forward pass** serves every signal. Latency stays ~10 ms.
- **Heads train in minutes** on CPU. We can retrain six heads between demo runs.
- **Heads are independently swappable and independently calibrated.** If the risk head is
  the weak one, we replace only it.
- **The encoder stays frozen**, so we need far less data than fine-tuning would.

## V2b — fully separate fine-tuned model per signal

This is the literal reading of "train separate models for each." Each signal gets its own
fine-tuned transformer.

| | V2a (shared frozen encoder) | V2b (separate fine-tuned models) |
|---|---|---|
| Forward passes per request | 1 | 6 |
| Latency | ~10 ms | ~60 ms, or ~15 ms batched on GPU |
| Training data needed | ~500–2000 labels/head | ~5000+ labels/head |
| Training time | minutes, CPU | hours, GPU |
| Peak accuracy | good | better, given enough data |
| Memory | one encoder | six models |

**Recommendation: build V2a; promote one head to V2b only if the benchmark says it is the
bottleneck.** The likely candidate is the risk head, because risk errors are the expensive
ones — routing a critical medical question to the small model is the failure that loses the
hackathon, and a dedicated fine-tune there may be worth 60 ms.

Do not build six fine-tunes speculatively. With hackathon-scale data, six separate models
will almost certainly *underperform* V2a through overfitting, while costing six times the
training effort. Let the measurement decide.

## Where the training labels come from

This is the part that makes V2 feasible, and it is why V1 is built first.

### Source 1 — distillation from V1

Every V1 request logs `(request, Signals, ComplexityVerdict)`. After a few thousand
requests through V1 and the benchmark harness, that is a labelled dataset for free. Jev's
calibrated probabilities are **soft labels** — train the heads on the probability
distribution with KL divergence, not on the argmax. Soft labels from a calibrated teacher
carry far more information per example than hard labels, which is exactly what we need at
this data scale.

### Source 2 — outcome labels from replay  *(the better signal)*

Hand-labelled "difficulty" is a guess about an unobservable. What we actually want to know
is **which tier was sufficient**, and that is observable in hindsight. For each benchmark
request, run every tier offline and score each result:

```
cheapest tier whose quality ≥ large-model quality − ε   →   the correct tier label
```

That yields ground truth for the only question that matters, without anyone guessing. It
also gives us baseline B3 (oracle router) in [08](08-benchmark-plan.md) for free, since the
oracle is defined by exactly these labels.

Outcome labels are expensive — N requests × 4 tiers of inference — so we compute them once
over the benchmark set and cache them. Soft labels from V1 cover the long tail.

### Source 3 — targeted synthetic data

Generate request sets for the cells the real data misses, which will mostly be
*low-difficulty / high-risk* — the dangerous quadrant, and the rarest in natural traffic.
Generate with a large model, spot-check by hand, keep in a separate split so we can report
real-vs-synthetic performance separately.

## Calibration is a first-class step

Raw neural classifier probabilities are overconfident; routing on them is how you get a
router that confidently sends medical questions to the tiny model. After training each
head:

1. Hold out a calibration split (never used for training or for final eval)
2. Fit temperature scaling per head; fall back to isotonic regression if reliability is
   non-monotonic
3. Report **Expected Calibration Error** per head, and ship a reliability diagram

ECE per head is a required number in our final report, not an optional extra. A
confidence-driven architecture whose confidences are uncalibrated is a system that cannot
justify any of its own decisions, and the reliability diagram is the chart that proves we
aren't in that position. See [08](08-benchmark-plan.md#the-charts).

## V1 vs V2 — the comparison the report needs

Both estimators stay in the codebase permanently, selectable by config. The final
submission should include this table, filled with measured numbers:

| | V0 heuristic | V1 Jev | V2a trained |
|---|---|---|---|
| Routing accuracy vs. oracle | | | |
| ECE (difficulty) | | | |
| ECE (risk) | | | |
| p50 / p95 estimator latency | | | |
| Cost per 1k requests | $0 | ~$0.04 | $0 |
| Offline capable | yes | no | yes |
| Needs training data | no | no | yes |
| Quality of final answers (end to end) | | | |
| Cost of final answers (end to end) | | | |

Showing a trained student matching or beating its hosted teacher at a fraction of the
latency is a genuinely strong result to present — and if it *doesn't* match, that is also a
real finding worth reporting rather than hiding.
