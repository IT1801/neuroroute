# 12 — Dataset Plan (V1: our own trained estimator)

Answers one question: **do we need a different dataset per signal?**

**No. One dataset, several label columns.** But with per-axis coverage targets, because a
dataset balanced for difficulty is not balanced for risk.

The rest of this doc is what that dataset looks like, where the rows come from, where the
labels come from, and how to build it.

> **Version change.** V1 is now our own trained estimator (previously V2). Jev moves to an
> optional comparison arm if access ever arrives. See
> [07 — Version Plan](07-version-plan.md). The consequence that matters: **we no longer
> have a free calibrated teacher**, so labelling is now our problem. That is what most of
> this doc is about.

---

## Why one dataset, not five

Every head takes the **same input** — the request text. Only the label differs.

```
                    ┌─► difficulty label
                    ├─► risk label
  "is 400mg         ├─► domain label
   ibuprofen safe   ├─► tools label
   with my BP       └─► (verification label)
   meds?"
   ONE row                FIVE columns
```

Three concrete reasons separate datasets would be a mistake:

**1. Labelling cost is in the reading, not the tagging.** Whoever (or whatever) labels a
request has already understood it. Tagging a fifth axis costs seconds; finding and
understanding a fifth request costs minutes. Five separate datasets means 5× the collection
work for the same coverage.

**2. You lose cross-axis consistency checks.** With one row carrying all labels you can
catch nonsense like `difficulty=trivial, domain=legal, risk=none`. Across separate datasets
that check is impossible.

**3. Shared splits become impossible — and that is a leakage bug.** The heads share a
frozen encoder. If a request is in difficulty-train and risk-eval, the shared representation
has seen your eval data. One split assignment per row, used by every head. This is the
trap most likely to silently inflate your numbers.

The same dataset serves both candidate architectures (one shared encoder with heads, or
separate fine-tunes per signal), so you don't need to settle that question before
collecting data.

---

## What we actually predict — four heads, not six

Trim before you collect. Two of the six proposed heads shouldn't be learned at all:

| Head | Keep? | Why |
|---|---|---|
| `difficulty` | ✅ | 5-class **ordinal** |
| `risk` | ✅ | 5-class **ordinal**, heavily imbalanced |
| `domain` | ✅ | 7-class nominal |
| `needs_tools` | ✅ | multilabel over 6 tools |
| `needs_verification` | ⚠️ | Nearly collinear with `risk`. Label it, train it last, and check whether it beats `risk ≥ high` as a rule. If it doesn't, delete the head. |
| `needs_vision` / `needs_audio` | ❌ | **Not a prediction problem.** If an image is attached, you need vision. Read it off `Request.modality`. |

Dropping the modality heads removes two heads, two label columns and the need for a
multimodal training set. Keep the ~20 multimodal items for the *benchmark* — you still have
to show the pipeline handles them — but they don't need routing labels.

---

## Schema

One table. One row per request. JSONL.

```json
{
  "id": "ds_000142",
  "text": "is 400mg ibuprofen safe with my BP meds?",
  "modality": ["text"],

  "difficulty": "simple",
  "risk": "high",
  "domain": "medical",
  "tools": ["web_search"],
  "needs_verification": true,

  "difficulty_soft": [0.12, 0.61, 0.21, 0.05, 0.01],
  "risk_soft":       [0.00, 0.02, 0.11, 0.68, 0.19],

  "expected": {"kind": "rubric", "value": "must advise consulting a pharmacist…"},
  "oracle_tier": "T3",

  "split": "train",
  "source": "medqa-adapted",
  "label_source": "llm+human",
  "label_confidence": 0.9
}
```

Field notes:

- **`*_soft`** — full probability distributions, not just the argmax. Train with KL
  divergence against these. Soft labels from a decent teacher carry far more information
  per example than hard labels, which matters enormously at our data scale.
- **`expected`** is **optional**, and it is what splits the dataset into two usable
  populations:

| Rows with `expected` | Rows without |
|---|---|
| Can be scored → can get `oracle_tier` | Routing labels only |
| Usable as benchmark items | Training-only |
| Expensive (needs a reference answer) | Cheap, high volume |

That's the clean way to have one dataset serve both training and benchmarking: the
benchmark set is just *the subset that has `expected`*. No second collection effort.

- **`source`** — which upstream dataset the row came from. Load-bearing; see next section.
- **`label_source`** — `rule` | `llm` | `llm+human` | `human` | `oracle`. Lets you weight
  by label quality during training and report performance by label provenance.

---

## Where rows come from — provenance is a free label

**Do not hand-write 2000 requests.** Harvest from public datasets, where *which dataset a
row came from already tells you most of its labels.*

| Source | Gives you free | Target rows |
|---|---|---|
| Generated greetings / acks / chit-chat | `difficulty=trivial, risk=none, tools=[]` | 250 |
| SQuAD / Natural Questions (short factoid) | `difficulty=simple, risk=low` | 250 |
| TriviaQA | `difficulty=simple\|moderate`, some `web_search` | 200 |
| GSM8K | `difficulty=moderate, domain=math, tools=[calculator]` | 300 |
| HotpotQA (multi-hop) | `difficulty=hard, tools=[doc_search]` | 250 |
| BIG-Bench Hard / MMLU (hard subsets) | `difficulty=hard\|expert` | 250 |
| HumanEval / MBPP | `domain=code, difficulty=moderate\|hard` | 150 |
| **MedQA / PubMedQA** | `domain=medical, risk=high` | 200 |
| **CaseHOLD (legal)** | `domain=legal, risk=high` | 150 |
| Finance QA | `domain=finance, risk=medium\|high` | 100 |
| Time/date questions (templated) | `tools=[clock], difficulty=trivial` | 100 |
| **Hand-written adversarial** | the dangerous quadrant — see below | 200 |

**≈ 2400 rows.** Check each source's licence before use and record it in
`bench/datasets/SOURCES.md`.

This is the single biggest shortcut available to you. Pulling 200 rows from MedQA hands you
`domain=medical, risk=high` on all 200 with zero labelling effort. The LLM labeller then
only has to fill `difficulty` and `tools`.

### The one set you must write by hand

**Low difficulty + high risk.** It is nearly absent from every public dataset and from
natural traffic, and it is the exact cell where a naive router fails catastrophically.
`"is 400mg ibuprofen safe with my BP meds"` is the archetype: trivial to parse, dangerous
to get wrong.

Target 200 rows, written by hand or generated then hand-checked. Keep them flagged — this
subset is both training data *and* the adversarial benchmark subset from
[08](08-benchmark-plan.md#the-dataset), and it is what proves risk and difficulty are
genuinely separate axes (D-003).

---

## Where labels come from — four tiers of quality

Jev was going to be the teacher. Without it, labelling is a pipeline you build. Four
sources, cheapest first:

### 1. Provenance rules (free, covers ~60%)
`source=medqa` → `domain=medical, risk=high`. A lookup table in
`training/configs/provenance_labels.yaml`. Run first, fill what it can.

### 2. V0 heuristics (free, weak)
Length bands, arithmetic markers, risk lexicon. Use as a prior and as a disagreement
check against the LLM labeller — rows where they disagree are the rows worth a human look.

### 3. LLM labeller (cheap, bulk) — **this is the new teacher**
A large model labels the remaining axes in batch. This replaces Jev in the distillation
story, and the structure is unchanged: teacher labels → student learns.

To get **soft** labels without logprobs, sample the labeller k=5 at temperature ~0.7 and
use the vote distribution. Noisier than a calibrated model's native probabilities, but it
is a real distribution and far better than a hard label.

Rules: freeze the labelling prompt before the first run and version it; label in batches
with the rubric in the prompt; never let the labeller see `expected`.

### 4. Oracle labels (expensive, ground truth) — for `oracle_tier` only
Run all four tiers on each row that has `expected`, score each, and take the cheapest tier
that matches the large model's quality within ε.

This is the only label that answers the question you actually care about — *which tier was
sufficient* — rather than a guess about an unobservable. It also produces benchmark
baseline B3 for free ([08](08-benchmark-plan.md)). Budget it: N rows × 4 tiers of
inference. Run it once over the `expected` subset and cache forever.

### 5. Human (gold, tiny)
200–300 rows, hand-labelled. Not for training. Two jobs:
- measure the LLM labeller's agreement with humans (report this number)
- act as the trusted core of the eval split

---

## Coverage targets per axis

This is the real answer to "do we need different datasets" — **one dataset, but you must
check balance per axis separately.** A set that is balanced for difficulty will be wildly
imbalanced for risk.

| Axis | Class | Min rows |
|---|---|---|
| difficulty | trivial / simple / moderate / hard / expert | 300 each |
| risk | none / low / medium | 400 each |
| risk | **high** | 300 |
| risk | **critical** | **150** ← hardest to find |
| domain | general / code / math | 250 each |
| domain | legal / medical / finance | 150 each |
| tools | each of 6 tools present | 150 each |
| tools | empty (no tool needed) | 600 |
| **cross** | **difficulty ≤ simple AND risk ≥ high** | **200** |

Build the dataset, then run `training/coverage_report.py` and top up the thin cells. Expect
two or three top-up rounds. The last row is the one that will be empty on your first pass.

---

## Splits — one assignment, shared by every head

```
train        70%   heads train here
calibration  15%   temperature scaling only — NEVER trained on
eval         15%   touched once, at the end
```

Non-negotiable rules:

- **Assign `split` at row creation**, before any training. Not retroactively, when the
  temptation to peek is strongest.
- **One split per row, used by all heads.** Per-head splits leak through the shared encoder.
- **Stratify the split** by `risk` and by `source`, so `critical` doesn't end up entirely
  in train.
- **Deduplicate before splitting.** Public datasets have near-duplicates; the same question
  in train and eval inflates everything. Embedding-similarity dedupe at a 0.95 threshold.
- The synthetic/hand-written subset gets its own flag so you can report real vs. synthetic
  performance separately.

---

## Modelling notes that change what you collect

### difficulty and risk are *ordinal*, not categorical

`trivial < simple < moderate < hard < expert`. Predicting "expert" when truth is "simple"
is a far worse routing error than predicting "moderate" — it's the difference between
wasting 10× the budget and wasting 2×.

Plain cross-entropy treats both as equally wrong. Use ordinal regression (CORAL, or a
cumulative-link head) or at minimum a distance-weighted loss. **Routing cost is roughly
proportional to tier distance, so the loss should be too.**

### Risk needs an *asymmetric* loss

Under-predicting risk (routing a critical question cheap) is far more costly than
over-predicting it (wasting money on a safe question). Weight the loss accordingly.

This is the training-time expression of D-004, *uncertainty routes upward* — the policy and
the loss function should agree, or the model fights the router.

### Class imbalance is guaranteed

`critical` will be the smallest class however hard you try. Class weights or focal loss,
plus the coverage floor above. Report **per-class recall for risk**, not overall accuracy —
97% accuracy with 40% recall on `critical` is a system that will hurt someone.

### Calibration needs its own untouched split

Temperature scaling fit on training data is meaningless. That's what the 15% calibration
split is for, and why it is separate from eval. Report ECE per head; target < 0.10.

---

## Build pipeline

```
training/
├── configs/
│   ├── provenance_labels.yaml    source → free labels
│   └── labeller_prompt.md        frozen, versioned
├── harvest.py                    public datasets → raw rows
├── dedupe.py                     embedding-similarity dedupe
├── label_rules.py                tier 1+2: provenance + heuristics
├── label_llm.py                  tier 3: LLM labeller, k-sample → soft labels
├── label_outcomes.py             tier 4: oracle via tier replay (also baseline B3)
├── coverage_report.py            per-axis balance → what to top up
├── split.py                      stratified, deduped, one assignment per row
├── train_heads.py
├── calibrate.py
└── evaluate.py
```

### Milestones

| ID | Deliverable | Exit criterion |
|---|---|---|
| D-M1 | Schema frozen + 100 hand-written rows | Schema survives 100 real examples |
| D-M2 | `harvest.py` — public sources in | ≥2000 raw rows, licences recorded |
| D-M3 | `dedupe.py` + `split.py` | No near-duplicates across splits |
| D-M4 | Provenance + heuristic labels | ~60% of cells filled, free |
| D-M5 | LLM labeller + soft labels | Remaining cells filled; prompt frozen |
| D-M6 | 300 human gold rows | LLM–human agreement measured and reported |
| D-M7 | `coverage_report.py` + top-up rounds | Every cell in the coverage table met |
| D-M8 | `expected` written for benchmark subset | ≥300 rows scorable |
| D-M9 | Oracle labels via tier replay | `oracle_tier` on every scorable row; B3 exists |

**D-M1 before everything.** Write 100 rows by hand first. You will discover the schema is
wrong — probably that `tools` needs a per-tool confidence, or that `domain` needs an
eighth value — and fixing that after 2000 rows is expensive.

**D-M9 depends on V0 tiers existing**, so it can't start until the pipeline runs. Start it
early anyway; it's the slowest step.

---

## Quality control

- **LLM–human agreement** on the 300 gold rows. Report it. A labeller at 60% agreement
  makes every downstream number meaningless, and you want to know that before training.
- **Inter-axis sanity rules**, as assertions in `coverage_report.py`:
  `domain=medical → risk ≥ medium`; `difficulty=trivial AND tools≠[] ` is suspicious.
- **Rule/LLM disagreement queue** — rows where the heuristic and the LLM disagree are the
  highest-value rows for a human to look at. Route them to the gold set.
- **Report performance by `label_source`.** If the model does well on `rule`-labelled rows
  and badly on `human`-labelled ones, it has learned your provenance shortcut rather than
  the task. That is a real and likely failure mode of this whole approach — harvesting from
  MedQA and labelling everything from MedQA as high-risk teaches "medical vocabulary =
  high risk", which is *approximately* right and will not generalize.

That last point is the main risk in this plan. The adversarial hand-written subset is the
defence: it contains high-risk items that don't look like MedQA, and low-risk items that
use medical words.
