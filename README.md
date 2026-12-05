# NeuroRoute

**An inference system that plans its own compute path for every input.**

Challenge **SNH-AI-02** · SpectoV National Hackathon, AI track

---

## The problem

`Input → Model → Output` is the wrong shape. A greeting and a multi-step medical question
go through the same large model and cost the same. A fixed pipeline either overspends on
easy queries or underserves hard ones.

## The approach

Treat every request as a planning problem:

```
Input → Signals → Complexity Estimator → Planner → Executor → Confidence → Escalate/Stop
```

Estimate how hard and how risky the input is. Build a small graph of models and tools sized
to that estimate. Run it. Check the system's own confidence. Then stop, or escalate.

## How a query is routed

```mermaid
flowchart TD
    Q([Query]) --> ING{"Ingest:<br/>what is attached?"}

    ING -->|text| SIG
    ING -->|"image, mostly text<br/>(receipt, document)"| OCR["OCR"]
    ING -->|"image<br/>(photo, chart)"| VIS
    ING -->|video| KF["Sample keyframes<br/>+ speech-to-text"]
    ING -->|audio| ASR["Speech-to-text"]
    OCR --> SIG
    ASR --> SIG
    KF --> VIS

    SIG{"Signals:<br/>cache hit or greeting?"}
    SIG -->|yes| T0["T0 Reflex<br/>cache / template<br/>≤ 40 ms"]
    SIG -->|no| EST["Estimator ~30 ms<br/>risk · P(T1 answer good) · P(T2 answer good)<br/>· which tools are needed"]

    EST --> PLAN{"Planner<br/>checked in this order"}
    PLAN -->|"1 · high risk"| T3
    PLAN -->|"2 · needs a tool"| T2T
    PLAN -->|"3 · P(T1 good) high"| T1
    PLAN -->|"4 · P(T2 good) high"| T2
    PLAN -->|"5 · otherwise or unsure<br/>(unsure routes up)"| T3

    VIS{"Vision tier<br/>(risk + question type)"}
    VIS -->|default| V2["T2 vision<br/>GPT-4o-mini"]
    VIS -->|"high risk, charts,<br/>counting, spatial"| V3["T3 vision<br/>GPT-4o"]

    T1["T1 Direct<br/>Llama 3.1 8B<br/>≤ 120 ms"] --> CHK
    T2["T2 Medium<br/>GPT-4o-mini<br/>≤ 600 ms"] --> CHK
    T2T["T2 + tools<br/>calculator · clock<br/>doc_search · web_search"] --> CHK
    T3["T3 Deliberate<br/>GPT-4o<br/>≤ 2.5 s"] --> CHK
    V2 --> CHK
    V3 --> CHK

    CHK{"Confidence check<br/>cross-family verifier:<br/>PASS / FAIL + reason"}
    CHK -->|PASS| RESP([Response])
    T0 --> RESP
    CHK -->|"FAIL, below T3"| ESC["Escalate one tier up<br/>T1 → T2 → T3"]
    ESC --> CHK2["re-run at the next tier"] --> CHK
    CHK -->|"FAIL at T3"| ABS(["Abstain: best earlier answer,<br/>flagged low confidence"])
```

Each answer is checked by a model from a **different family** from the one that wrote it,
because a model tends to approve its own family's mistakes:

| Answer written by | Checked by |
|---|---|
| T1 · Llama 3.1 8B | GPT-4o-mini |
| T2 · GPT-4o-mini, T3 · GPT-4o | Llama 3.3 70B |
| Image / video answers (GPT) | Llama 4 Maverick (sees the image) |

### Every route a query can take

| # | Route (`tier_path`) | When | Example |
|---|---|---|---|
| R0 | `T0` | cache hit, greeting | "hi", a repeated question |
| R1 | `T1` | easy, low risk, confident | "capital of France?" |
| R2 | `T1 → T2` | T1's answer failed the check | an under-estimated maths question |
| R3 | `T1 → T2 → T3` | still failing at T2 | a tricky reasoning question |
| R4 | `T2` | moderate difficulty | "explain TCP vs UDP" |
| R5 | `T2 + tools` | needs a calculator, the clock, our docs or the web | "what's 18% GST on ₹4,380?" |
| R6 | `T2 → T3` | T2 or tool answer failed the check | — |
| R7 | `T3` | hard, or high risk (risk is checked first) | "is ibuprofen safe with my BP meds?" |
| R8 | `… → abstain` | T3's answer also failed the check | an unanswerable or ambiguous question |
| V1 | `OCR → text route` | image that is mostly text | receipt: "what's the total?" |
| V2 | `T2 vision → T3 vision` | general image question | "what's in this photo?" |
| V3 | `T3 vision` | risky or complex image | X-ray, dense chart |
| V4 | `keyframes + speech-to-text → vision` | video | "what happens after the goal?" |
| A1 | `speech-to-text → text route` | audio | a spoken question |

Four rules hold on every route:

- **Risk is checked before difficulty.** A trivial-looking high-risk question goes to T3.
- **Uncertainty routes up, never down.**
- **Escalation moves up one tier at a time.**
- **Abstaining never returns a worse answer** than an earlier attempt.

## The tiers

| Tier | Path | Latency budget |
|---|---|---|
| **T0** Reflex | cache / template | ≤ 40 ms |
| **T1** Direct | small model | ≤ 120 ms |
| **T2** Tool-Augmented | medium model + tool calls | ≤ 600 ms |
| **T3** Deliberate | large model + tools + independent verifier | ≤ 2500 ms |

## What we have to prove

> Quality ≥ an always-use-the-big-model pipeline, at lower average cost and p95 latency.

Measured, not asserted — against four baselines including a cost-matched random router,
which is the one that tests whether the estimator actually adds value.

## Three design choices worth knowing up front

**Risk and difficulty are separate axes, and risk is checked first.**
`"is 400mg ibuprofen safe with my BP meds"` is trivial to parse and dangerous to get wrong.
It goes to T3. A single "complexity" score routes it cheaply — that's the bug this design
exists to avoid.

**Retrieval is a tool, not a subsystem.**
The brief says "RAG + medium model" for the middle tier; we do "tool calls + medium model,"
with `doc_search` as one tool alongside `calculator`, `clock` and `web_search`. Real failure
modes include arithmetic and current time, which retrieval doesn't address. Latency is
recovered by having the planner prefetch predicted tools in parallel, ahead of the model
turn.

**The confidence check matters more than estimator accuracy.**
The estimator will be wrong. The bet is that optimistic routing is safe because escalation
catches mistakes — so the engineering investment goes into confidence fusion.

## Estimator versions

Only the estimator changes across versions; the rest of the pipeline is built once and
reused behind Protocol seams.

| | Estimator | Latency | Status |
|---|---|---|---|
| **V0** | Heuristics over cheap signals | < 1 ms | Required — proves the pipeline |
| **V1** | [Jev](https://typesafe.ai/blog) — hosted typed judgments with calibrated probabilities | 70–500 ms | Required — and it generates V2's training data |
| **V2** | Frozen encoder + one trained head per signal | ~10 ms | Target — the differentiator |
| V3 | Learned routing policy (contextual bandit) | ~10 ms | Stretch |

V1 → V2 is teacher → student: Jev's calibrated outputs become soft labels for our own
heads, alongside outcome labels derived by replaying every tier offline.

## Status

- **Models chosen** ([D-013](docs/10-decisions.md)): Llama 3.1 8B (T1), GPT-4o-mini (T2) and
  GPT-4o (T3), all via OpenRouter. They match the
  [SPROUT](https://huggingface.co/datasets/CARROT-LLM-Routing/SPROUT-o3mini) routing dataset,
  so its per-model judge scores are outcome labels for our own tiers.
- **Estimator trained** (`training/`): a LightGBM router over sentence embeddings, hand
  features and nearest-neighbour outcomes, with 5 seeds per head and isotonic calibration.
  It predicts whether T1's and T2's answers will be good enough.
  - At runtime it is served from a neutral artifact with an ONNX encoder, so there is no
    PyTorch. Its eval AUC is identical to the trained model.
  - The encoder's p95 is 26 ms on 4 CPU threads.
- **Runtime pipeline** (`src/neuroroute/`): every route in the diagram above.
  - **Risk and tools:** risk and tool detection, prefetched tools (calculator, clock,
    doc_search over `docs/`, web_search), and native tool calling at T2/T3.
  - **Confidence:** a cross-family verifier at every tier, escalation, abstain, and T0 cache
    and templates.
  - **Media:** ingest for images (OCR or vision), video (keyframes + speech-to-text) and
    audio.
  - **Telemetry:** one span per stage.
  - **Running it:** `python -m neuroroute ask "…" [--image/--video/--audio PATH]
    [--mode live|replay]`.
- **Benchmark harness** (`bench/`): replay and live modes, 4 baselines, bootstrap CIs, charts
  and a judge spot-check sheet ([docs/08](docs/08-benchmark-plan.md)).
- **Live DAG UI** (`ui/`, `make ui`): an animated view of the request pipeline and training
  runs ([docs/14](docs/14-dag-ui.md)).
- **Pending:** live runs against the real models. These give measured latency, a real
  verifier instead of the replay stand-in, and the vision path.

## Results so far

> **Offline replay, not live measurements.** These come from replaying the answers SPROUT
> stored for each tier model, scored with SPROUT's judge. **Latency is estimated** from token
> counts and assumed model speeds. Live results replace this section once the pipeline runs
> against real models.

### Full pipeline vs baselines (300 eval prompts, stratified by source)

| System | Quality [95 % CI] | Pass rate | Cost / 1k | Cost vs GPT-4o | p95 latency (est.) | Escalated | Abstained |
|---|---|---|---|---|---|---|---|
| Always GPT-4o (T3), the fixed pipeline | 0.780 [0.736, 0.824] | 79.0 % | $4.35 | 1.00× | 10.8 s | — | — |
| Always Llama 3.1 8B (T1) | 0.615 [0.562, 0.668] | 63.3 % | $0.05 | 0.01× | 8.0 s | — | — |
| Random router, same final-tier mix as NeuroRoute | 0.770 [0.724, 0.817] | 78.0 % | $1.76 | 0.41× | 8.8 s | — | — |
| **NeuroRoute, routing only (no escalation)** | **0.752 [0.707, 0.799]** | **77.0 %** | **$0.69** | **0.16×** | 8.3 s | 0 % | 4.3 % |
| NeuroRoute, full: **upper bound, see note** | 0.835 [0.795, 0.875] | 85.3 % | $1.73 | 0.40× | 15.0 s | 18.7 % | 14.7 % |

- **Headline (replay):** routing alone reaches 0.752 against GPT-4o's 0.780 at 16 % of the
  cost. The confidence intervals overlap, so the quality difference is not significant at this
  sample size.
- **Why the full row is only an upper bound:** in replay the verifier is a stand-in. It passes
  an answer when SPROUT's stored score is ≥ 0.8, which is the same score the quality column
  grades. Escalation can therefore "see" the grade. Only a live run with the real
  cross-family verifier measures what escalation actually achieves.
- **Weak spot:** without escalation the router under-serves the hardest questions. GPQA
  (n = 13) scores 0.00 vs 0.23 for GPT-4o.
- **Latency:** escalation makes full NeuroRoute's estimated p95 *worse* than GPT-4o's. These
  latencies are estimates, not measurements.

Run: `runs/bench-sprout300-20261205T111949Z`. Quality is SPROUT's judge score, 0–1, and an
abstention is scored 0. Cost uses list prices, with stored answers capped at 2,048 output
tokens.

### Router alone (5,526 eval prompts)

Quality is SPROUT's judge score, 0–1. Cost is per 1,000 requests, from token counts × list
prices.

| Policy | Quality | % of always-GPT-4o | Cost / 1k | Saving |
|---|---|---|---|---|
| Always GPT-4o (T3), the fixed pipeline | 0.837 | 100 % | $4.99 | — |
| **NeuroRoute router**, 98 % target | 0.821 | 98.1 % | $2.15 | −57 % |
| **NeuroRoute router**, 99 % target | 0.829 | 99.1 % | $3.24 | −35 % |
| Random router, same tier mix as the 98 % row | 0.797 | 95.3 % | $1.99 | — |
| Random router, same tier mix as the 99 % row | 0.809 | 96.7 % | $3.25 | — |
| Always GPT-4o-mini (T2) | 0.797 | 95.2 % | $0.35 | −93 % |
| Oracle: cheapest tier that passes (upper bound) | 0.888 | 106 % | $0.97 | −81 % |

- The router beats a random router with the same tier mix by about 2 points of quality at
  equal cost. That gap is the value the estimator adds.
- Without escalation, routing alone stays just under always-GPT-4o's quality. The oracle row
  shows the headroom: a cheaper tier often passes where GPT-4o fails. The confidence check and
  escalation are designed to close that gap.
- Router quality: eval AUC 0.802 (will T1's answer pass?) and 0.809 (will T2's answer pass?).

## Docs

Start with **[context.md](context.md)** — one page, orients you completely.

| | |
|---|---|
| [docs/](docs/README.md) | Full design: architecture, estimator, tiers, confidence, telemetry, coding patterns, version plan, benchmark, contracts, decisions |
| [CLAUDE.md](CLAUDE.md) | Entry point for Claude Code sessions |
| [.agents/](.agents/README.md) | Per-area working instructions for AI agents |

**Before writing any code:** [docs/06-coding-patterns.md](docs/06-coding-patterns.md)

## Stack

Python 3.11+ · pydantic v2 · FastAPI · httpx · pytest · ruff · mypy
