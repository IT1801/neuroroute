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
  It predicts whether T1's and T2's answers will be good enough. p95 latency is 30 ms on CPU.
- **Live DAG UI** (`ui/`, `make ui`): an animated view of the request pipeline and training
  runs ([docs/14](docs/14-dag-ui.md)).
- **In progress:** the runtime pipeline (`src/neuroroute/`), covering the routes above
  end to end, with tools, vision, video and audio. Also the benchmark against live models.

## Results so far

> **Offline replay, not live measurements.** These are measured on the 5,526-prompt eval
> split by replaying the answers stored in SPROUT for each tier model and their judge scores.
> Escalation is not included yet. Live results replace this section once the pipeline runs
> against real models.

Mean quality is SPROUT's judge score, 0–1. Cost is per 1,000 requests, from token counts ×
list prices.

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
