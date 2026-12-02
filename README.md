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

**Pre-code.** `docs/` is the design; nothing in `neuroroute/` exists yet.

Blocked on two questions in [docs/10-decisions.md](docs/10-decisions.md#open-questions):
which concrete models and providers (Q-001), and Jev API access (Q-002).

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
