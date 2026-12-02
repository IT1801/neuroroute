# NeuroRoute — Orientation

One page. Read this first, whether you're a new teammate or an AI agent.

## What this is

**Challenge SNH-AI-02, SpectoV National Hackathon (AI track).** An inference system that
plans its own compute path per request instead of sending everything through one fixed
model.

The problem: `Input → Model → Output` is the wrong shape. A greeting and a multi-step
medical question shouldn't cost the same. A fixed pipeline either overspends on easy
queries or underserves hard ones.

The approach: treat every request as a planning problem. Estimate how hard and how risky
the input is, build a small graph of models and tools sized to that, run it, check the
system's own confidence, then stop or escalate.

**What we must prove, numerically:**

> Quality ≥ an always-use-the-big-model pipeline, at lower average cost and p95 latency.

## The pipeline

```
Input → Signals → Complexity Estimator → Planner → Executor → Confidence → Escalate/Stop
```

Stage names in the code match the brief's stage names, so anyone reading the brief can grep
for each stage.

## The four tiers

| Tier | Path | Latency budget |
|---|---|---|
| T0 Reflex | cache / template | ≤ 40 ms |
| T1 Direct | small model | ≤ 120 ms |
| T2 Tool-Augmented | medium model + tool calls | ≤ 600 ms |
| T3 Deliberate | large model + tools + independent verifier | ≤ 2500 ms |

## Five things that are easy to get wrong

**1. Risk and difficulty are separate axes, and risk is checked first.**
`"is 400mg ibuprofen safe with my BP meds"` is trivially easy to parse and dangerous to get
wrong. It goes to T3. A single "complexity" score routes it cheaply — that's the bug this
design exists to avoid.

**2. There is no RAG subsystem. Retrieval is a tool.**
`doc_search` is one entry in a tool catalogue alongside `calculator`, `clock`,
`web_search`. The brief says "RAG + medium model"; we do "tool calls + medium model" and
explain why in [docs/10-decisions.md](docs/10-decisions.md) (D-001).

**3. Jev is not an encoder.**
It's a hosted model that takes unstructured state and returns *typed choices with
calibrated probabilities*. No embeddings. V1 uses it directly as the judgment layer; the
encoder-plus-trained-heads design is V2. (D-002)

**4. Uncertainty routes upward, never downward.**
When the estimator isn't confident, we spend more, not less. A confidently-wrong cheap
answer is worse than a mildly wasteful expensive one.

**5. The confidence check matters more than estimator accuracy.**
The estimator *will* be wrong at this data scale. The design bet is that optimistic routing
is safe because escalation catches mistakes. So over-invest in confidence fusion, not in
making the router perfect.

## Versions

| | Estimator | Status |
|---|---|---|
| **V0** | Heuristics over cheap signals | Required — proves the pipeline works end to end |
| **V1** | Jev (hosted, calibrated, zero training) | Required — and it generates V2's training data |
| **V2** | Our own frozen encoder + per-signal heads | Target — the differentiator |
| V3 | Learned routing policy (bandit) | Stretch |

Only the estimator changes across versions. Everything else is built once in V0 and reused,
which works because every seam is a Protocol.

## Current status

**Pre-code.** `docs/` is the design. The Wave 1 directory skeleton exists
([docs/11](docs/11-repo-structure.md#wave-1--now-unblocked-v0-m1--m9)) with packaging,
lint, types and CI configured — but no modules are written.

Run `make install`, then `make check`.

Next action: resolve the two blockers in
[docs/10-decisions.md](docs/10-decisions.md#open-questions) — **Q-001** (which concrete
models and providers) and **Q-002** (Jev access) — then start V0-M1.

## Where to look

| You want to | Read |
|---|---|
| Understand the brief and the win condition | [docs/00-problem-and-brief.md](docs/00-problem-and-brief.md) |
| See the whole system | [docs/01-system-architecture.md](docs/01-system-architecture.md) |
| Work on the estimator | [docs/02-complexity-estimator.md](docs/02-complexity-estimator.md) |
| Work on routing or tools | [docs/03-routing-tiers-and-tools.md](docs/03-routing-tiers-and-tools.md) |
| Work on confidence or escalation | [docs/04-confidence-and-escalation.md](docs/04-confidence-and-escalation.md) |
| **Write any code** | [docs/06-coding-patterns.md](docs/06-coding-patterns.md) — mandatory |
| Know what to build next | [docs/07-version-plan.md](docs/07-version-plan.md) |
| Prove the claim | [docs/08-benchmark-plan.md](docs/08-benchmark-plan.md) |
| Look up a type | [docs/09-data-contracts.md](docs/09-data-contracts.md) |
| Know why something is the way it is | [docs/10-decisions.md](docs/10-decisions.md) |
| Know where a file goes | [docs/11-repo-structure.md](docs/11-repo-structure.md) |

Full index: [docs/README.md](docs/README.md)

## Hard rules

- **Config as data.** No magic numbers in code. Thresholds, prices, model names, timeouts,
  tier graphs all live in `neuroroute/config/*.yaml`.
- **Protocols at every seam.** Never import a concrete implementation across package lines.
- **Every external call gets a span and a timeout.** An untracked call is an untracked
  dollar and a hole in the benchmark.
- **Only numbers we measured ourselves** go in the submission. Not the vendor's. (D-012)

Last reviewed: 2026-11-28.
