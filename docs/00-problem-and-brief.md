# 00 — Problem and Brief

## The brief, restated

Source: *NeuroRoute: Project Deep Dive* (Nov 26, 2026), challenge **SNH-AI-02**, SpectoV
National Hackathon AI track.

`Input → Model → Output` is the wrong shape. Inputs need wildly different amounts of
compute, so a fixed pipeline either overspends on easy queries or underserves hard ones.
A greeting and a multi-step medical question should not cost the same.

NeuroRoute treats every request as a **planning problem**: estimate how hard and how
risky the input is, assemble a graph of models and tools sized to that estimate, run it,
check its own confidence, then stop or escalate.

## What the system must decide, per input

The brief lists seven decisions the system must make on its own:

1. Which model should run
2. Whether retrieval is needed
3. Whether vision or audio processing is needed
4. Whether an external tool should be called
5. Whether a second model should verify the result
6. How much compute budget to allocate
7. When to stop reasoning

> **Note on decision 2.** We satisfy "whether retrieval is needed" through the tool layer
> rather than a separate RAG subsystem — retrieval is one tool among several. The
> reasoning is in [03 — Routing Tiers and Tools](03-routing-tiers-and-tools.md#why-tool-calls-instead-of-rag).

## Required pipeline

```
Input → Complexity Estimator → Model/Tool Graph Generation
      → Execution → Confidence Check → Escalation / Termination
```

We implement this literally. The stage names in the code match the stage names here, so a
judge reading the brief can find each stage in the repo. See
[01 — System Architecture](01-system-architecture.md).

## The brief's reference tiers

| Request type | Path | Target latency |
|---|---|---|
| Easy | Small model | 120 ms |
| Moderate | RAG + medium model | 600 ms |
| High-risk | Multiple models + verification | 2.5 s |

These are the brief's numbers and they are our latency budgets. Our tier table
([03](03-routing-tiers-and-tools.md)) adds a cache/reflex tier below "easy" and swaps RAG
for tool calls in the middle tier, but keeps all three latency targets unchanged.

## Required deliverables

| Deliverable | Where we satisfy it | Doc |
|---|---|---|
| At least 3 models or computational components | 4 model tiers + N tools + verifier | [01](01-system-architecture.md) |
| Dynamic routing | Estimator → Planner → Plan DAG | [02](02-complexity-estimator.md), [03](03-routing-tiers-and-tools.md) |
| Confidence estimation | Multi-signal fused scorer | [04](04-confidence-and-escalation.md) |
| Cost and latency tracking | Span-per-node telemetry, JSONL sink | [05](05-telemetry-cost-latency.md) |
| Automatic escalation | Escalation controller with budget guard | [04](04-confidence-and-escalation.md) |
| Measurable improvement over a fixed pipeline | Benchmark harness vs. 4 baselines | [08](08-benchmark-plan.md) |

## What "winning" means numerically

The brief's bar: *the same or better answer quality as a fixed "always use the big model"
pipeline, at lower average cost and latency.*

So the headline claim has a fixed shape:

> On a stratified set of N requests, NeuroRoute scored **Q** against the always-large
> baseline's **Q₀** (Q ≥ Q₀), at **C%** of its cost and **L%** of its p95 latency.

Three things follow from that shape, and they drive a lot of our design:

1. **Quality must be measured, not asserted.** We need a scoring function per dataset
   bucket before we need a router. See [08](08-benchmark-plan.md).
2. **Cost and latency must be recorded per request, not estimated.** Hence
   span-level telemetry from day one, not bolted on at the end.
3. **We must beat a cost-matched random router, not just the big model.** Beating
   always-large on cost is trivial (send everything to the small model). The hard claim is
   that the *estimator* adds value over a coin flip at the same tier mix. That baseline is
   B2 in [08](08-benchmark-plan.md) and it is the one we are most likely to fail.

## Non-goals

Stated so we don't drift:

- Not building a general agent framework. The plan DAG is small and bounded by design.
- Not training a foundation model. V2 trains small heads on top of a frozen encoder.
- Not maintaining a vector database. Document search, if used, is a tool backed by
  whatever index is cheapest to stand up.
- Not optimizing for production hardening (auth, multi-tenancy, rate limits) beyond what a
  demo needs.
