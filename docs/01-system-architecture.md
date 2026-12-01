# 01 — System Architecture

## The seven stages

The brief's pipeline, implemented literally. Each arrow is a typed object; each box is a
module with one public entry point.

```
                        ┌──────────────────────────────────────────┐
  text / image / audio  │                                          │
  ───────────────────►  │  1. INGEST                               │
                        │     normalize → Request envelope         │
                        │     modality detection, token count      │
                        └────────────────┬─────────────────────────┘
                                         │ Request
                        ┌────────────────▼─────────────────────────┐
                        │  2. SIGNALS            (<5 ms, local)    │
                        │     length, language, risk lexicon,      │
                        │     cache probe, syntactic markers       │
                        └────────────────┬─────────────────────────┘
                                         │ Signals
                        ┌────────────────▼─────────────────────────┐
                        │  3. COMPLEXITY ESTIMATOR                 │
                        │     V0 heuristic │ V1 Jev │ V2 own heads │
                        └────────────────┬─────────────────────────┘
                                         │ ComplexityVerdict
                        ┌────────────────▼─────────────────────────┐
                        │  4. PLANNER  (graph generation)          │
                        │     verdict → tier → ExecutionPlan DAG   │
                        │     + Budget allocation                  │
                        └────────────────┬─────────────────────────┘
                                         │ ExecutionPlan + Budget
                        ┌────────────────▼─────────────────────────┐
                        │  5. EXECUTOR                             │
                        │     async DAG runner                     │
                        │     model nodes │ tool nodes │ verifier  │
                        │     emits a Span per node                │
                        └────────────────┬─────────────────────────┘
                                         │ Draft + Spans
                        ┌────────────────▼─────────────────────────┐
                        │  6. CONFIDENCE CHECK                     │
                        │     fuse signals → ConfidenceReport      │
                        └────────────────┬─────────────────────────┘
                                         │ ConfidenceReport
                        ┌────────────────▼─────────────────────────┐
                        │  7. ESCALATION CONTROLLER                │
                        │     terminate │ re-plan at higher tier   │
                        │     │ abstain                            │
                        └──────┬───────────────────────┬───────────┘
                               │                       │
                      ┌────────▼────────┐     ┌────────▼─────────┐
                      │ Response        │     │ back to stage 4  │
                      │ + Trace         │     │ (bounded loop)   │
                      └─────────────────┘     └──────────────────┘
```

The loop from 7 back to 4 is the only cycle in the system. It is bounded by
`Budget.max_escalations` (default 2) and by remaining cost/time budget. See
[04 — Confidence and Escalation](04-confidence-and-escalation.md).

## Stage contracts

Full type definitions live in [09 — Data Contracts](09-data-contracts.md). The summary:

| Stage | Input | Output | Target budget |
|---|---|---|---|
| 1 Ingest | raw HTTP body | `Request` | < 2 ms |
| 2 Signals | `Request` | `Signals` | < 5 ms |
| 3 Estimator | `Request`, `Signals` | `ComplexityVerdict` | V0 < 1 ms · V1 70–500 ms · V2 < 15 ms |
| 4 Planner | `ComplexityVerdict` | `ExecutionPlan`, `Budget` | < 1 ms |
| 5 Executor | `ExecutionPlan`, `Budget` | `Draft`, `list[Span]` | tier-dependent |
| 6 Confidence | `Draft`, `Spans`, `Verdict` | `ConfidenceReport` | < 10 ms (no extra model call at T0–T2) |
| 7 Escalation | `ConfidenceReport`, `Budget` | `Response` or re-plan | < 1 ms |

**The estimator's latency is the central architectural risk.** The brief's easy-tier budget
is 120 ms end to end. V1 (Jev) is a network call that TypeSafe's own blog puts at
70–500 ms. At the top of that range the router alone is 4× the whole budget. Three
mitigations, all in the design rather than bolted on:

1. **Tier 0 bypasses the estimator entirely.** A cache hit or a high-confidence cheap
   signal gate answers without ever calling stage 3.
2. **Speculative parallel execution.** For requests the signal gate marks *probably easy*,
   fire the small model and the estimator concurrently; if the verdict comes back "easy",
   the small model's answer is already in hand and we cancel nothing. If it comes back
   "hard", we discard the small answer and re-plan. We pay for one wasted small call to
   save the estimator's latency on the common path.
3. **Measure before committing.** Milestone V1-M0 in [07](07-version-plan.md) is a
   latency probe against the real Jev API. If measured p95 exceeds ~60 ms we route the
   easy tier around V1 permanently and keep V1 only for T2/T3 decisions, where a 500 ms
   router is affordable against a 2.5 s budget.

## Component inventory

The brief needs "at least 3 computational components." We have substantially more, and
they fall into four kinds.

### Model nodes

| Role | Used by | Notes |
|---|---|---|
| `tiny` | T0 reflex | Intent/template classification, or a local sentence model |
| `small` | T1 | Fast, cheap chat model. The workhorse. |
| `medium` | T2 | Tool-use capable, better instruction following |
| `large` | T3 | Strongest reasoning model available |
| `verifier` | T3 | **A different model family than the generator**, deliberately |

The verifier must not be the same model as the generator. A model checking its own work
agrees with itself; cross-family disagreement is the signal we actually want. Concrete
choices are deferred to [10 — Decisions](10-decisions.md#open-questions) because they
depend on which API keys the team has.

### Tool nodes

Tools are the replacement for a RAG subsystem. See
[03](03-routing-tiers-and-tools.md#the-tool-catalogue) for the catalogue. Minimum set for
the demo: `calculator`, `clock`, `web_search`, `doc_search`, `http_get`.

### Judgment nodes

The complexity estimator (stage 3) and the confidence scorer (stage 6). V1 makes the
estimator a hosted model call; V2 makes it a local neural forward pass. Either way it is a
real computational component, not an if-statement.

### Modality nodes

| Node | Trigger | Output |
|---|---|---|
| `vision` | `Request.modality` contains image | caption / OCR text merged into the prompt |
| `audio` | `Request.modality` contains audio | transcript merged into the prompt |

Both run *before* the estimator when present, because the estimator needs text to judge.
This means multimodal requests have a latency floor above the easy tier by construction —
a known and acceptable consequence.

## Repo layout

```
neuroRoute/
├── neuroroute/
│   ├── api/
│   │   ├── app.py              FastAPI app, /route, /trace/{id}, /health
│   │   └── schemas.py          HTTP request/response models
│   ├── core/
│   │   ├── envelope.py         Request, Response, Trace
│   │   ├── budget.py           Budget, BudgetExceeded accounting
│   │   ├── errors.py           error taxonomy (see doc 06)
│   │   ├── registry.py         generic name → impl registry
│   │   └── clock.py            injectable time source (tests need this)
│   ├── signals/
│   │   ├── extract.py          stage 2
│   │   └── lexicon.py          risk keyword lists, per-domain
│   ├── estimator/
│   │   ├── base.py             ComplexityEstimator protocol
│   │   ├── heuristic.py        V0
│   │   ├── jev.py              V1
│   │   ├── trained.py          V2
│   │   └── calibration.py      temperature / isotonic fitting
│   ├── planner/
│   │   ├── tiers.py            tier definitions, loaded from config
│   │   ├── planner.py          stage 4
│   │   └── plan.py             ExecutionPlan, PlanNode
│   ├── executor/
│   │   ├── runner.py           async DAG runner, stage 5
│   │   └── nodes/              one module per node kind
│   ├── models/
│   │   ├── base.py             ModelClient protocol
│   │   └── providers/          one module per provider
│   ├── tools/
│   │   ├── base.py             Tool protocol
│   │   └── impls/              one module per tool
│   ├── confidence/
│   │   ├── scorer.py           stage 6, fusion
│   │   └── signals/            one module per confidence signal
│   ├── escalation/
│   │   └── controller.py       stage 7
│   ├── telemetry/
│   │   ├── spans.py            Span, span context manager
│   │   ├── cost.py             price table lookup
│   │   └── sink.py             JSONL writer
│   └── config/
│       ├── tiers.yaml          tier → node graph, budgets
│       ├── models.yaml         model names, prices, limits
│       ├── thresholds.yaml     confidence thresholds per risk level
│       └── tools.yaml          tool enablement and timeouts
├── bench/
│   ├── datasets/               stratified request sets + labels
│   ├── baselines/              B0 always-large … B3 oracle
│   ├── run.py                  harness entry point
│   └── report.py              tables + charts
├── training/                   V2 only
│   ├── prepare.py              logs → labelled dataset
│   ├── train_heads.py
│   └── evaluate.py
├── cassettes/                  recorded external calls, for offline replay
├── tests/
│   ├── unit/                   pure logic, no I/O
│   ├── contract/               fake providers, protocol conformance
│   └── golden/                 full pipeline against cassettes
├── docs/
├── .agents/
├── context.md
└── CLAUDE.md
```

Rationale for the shape: **every stage is its own package with a `base.py` protocol**, so
V1 and V2 of the estimator are two files behind one interface and selectable by config.
The same applies to models and tools. Nothing in `planner/` imports from `estimator/jev.py`
— it imports the protocol. See [06 — Coding Patterns](06-coding-patterns.md).

## Request lifecycle, concretely

A moderate request, `"What did our Q3 refund policy change to, and what's 15% of $240?"`:

1. **Ingest** — text only, 68 tokens. `Request(id=r_01h…, text=…, modality={text})`
2. **Signals** — no cache hit; `has_arithmetic=True`; `has_temporal_reference=True`
   ("Q3"); risk lexicon clean; length band `short`
3. **Estimator** — `difficulty=moderate (p=0.71)`, `risk=low (p=0.88)`,
   `needs_tools=[doc_search, calculator] (p=0.79, 0.93)`, `needs_verification=no (p=0.84)`
4. **Planner** — tier **T2**. Plan DAG:
   ```
   doc_search ─┐
               ├─► medium_model ─► done
   calculator ─┘
   ```
   Both tools run in parallel *before* the model turn — planner-declared prefetch, the
   mechanism that buys back the latency a tool-call round-trip would cost. Budget:
   `max_ms=600, max_usd=0.004, max_escalations=1`
5. **Executor** — tools resolve in 90 ms (parallel), model turn 310 ms. Total 400 ms.
   Four spans emitted.
6. **Confidence** — answer cites both tool results; mean logprob healthy; grounding
   signal strong → `confidence=0.86`
7. **Escalation** — `0.86 ≥ threshold(risk=low) = 0.70` → terminate. Response returned
   with trace id.

Cost: one medium-model call and two cheap tool calls. The always-large baseline would have
spent a large-model call and, lacking tools, probably got the arithmetic wrong.

## Where the stages can fail

| Failure | Stage | Handling |
|---|---|---|
| Estimator unreachable | 3 | Fall back to V0 heuristic, flag `degraded` on the trace |
| Estimator says easy, request was hard | 3 | Confidence check catches it → escalate. This is the designed-for case. |
| Estimator says hard, request was easy | 3 | Overspend. Invisible without the oracle baseline — which is why B3 exists in [08](08-benchmark-plan.md). |
| Tool timeout | 5 | Node returns typed `ToolFailure`; model told the tool failed; grounding signal drops |
| Model rate-limited | 5 | Bounded retry with jitter, then escalate tier or abstain |
| Budget exhausted mid-plan | 5 | Stop, return best draft so far with `status=budget_exhausted` |
| Confidence never clears threshold | 7 | Abstain with `status=low_confidence`. Never silently return a bad answer at high risk. |

The second row is the thesis of the whole project: the estimator is *allowed* to be wrong,
because the confidence check is the safety net. That is why we spend design effort on
confidence fusion rather than on making the estimator perfect.
