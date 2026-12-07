# CLAUDE.md

Entry point for Claude Code sessions in this repo.

## Read first

1. [context.md](context.md) — one-page orientation. Always.
2. [docs/06-coding-patterns.md](docs/06-coding-patterns.md) — **before writing any code.**
   Non-negotiable.
3. The area file in [.agents/](.agents/) for whatever you're working on.

Full doc index: [docs/README.md](docs/README.md)

## What this project is

NeuroRoute (challenge SNH-AI-02, SpectoV National Hackathon) routes each inference request
through a compute path sized to that request. Estimate difficulty and risk → build a
model/tool graph → execute → check confidence → stop or escalate.

The claim we must prove: **quality ≥ always-use-the-big-model, at lower cost and p95
latency.**

## Status

**Pre-code.** The Wave 1 directory skeleton, packaging, lint/type config and CI exist
([docs/11](docs/11-repo-structure.md)). No modules are written yet.

**Where files go:** [docs/11-repo-structure.md](docs/11-repo-structure.md). Don't invent a
location — the import rules in that doc are enforced by `ruff`'s banned-import config in
`pyproject.toml`, so a concrete provider imported from `pipeline/` fails lint.

Blocked on two open questions in
[docs/10-decisions.md](docs/10-decisions.md#open-questions): **Q-001** (which concrete
models/providers) and **Q-002** (Jev API access). Don't guess at either — ask.

Next build step: **V0-M1** in [docs/07-version-plan.md](docs/07-version-plan.md).

## Non-negotiable rules

These come from [docs/06-coding-patterns.md](docs/06-coding-patterns.md). Each exists
because breaking it costs something specific.

| Rule | Why |
|---|---|
| Protocols at every seam; never import a concrete impl across packages | The whole V0/V2/V1 estimator-swap plan depends on it |
| Typed pydantic objects cross boundaries, never dicts | `meta: dict` on spans is the one exception |
| No magic numbers — config lives in `neuroroute/config/*.yaml` | Tuning happens against the benchmark; code edits break reproducibility |
| `Context` carries state; no globals, no singletons | The benchmark runs hundreds of concurrent requests |
| Every external call: a span **and** a timeout | An untracked call is a hole in the benchmark |
| Errors are typed; never `except Exception: pass` | See `core/errors.py` taxonomy |
| Tool failures become `ToolResult(ok=False)`, not exceptions | The model needs to be told the tool failed |
| Parallel DAG nodes use `asyncio.TaskGroup` | Parallel tool prefetch is the entire latency argument for tools-over-RAG |
| Structured logging only (JSONL) | Logs are read by `bench/reporting/report.py` and the V1 training pipeline |

## Design invariants — don't "fix" these

They look like bugs and aren't. Each is a recorded decision in
[docs/10-decisions.md](docs/10-decisions.md).

- **Risk is checked before difficulty** in tier selection. A trivial-looking high-risk
  question goes to T3. (D-003)
- **Low estimator confidence routes *up*.** Never down. (D-004)
- **There is no RAG subsystem.** Retrieval is the `doc_search` tool. If you find yourself
  adding a vector DB, read D-001 first.
- **Jev is not an encoder** and returns no embeddings. V2 uses it as the judgment layer
  directly. (D-002)
- **The verifier is a different model family** from the generator, deliberately. (D-008)
- **Abstention is a valid outcome**, not a failure to fix. (D-010; since D-032 a FAIL at T3
  returns the answer flagged `unverified`, and abstention is kept for "no answer at all".)
- **`best_of(history)` never returns a lower-confidence draft** than an earlier attempt.
  Escalation must not be able to make the answer worse.
- **Discarded speculative work still emits spans.** We paid for it; hiding it would flatter
  our cost numbers.

## Commands

```bash
make install     # editable install + pre-commit hooks
make check       # lint + types + fast tests — run before every commit
make test-all    # + golden tests (cassette replay)
make bench       # full benchmark against all baselines
make probe       # V1-M0: measure real Jev latency — the gate
make serve       # API with reload
```

Env: see [.env.example](.env.example). The one that matters most is
`NEUROROUTE_CASSETTE=record|replay|off` — `replay` for CI and demos.

## Working style for this repo

**Ask before guessing on Q-001 and Q-002.** Model choice and Jev access change the
architecture. [docs/07-version-plan.md](docs/07-version-plan.md#v1-m0-is-a-gate-not-a-task)
has the decision table for each Jev latency outcome.

**Respect milestone ordering.** Telemetry (V0-M2) before estimators. Benchmark (V0-M9)
before V2. These orderings are decisions D-006 and D-007, not suggestions — building the
estimator before the benchmark means tuning by vibes.

**Update the docs with the code.** If you add a config key, document it in the relevant
`docs/` file. If you make a design choice, append a D-0NN entry to
[docs/10-decisions.md](docs/10-decisions.md) — append, don't rewrite history.

**Don't inflate numbers.** If a benchmark run is bad, report it with the output.
[docs/08-benchmark-plan.md](docs/08-benchmark-plan.md#interpreting-bad-results) has the
diagnosis table for each failure mode, decided in advance precisely so we react to data
rather than to panic.

**Never cite vendor-published performance figures as our results.** (D-012)

## Area guides

| Working on | Read |
|---|---|
| Pipeline, executor, telemetry, core types | [.agents/core-pipeline.md](.agents/core-pipeline.md) |
| Complexity estimator (V0/V2/V1) | [.agents/estimator.md](.agents/estimator.md) |
| Tools and model clients | [.agents/tools.md](.agents/tools.md) |
| Benchmark, datasets, scoring | [.agents/benchmark.md](.agents/benchmark.md) |
