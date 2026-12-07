# Core pipeline

## What lives here

| Folder | Holds |
|---|---|
| `src/neuroroute/core/` | Types (`contracts/`), config models (`config.py`), `Context`, errors, logging, pricing, budgets. Imports nothing else from the package. |
| `src/neuroroute/pipeline/orchestrator.py` | The whole request loop, and the **only** place escalation lives. |
| `src/neuroroute/pipeline/{ingest,signals,planner,executor,confidence,escalation}/` | One folder per stage. |
| `src/neuroroute/runtime.py` | Composition root: builds every concrete component from config and hands them to the orchestrator as protocols. |
| `src/neuroroute/api/` | FastAPI app (`app.py`), wiring factories (`deps.py`), UI data. |
| `src/neuroroute/telemetry/`, `storage/` | Spans, cost, JSONL sinks. |

Flow (orchestrator docstring): ingest → signals → T0 probe → estimator → planner →
[tools] → model → verifier → confidence → escalation → response.

## Seams to keep

- Stages receive components as **protocols** through `Services`; concretes are built only
  in `runtime.py` / `api/deps.py`. `ruff` bans the known concrete imports (pyproject
  `banned-api`).
- Typed pydantic objects between stages; `meta: dict` on spans is the one exception.
- Per-request state lives on `Context` (`ctx.once(...)` to share one computation across
  parallel components in a request). No module-level state: the benchmark runs requests
  concurrently.
- Parallel nodes run under `asyncio.TaskGroup`.

## Decisions that look like bugs

- Risk is checked before difficulty (D-003). Low confidence routes **up** (D-004).
- `best_of(history)` never returns a lower-confidence draft than an earlier attempt.
- A FAIL at T3 returns the answer flagged `unverified` with an alert (D-032, D-034);
  the verifier always runs.
- The verifier is a different model family from the generator (D-008).
- Discarded speculative work still emits spans, so cost numbers are honest.

## Adding or changing something

- New config key: add it to the YAML in `config/base/`, the pydantic model in
  `core/config.py`, and document it in the matching `docs/0x` file.
- New stage component: define/extend the protocol in that stage's `base.py`, implement it,
  wire it in `api/deps.py` and `config/base/runtime.yaml` `wiring`.
- Every external call: a span **and** a timeout from config.

## Testing

`tests/unit/test_orchestrator.py`, `test_escalation.py`, `test_planner_tiers.py`,
`test_verifier.py`, `test_api.py`; fakes in `tests/pipeline_fakes.py`. Run `make check`.
