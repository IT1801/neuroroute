# Tools and model clients

## What lives here

| Where | What |
|---|---|
| `src/neuroroute/providers/tools/base.py` | `Tool` protocol and the shared run wrapper (span, timeout, error → `ToolResult(ok=False)`). |
| `providers/tools/impls/` | `calculator`, `clock`, `doc_search` (BM25 over our docs; this *is* retrieval, D-001), `web_search`. |
| `providers/tools/registry.py` | Builds the catalogue from `config/base/tools.yaml`. |
| `providers/models/` | `ModelClient` protocol (`base.py`), `openrouter.py`, `sprout_replay.py` (replay mode), `fake.py`. |
| `providers/jev/` | `JevClient` protocol and the TypeSafe client (V2). |
| `providers/cassette/` | Record/replay transport (`NEUROROUTE_CASSETTE`). |
| `config/base/models.yaml` | Roles (small / medium / large / verifier), model ids, prices, verifier mapping. |

## Rules

- A tool **never raises** for a tool-level problem: bad args, timeout or provider error
  return `ToolResult(ok=False, error=...)` so the model is told. Only cancellation
  propagates.
- One span per tool call; timeout = `min(config timeout, time left in the request)`.
- Prices, timeouts and model ids come from YAML. Prices are what the provider bills, not
  vendor benchmarks (D-012).
- The pipeline imports protocols only; concrete clients are wired in `api/deps.py` /
  `runtime.py`.
- Verifier family differs from the generator's (`models.yaml` `verification`, D-008).

## Recipes

**Add a tool:** add the name to `ToolName` (`core/contracts/enums.py`); write
`impls/<name>.py` implementing `Tool`; add its block to `tools.yaml` (`enabled`,
`timeout_ms`, `cost_usd`, `prefetch_safe`); register it in `registry.py`; add examples to
`tool_examples.yaml` if the estimator should predict it; add `tests/unit/test_<name>.py`
and add example arguments to `VALID_ARGS` in `tests/contract/test_tool_contract.py`.

**Change or add a model:** edit the role in `models.yaml` (id, prices, limits). Keep the
verifier from a different family. Replay mode reads SPROUT columns (`sprout_column`), so a
model outside SPROUT works in live mode only. Record the change as a decision.

## Principles that are easy to break

- **Tools must be safe to call speculatively.** The planner prefetches tools the
  estimator *predicts*, so some calls are wasted: no side effects, idempotent, cheap. A
  tool that can't be prefetched sets `prefetch_safe: false` in `tools.yaml`.
- **Discarded prefetch still emits its span.** We paid for it.
- **Never fake a signal.** If a provider returns no logprobs, the draft says
  `available=False`; a made-up default silently corrupts confidence everywhere.
- **Usage must be accurate**: token counts feed the cost numbers. If a provider omits
  them, the client estimates them (`estimate_usage`, characters ÷ 4) and the span gets
  `meta.usage_estimated=true`, so a call is never recorded as free (D-041).
- **Retries are bounded and visible**: at most `max_retries` (2, from config), and each
  attempt gets its own span. A silent retry loop turns a fast tier into a slow one with
  nothing in the trace.
- **Verifier family ≠ generator family** is checked at boot (`core/config.py`); a
  matching pair fails to start.
- **Cassettes** (`NEUROROUTE_CASSETTE=replay`) make tests and demos reproducible; every
  new external client goes through the cassette transport.

## Definition of done

- [ ] Implements the protocol and passes its contract suite
- [ ] Failures return typed results, never raise past the tool boundary
- [ ] Timeout from config, bounded by the request deadline
- [ ] Span with accurate `usd` and `tokens_*`
- [ ] Works under cassette replay
- [ ] JSON schema correct (the model must be able to call it)
- [ ] Prices in `models.yaml` / `tools.yaml` with the date they were read

## Testing

`tests/contract/test_tool_contract.py`, `test_model_clients.py`; per-tool unit tests in
`tests/unit/`. Never call a paid API from tests: use fakes or cassettes.
