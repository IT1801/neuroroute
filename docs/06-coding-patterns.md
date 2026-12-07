# 06 — Coding Patterns

**Read this before writing code in this repo.** These are not style preferences; each rule
exists because breaking it costs us a specific thing — usually the ability to swap V2/V1 or
to trust a benchmark number.

## Stack

| | Choice | Why |
|---|---|---|
| Language | Python 3.11+ | `asyncio.TaskGroup`, `Self`, better error locations |
| Types | pydantic v2 | Validation at boundaries, free JSON serialization for traces |
| HTTP server | FastAPI | Async, automatic OpenAPI for the demo |
| HTTP client | httpx (async) | One client, connection pooling, per-request timeouts |
| Tests | pytest + pytest-asyncio | — |
| Lint/format | ruff | One tool, fast |
| Types checked by | mypy, strict on `neuroroute/` | Protocol conformance is load-bearing here |
| Config | YAML via pydantic-settings | Config as data, validated on load |

Keep the dependency list short. Every added dependency is a thing that can break during a
demo.

## Rule 1 — Protocols at every seam

Every swappable component is defined by a Protocol in its package's `base.py`. Nothing
imports a concrete implementation across package lines.

```python
# estimator/base.py
class ComplexityEstimator(Protocol):
    name: ClassVar[str]
    async def estimate(self, req: Request, sig: Signals) -> ComplexityVerdict: ...
```

```python
# planner/planner.py
from neuroroute.estimator.base import ComplexityEstimator   # ✅ the protocol

from neuroroute.estimator.jev import JevEstimator            # ❌ never
```

Seams that must be protocols: `ComplexityEstimator`, `ModelClient`, `Tool`,
`ConfidenceSignal`, `TelemetrySink`.

**Why:** the entire V2/V1 plan ([07](07-version-plan.md)) depends on estimators being
interchangeable by config. One concrete import in the planner and we are editing core code
to switch versions — during a hackathon, at the worst possible time.

## Rule 2 — Typed objects cross boundaries, never dicts

```python
async def estimate(self, req: Request, sig: Signals) -> ComplexityVerdict: ...   # ✅
async def estimate(self, data: dict) -> dict: ...                                # ❌
```

Dicts inside a function are fine. Dicts as a module's public interface are not: they make
every call site a guess and every refactor a search. `meta: dict` on spans is the one
sanctioned exception, because its contents are genuinely node-specific.

## Rule 3 — Config as data, no magic numbers

Every threshold, price, model name, timeout, tier definition and fusion weight lives in
`neuroroute/config/*.yaml`.

```python
if verdict.difficulty.confidence < 0.6:              # ❌
if verdict.difficulty.confidence < cfg.min_conf:     # ✅
```

**Why:** tuning happens against the benchmark, iteratively, late at night. Tuning via code
edits means every experiment is a diff, and `meta.json` can no longer record what the
configuration actually was — which breaks reproducibility of our own results.

Config is validated into pydantic models at startup. A malformed config fails loudly at
boot, not mysteriously mid-request.

## Rule 4 — Context carries state, nothing is global

```python
class Context:
    request:  Request
    budget:   Budget
    spans:    list[Span]
    cfg:      Config
    clock:    Clock
    deadline: float

    def span(self, kind, name, **kw) -> AbstractAsyncContextManager[Span]: ...
    def child(self) -> Context: ...     # for a parallel branch
```

Every stage takes `ctx` and returns a typed result. No module-level mutable state, no
singletons, no implicit globals.

**Why:** the benchmark runs hundreds of requests concurrently. Global budget or global
spans means cross-contaminated numbers, and the corruption is subtle enough that we might
publish wrong results without noticing.

## Rule 5 — Errors are typed and never silent

```python
# core/errors.py
class NeuroRouteError(Exception): ...

class ProviderError(NeuroRouteError): ...       # upstream failed
class TimeoutError_(ProviderError): ...
class RateLimitError(ProviderError): ...
class BudgetExceeded(NeuroRouteError): ...
class ToolFailure(NeuroRouteError): ...         # tool ran, did not succeed
class ConfigError(NeuroRouteError): ...         # fail at boot
```

- Never `except Exception: pass`. Never swallow without a span recording it.
- Tool failures do **not** propagate as exceptions past the node boundary — they become
  `ToolResult(ok=False, error=…)`, because the model needs to be told the tool failed and
  the request should continue.
- Provider failures are retried with jittered backoff at most twice, then escalate or
  abstain.
- Every `except` sets `span.ok=False` and `span.error`.

## Rule 6 — Everything external is async, with an explicit timeout

```python
async def run(self, args, ctx):
    async with asyncio.timeout(self.timeout_ms / 1000):     # ✅ always
        ...
```

- No blocking I/O in an async function. CPU-bound work (the V1 encoder forward pass) goes
  through `asyncio.to_thread`.
- Parallel DAG nodes use `asyncio.TaskGroup`, not sequential awaits. Parallel tool prefetch
  is the entire latency argument for choosing tools over RAG — serializing it silently
  gives that advantage away.
- Timeouts come from config, never hardcoded.
- Every timeout is bounded by the *remaining* budget, not just its own limit.

## Rule 7 — Record and replay every external call

```python
# cassettes/jev/{sha256(request_body)}.json
```

A middleware layer on the httpx client records responses on first call and replays them
when `NEUROROUTE_CASSETTE=replay`.

**Why this is not optional:**

- The demo must work on a conference network, or without one
- Benchmark runs must be reproducible — otherwise A/B comparisons measure provider variance
  rather than our changes
- Jev is early-access; if access lapses mid-event, recorded cassettes keep the demo alive
- Golden tests need deterministic model output

Record mode during development; replay mode in CI and for the demo. This is cheap to build
early and impossible to retrofit the night before.

## Rule 8 — Three test layers

| Layer | Location | Deps | What it covers |
|---|---|---|---|
| unit | `tests/unit/` | none | Tier selection, budget math, fusion, controller logic |
| contract | `tests/contract/` | fakes | Each protocol implementation conforms; estimators are interchangeable |
| golden | `tests/golden/` | cassettes | Full pipeline, deterministic, asserts on `tier_path` |

Required unit tests, because each guards a stated invariant:

- `risk=high, difficulty=trivial → T3` (risk dominates — [03](03-routing-tiers-and-tools.md))
- `difficulty.confidence < 0.6 → tier up, never down` (uncertainty routes upward)
- escalation cannot exceed `max_escalations`
- escalation cannot exceed cumulative budget
- `best_of(history)` never returns a lower-confidence draft than an earlier attempt
- diminishing-returns check terminates when Δconfidence < 0.05
- a hard fail forces escalation regardless of fused score
- fusion renormalizes correctly when a signal is unavailable

Contract tests run the *same* suite against V0, V2 (cassettes) and V1, which is what
actually guarantees the estimators are swappable.

## Rule 9 — Structured logging only

```python
log.info("tier_selected", request_id=ctx.request.id, tier=tier, difficulty=…)   # ✅
log.info(f"routing {ctx.request.id} to {tier}")                                 # ❌
```

One JSONL line per event. Human-readable logs are for humans; our logs are read by
`bench/reporting/report.py` and by the V1 training pipeline.

## Rule 10 — Naming conventions

| Thing | Convention | Example |
|---|---|---|
| Protocol | noun, no suffix | `ComplexityEstimator` |
| Implementation | `{Variant}{Protocol}` | `JevEstimator`, `TrainedEstimator` |
| Stage entry point | verb | `estimate()`, `plan()`, `execute()`, `score()`, `decide()` |
| Config model | `{Area}Config` | `TierConfig`, `ThresholdConfig` |
| Enum | singular | `Tier`, `Risk`, `Difficulty` |
| Span kind | lowercase snake | `model`, `tool`, `estimator` |
| Tier | `T0`–`T3` everywhere | not "easy"/"cheap" |

Stage function names match the brief's stage names. A judge should be able to read the
brief's pipeline and grep for each stage.

## Rule 11 — Module shape

Each package:

```
package/
├── __init__.py     exports only the public entry point
├── base.py         the Protocol + its types
├── {impl}.py       one implementation per file
└── _internal.py    helpers, underscore-prefixed
```

If a file exceeds ~300 lines, split it. If a package needs more than one public entry
point, it is two packages.

## Rule 12 — Docstrings state contracts, not restatements

```python
async def estimate(self, req: Request, sig: Signals) -> ComplexityVerdict:
    """Judge difficulty, risk and tool needs for a request.

    Never raises: on provider failure, returns a heuristic verdict with
    degraded=True rather than propagating. Callers may assume a verdict
    always comes back, and must check `degraded` before trusting confidences.

    Latency: p95 target 500ms (V2, network) / 15ms (V1, local).
    """
```

State what callers may assume, what the failure behaviour is, and the latency budget.
Don't restate the signature.

## Pre-commit checklist

- [ ] `ruff check . && ruff format .`
- [ ] `mypy neuroroute/` clean
- [ ] `pytest tests/unit tests/contract` green
- [ ] No new magic numbers (grep the diff for bare floats)
- [ ] No concrete cross-package imports (grep for `from neuroroute.estimator.jev`)
- [ ] Every new external call has a span and a timeout
- [ ] New config keys documented in the relevant `docs/` file
