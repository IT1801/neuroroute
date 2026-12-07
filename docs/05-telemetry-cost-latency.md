# 05 — Telemetry, Cost and Latency

"Cost and latency tracking" is a required deliverable, and the benchmark claim is
arithmetic over this data. So telemetry is built first, not last — if it arrives late, the
numbers in the final report are reconstructions rather than measurements.

## The span model

One `Span` per node execution. Spans are the atomic unit of everything we report.

```python
class Span(BaseModel):
    span_id:    str
    request_id: str
    parent_id:  str | None

    kind:  SpanKind       # ingest|signals|estimator|planner|model|tool|verifier|confidence
    name:  str            # "small_model", "calculator", "jev", …
    tier:  Tier | None
    attempt: int          # 0 for first pass, 1+ after escalation

    started_at: float     # monotonic
    duration_ms: float

    tokens_in:  int = 0
    tokens_out: int = 0
    usd:        float = 0.0

    cache_hit: bool = False
    ok:        bool = True
    error:     str | None = None

    meta: dict = {}       # node-specific: temperature, k, tool args hash
```

Rules:

- **Every** external call is wrapped in a span. No exceptions — an untracked call is an
  untracked dollar and a hole in the benchmark.
- Spans are emitted even on failure, with `ok=False`. Failed work still costs money and
  time, and excluding it would flatter our numbers.
- `duration_ms` uses a monotonic clock from `core/clock.py`, which is injectable so tests
  can control time.

## Usage

A context manager, so a span cannot be forgotten or leaked on an exception path:

```python
async with ctx.span(SpanKind.MODEL, "medium_model", tier=Tier.T2) as span:
    result = await client.complete(prompt, budget=ctx.budget.remaining())
    span.tokens_in  = result.usage.prompt_tokens
    span.tokens_out = result.usage.completion_tokens
    span.usd        = price_of("medium_model", result.usage)
```

On exit the span records duration, appends itself to `ctx.spans`, and debits
`ctx.budget`. A raised exception sets `ok=False` and `error`, then re-raises.

## Cost accounting

Prices live in `config/models.yaml`. **No price appears in code**, ever — hardcoded prices
go stale and silently corrupt every number in the report.

```yaml
models:
  small_model:
    provider: …
    price_per_1m_input:  0.80
    price_per_1m_output: 2.40
    max_tokens: 4096
  medium_model:
    price_per_1m_input:  3.00
    price_per_1m_output: 15.00
  large_model:
    price_per_1m_input: 15.00
    price_per_1m_output: 75.00
  jev:
    price_per_1m_input:  0.042
    price_per_1m_output: 0.0      # output is free per TypeSafe's pricing

tools:
  web_search:  {price_per_call: 0.005}
  doc_search:  {price_per_call: 0.0}
  calculator:  {price_per_call: 0.0}
```

Fill these in from each provider's live pricing page at setup and record the date they were
read, in `config/models.yaml` as a comment. Stale prices invalidate the headline claim.

```python
def price_of(model: str, usage: Usage) -> float:
    m = MODELS[model]
    return (usage.prompt_tokens     / 1e6 * m.price_per_1m_input
          + usage.completion_tokens / 1e6 * m.price_per_1m_output)
```

Tools with no marginal price still get a span with `usd=0.0`. Their latency is the cost
that matters.

## Latency accounting

Three distinct numbers, often confused:

| Measure | Definition | Why |
|---|---|---|
| **Wall-clock** | ingest → response | What the user feels. The one the brief's targets refer to. |
| **Sum of spans** | Σ span durations | Exceeds wall-clock when nodes run in parallel |
| **Critical path** | longest DAG path | What wall-clock would be with perfect parallelism |

Report wall-clock against the brief's targets. Report critical path when diagnosing — a
large gap between critical path and wall-clock means the executor is serializing work it
could parallelize, which is the first place to look for a latency win.

Parallel tool prefetch ([03](03-routing-tiers-and-tools.md#the-honest-cost-of-this-choice))
is precisely an optimization of wall-clock against sum-of-spans, so distinguishing them is
how we show it worked.

## Budget enforcement

```python
class Budget(BaseModel):
    max_ms: float; max_usd: float; max_tokens: int; max_escalations: int
    spent_ms: float = 0.0; spent_usd: float = 0.0; spent_tokens: int = 0

    def remaining_ms(self)  -> float: return self.max_ms  - self.spent_ms
    def remaining_usd(self) -> float: return self.max_usd - self.spent_usd

    def allows(self, est: CostEstimate) -> bool:
        return (est.ms  <= self.remaining_ms()
            and est.usd <= self.remaining_usd())

    def debit(self, span: Span) -> None: ...
```

- Checked **before** a node runs, using that node's estimated cost (a static per-node
  estimate from config, refined with observed medians once we have data).
- Debited **after**, with actuals.
- Budget is **cumulative across escalations**, as set out in
  [03](03-routing-tiers-and-tools.md#budget-allocation) — escalation must never become an
  unbounded spend path.
- Exceeding the budget is a normal outcome (`status=budget_exhausted`), not an exception.

## The sink

One JSONL file per run. Line-oriented, append-only, trivially greppable, and directly
loadable by the benchmark reporter.

```
runs/2026-11-28T14-02-11Z/spans.jsonl
runs/2026-11-28T14-02-11Z/traces.jsonl
runs/2026-11-28T14-02-11Z/meta.json      # config snapshot, git sha, price-table date
```

`meta.json` snapshots the full resolved config and the git SHA. A run whose configuration
cannot be reconstructed is not a result we can defend when a judge asks what the thresholds
were.

Writes are buffered and flushed per request. A benchmark run of a few hundred requests
produces a file of a few MB — no database needed.

## Live metrics for the demo

Derived from spans, exposed at `GET /metrics`:

| Metric | Why it's on the dashboard |
|---|---|
| Tier distribution | Shows routing is actually happening, not defaulting to one tier |
| Escalation rate | Shows the safety net firing |
| p50 / p95 latency per tier | Against the brief's 120 / 600 / 2500 ms targets |
| Mean cost per request | The number the claim rests on |
| Cost vs. always-large baseline | The headline |
| Abstention rate | Honesty indicator |
| Cache hit rate | Explains T0 volume |
| Degraded-estimator rate | Did Jev time out during the demo? |

A judge watching a live demo should see the tier distribution shift as they type easy
versus hard questions. That single visual communicates the whole project faster than any
explanation, so it is worth the dashboard work.

## Instrumentation checklist

Before any benchmark number is quoted, verify:

- [ ] Every model call is inside a span
- [ ] Every tool call is inside a span
- [ ] The estimator call is inside a span (V2's network latency must be visible)
- [ ] Failed and retried calls emit spans
- [ ] Speculative work that was discarded still emits spans — we paid for it
- [ ] Prices in `models.yaml` were read from live pricing pages, with the date recorded
- [ ] `meta.json` captures the git SHA and the resolved config
- [ ] Wall-clock is measured at the API boundary, not summed from spans

The fifth item is the subtle one. Speculative parallel execution
([01](01-system-architecture.md)) deliberately throws work away; if those spans go
unrecorded, our cost numbers are understated and the claim is wrong.

## Runtime config keys (Agent 1, V1 runtime)

| File | Key | Meaning |
|---|---|---|
| runtime.yaml | `telemetry.spans_path` | JSONL file for spans, request-start records and traces (docs/14), under `paths.output_root` |
| runtime.yaml | `paths.data_root`, `paths.output_root` | read-only data root (SPROUT, router artifacts, run reports) and writable root; env `NEUROROUTE_DATA_ROOT` / `NEUROROUTE_OUTPUT_ROOT` |
| runtime.yaml | `retry.{max_retries,base_backoff_ms,max_backoff_ms}` | bounded jittered retry; one span per attempt |
| runtime.yaml | `openrouter.{base_url,api_key_env,dotenv_file,connect_timeout_ms}` | LIVE provider; key from the first set env var, else the same names in `.env` |
| runtime.yaml | `openrouter.usage_estimate_chars_per_token` | only when a reply has no token usage: tokens ≈ characters ÷ this (4), span `meta.usage_estimated=true` and a `usage_estimated` warning, so a call is never recorded as free (D-041) |
| runtime.yaml | `cassette.{dir,env_var}` | record/replay of HTTP calls (`NEUROROUTE_CASSETTE=record|replay|off`) |
| runtime.yaml | `replay.{sprout_dir,file_glob,match_strip_outer_whitespace}` | REPLAY answer source and prompt matching |
| runtime.yaml | `wiring.signal_extractor` | Agent 2's SignalExtractor (user decision 2026-12-05): runs on every request after ingest; output in `Trace.signals` and compact on the `signals` span (`risk_lexicon_hits`, `language`, `length_band`, `flags`, `template`); never used for routing. null = bare `signals` span |
| runtime.yaml | `replay.max_output_tokens` | REPLAY: stored output tokens counted for cost and ESTIMATED latency are capped here (2048, same as the bench baselines' `live.answer_max_tokens`, kept equal by a test); text unchanged; capped calls in span `meta.replay.tokens_capped` and `Response.replay_tokens_capped` |
| runtime.yaml | `replay.run_tools` | free local tools that still run in REPLAY (span `meta.replay_answer_ignores_tool=true`); others, e.g. web_search, are skipped |
| runtime.yaml | `estimator.run_id` | the router's source run; must equal router.json `source_run_id` |
| runtime.yaml | `estimator.router_dir` | neutral router artifact dir (training/export/export_router.py), under `paths.data_root`; env `NEUROROUTE_ROUTER_DIR` wins |
| runtime.yaml | `estimator.threads` | onnxruntime intra-op and LightGBM predict threads per routing call; changes latency only, never outputs |
| runtime.yaml | `estimator.{timeout_ms,warm_up}` | per-step timeout (encode, heads); load the encoder at boot |
| runtime.yaml | `wiring.*` | `pkg.module:factory` for each component, called as `factory(cfg, paths)`, plus `shared=SharedResources(text_encoder=...)` if the factory declares `shared`; null = not wired. Agent 2/3 factories live in `api/deps.py`; all slots are wired. Factories may also declare `t0` (the runtime's T0 probe adapter) |
| runtime.yaml | `wiring.prefetch_planner` | builds prefetch tool arguments (Agent 2); null = doc_search/web_search get the raw query, no other tool is prefetched |
| models.yaml | `roles.*.timeout_ms` | per-call timeout, always bounded by the request deadline |
| models.yaml | `roles.*.latency.{ttft_ms,output_tokens_per_s}` | REPLAY latency ESTIMATE `ttft_ms + tokens_out / output_tokens_per_s`. Single source of truth (user decision 2026-12-05) for the pipeline and the benchmark harness: small 110/260, medium 240/140, large 380/90, verifier 260/120, vision_verifier 300/130 |
| tiers.yaml | `request_deadline_ms` | hard wall-clock cap per request |
| tiers.yaml | `plan_estimate.{tokens_in,tokens_out,tool_ms}` | pre-flight per-node estimates for budget checks |
| tiers.yaml | `t0.templates`, `t0.cache.*`, `t0.normalise.*` | T0 greeting replies, answer-cache file (`{mode}` in the path) and key normalisation. Answers whose risk is in `planner.risk_to_t3` (or unknown) are never cached or served |

**One span per stage (merge, 2026-12-05).** A component that opens its own span (Agent 3's
ingestor, Agent 2's detectors, tools and signal extractor; `emits_span` for detectors and
tools) is the stage's only span: the orchestrator adds no wrapper and sets the span's DAG
edge through `Context.span_defaults` (e.g. `{"from": ["cache"]}`). A tool call is billed
once, on its own span.

**Estimator spans.** `embed` (the one query embedding, shared with risk / tool / tier;
meta.result `{encoder, dim, chars}`), then `risk`, `tool_predictor`, `tier_heads` in
parallel; all with `node: estimator`. `risk` / `tool_predictor` are the detectors' own
spans (matched terms, similarities, degraded reasons). The knob pair (a, b) is read from router.json
`two_step_targets` at boot.

**Span meta written by the runtime.** `node` (docs/14 graph id), `from` (predecessors,
critical path first), `mode` (`live`/`replay`), `latency_source` (`measured`/`estimated`;
estimated spans also carry `measured_ms`). Model spans add `role`, `retry`,
`finish_reason`, `provider_model`, `logprobs`, and in replay `replay.{sprout_key,
sprout_column, matched_exactly}`. Tool spans add `tool`, `phase` (`prefetch`/`reactive`),
`args_sha`, and in replay `skipped`. Verifier spans add `verifier_model`, and the replay
stand-in adds `stand_in`, `live_verifier_model`, `sprout_score`, `label`.

**Replay latency is ESTIMATED.** SPROUT stores no latency. Replayed model spans carry the
estimate as `duration_ms`; `Response.total_ms` = measured wall-clock + Σ(estimate −
measured) over estimated spans, and `Response/Trace.latency_estimated` is true. These
numbers are not measurements and must not be reported as results (D-012).
