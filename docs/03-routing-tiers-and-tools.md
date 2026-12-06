# 03 — Routing Tiers and Tools

Stage 4 of the pipeline: turn a `ComplexityVerdict` into an `ExecutionPlan` DAG and a
`Budget`.

## The four tiers

| Tier | Name | Path | Latency budget | Brief's equivalent |
|---|---|---|---|---|
| **T0** | Reflex | cache hit, or template/tiny model | ≤ 40 ms | *(ours — below the brief's floor)* |
| **T1** | Direct | small model, no tools | ≤ 120 ms | Easy |
| **T2** | Tool-Augmented | medium model + tool calls | ≤ 600 ms | Moderate |
| **T3** | Deliberate | large model + tools + independent verifier | ≤ 2500 ms | High-risk |

The three latency targets from the brief are preserved exactly. T0 is an addition: in any
realistic traffic mix a meaningful share of requests are repeats or greetings, and
answering them without touching the estimator is both the cheapest win available and the
mitigation for V2's router latency (see
[02](02-complexity-estimator.md#costs-and-the-latency-problem)).

Tiers are defined in `neuroroute/config/tiers.yaml`, not in code. Changing a tier's node
graph or budget is a config edit.

## Why tool calls instead of RAG

The brief's middle tier reads "RAG + medium model." We implement it as "**tool calls** +
medium model." The reasoning:

**1. RAG is one tool, not a separate architecture.** A retrieval step is
`doc_search(query) → passages`. Once there is a general tool layer, RAG is an entry in the
catalogue. Keeping it as a distinct subsystem means maintaining two mechanisms that do the
same job — fetch external context and splice it into a prompt.

**2. The brief's seven decisions already demand a tool layer.** Decision 4 is "whether an
external tool should be called." We must build tool dispatch regardless. Building RAG *as
well* is strictly more work for strictly less generality.

**3. Retrieval doesn't cover the actual failure modes.** `"what's 15% of $240"` needs a
calculator; `"what time is it in Tokyo"` needs a clock; `"is this API up"` needs an HTTP
call. None of these are retrieval problems, and all of them are things the always-large
baseline gets wrong — which is where our quality win comes from.

**4. It deletes the heaviest piece of infrastructure.** No vector DB to run, no embedding
model to host, no chunking strategy to tune, no index to keep fresh. In a hackathon
timebox that is days of work removed from the critical path.

**5. Tool results are better confidence signals.** A tool either returned a value or
failed, verifiably. Retrieved passages give a similarity score that may be high while
being irrelevant. The grounding signal in
[04](04-confidence-and-escalation.md#signal-5--tool-grounding) is much stronger with tools.

### The honest cost of this choice

A tool-call round-trip normally costs an extra model turn: the model must emit a tool call,
wait, then be re-invoked with the result. Classic RAG retrieves *before* the single model
turn and so pays no second turn. On a 600 ms budget that difference is decisive.

**Mitigation — planner-declared prefetch.** Our estimator already predicts
`needs_tools: {doc_search: 0.79, calculator: 0.93}` *before* any model runs. So the planner
schedules those tools as DAG nodes that execute **in parallel, ahead of the model turn**,
and injects their results into the first prompt. The model gets tool output on turn one,
exactly as RAG would deliver passages — but through the general mechanism, and for any
tool, not just retrieval.

```
Reactive tool calling (what we avoid on the hot path):
  model turn 1 ──► emit tool_call ──► tool ──► model turn 2 ──► answer
  cost: 2 model turns + 1 tool

Planner-declared prefetch (T2 default):
  doc_search  ─┐
  calculator  ─┼──► model turn 1 (results in prompt) ──► answer
               ┘   (tools run concurrently)
  cost: 1 model turn + max(tool latencies)
```

Reactive tool calling stays available as a **fallback within T2**: if the model's answer
requests a tool the planner didn't prefetch, it gets one reactive round (`max_tool_rounds:
1`). T3 allows two. This caps the worst case while keeping the capability.

## Tier definitions in detail

### T0 — Reflex (≤ 40 ms)

**Entry:** exact or normalized cache hit, or the signal gate matches a template intent
(greeting, thanks, acknowledgement) above a strict threshold. **The estimator does not
run.**

```
request ──► cache probe ──► hit ──► response
                 │
                miss ──► template classifier ──► match ──► templated response
                                                   │
                                                  no match ──► continue to stage 3
```

**Nodes:** cache, or `tiny` model.
**Confidence:** cache hits are 1.0 by definition. Template matches use the classifier's
own probability and must clear a high bar (default 0.95) — a false T0 is a bad answer with
no safety net, since there is no verification at this tier.
**Escalation:** T0 → T1 if the template classifier is below threshold.

### T1 — Direct (≤ 120 ms)

**Entry:** `difficulty ∈ {trivial, simple}` **and** `risk ∈ {none, low}` **and** no tool
need above 0.5.

Both conditions are required. `difficulty=trivial, risk=high` does **not** land here — it
goes to T3. See the quadrant table in
[02](02-complexity-estimator.md#why-two-decisions-not-one).

**Nodes:** `small` model, single turn, no tools.
**Confidence:** logprob statistics + estimator prior.
**Escalation:** T1 → T2.

### T2 — Tool-Augmented (≤ 600 ms)

**Entry:** `difficulty = moderate`, or any tool need above 0.5, or `risk = medium`.

**Nodes:** prefetched tool nodes (parallel) → `medium` model → optional 1 reactive tool
round.
**Confidence:** logprobs + tool grounding + estimator prior.
**Escalation:** T2 → T3.

### T3 — Deliberate (≤ 2500 ms)

**Entry:** `difficulty ∈ {hard, expert}`, or `risk ∈ {high, critical}`, or escalated
from T2.

```
  prefetch tools ─┐
                  ├──► large model ──► draft ──┐
  (parallel)      ┘                            ├──► verifier (different family)
                                               │         │
                       self-consistency k=3 ───┘         ▼
                                                   agreement signal
                                                         │
                                                  ConfidenceReport
```

**Nodes:** tools → `large` model → `verifier` model, plus optional self-consistency
sampling (k=3) when `risk ∈ {high, critical}` and budget allows.
**Verifier must be a different model family than the generator** — a model reviewing its
own output agrees with itself, so same-family verification measures almost nothing. See
[01](01-system-architecture.md#model-nodes).
**Confidence:** all five signals fused.
**Escalation:** none — T3 is terminal. If confidence still fails here, the controller
**abstains** rather than returning a low-confidence answer at high risk.

## Tier selection

Deliberately a readable decision table, not a learned policy, in V2 and V1. Reasons: it is
auditable (we can explain every routing decision to a judge), it is debuggable, and the
learned-policy version (V3) needs logged reward data that only exists after this runs.

```python
def select_tier(v: ComplexityVerdict, s: Signals) -> Tier:
    # Risk dominates. A high-risk request is never cheap, however easy it looks.
    if v.risk.value in (Risk.HIGH, Risk.CRITICAL):
        return Tier.T3
    if v.difficulty.value in (Difficulty.HARD, Difficulty.EXPERT):
        return Tier.T3
    if v.needs_verification.value and v.needs_verification.confidence > 0.6:
        return Tier.T3

    if any(p > 0.5 for p in v.needs_tools.values()):
        return Tier.T2
    if v.difficulty.value is Difficulty.MODERATE or v.risk.value is Risk.MEDIUM:
        return Tier.T2

    # Low estimator confidence routes up, never down.
    if v.difficulty.confidence < 0.6:
        return Tier.T2

    return Tier.T1
```

Two invariants worth stating explicitly, because both are easy to break later:

- **Risk is checked before difficulty**, always.
- **Uncertainty routes upward.** When the estimator doesn't know, we spend more, not less.
  A confidently-wrong cheap answer is worse than a mildly wasteful expensive one.

T0 is chosen earlier, in the signal gate, before this function is reached.

## The tool catalogue

| Tool | Purpose | Typical latency | Why the big model needs it |
|---|---|---|---|
| `calculator` | Exact arithmetic, unit conversion | < 1 ms | LLMs are unreliable at multi-digit arithmetic |
| `clock` | Current date/time, timezone math | < 1 ms | No model knows the current time |
| `web_search` | Current external facts | 200–800 ms | Knowledge cutoff |
| `doc_search` | Project/corpus lookup — *this is where RAG lives* | 20–200 ms | Private data is not in any model |
| `http_get` | Fetch a known URL / API | 50–500 ms | Live state |
| `code_exec` | Sandboxed Python *(stretch)* | 100–500 ms | Verifiable computation |

Every tool implements one protocol:

```python
class Tool(Protocol):
    name: ClassVar[ToolName]
    cost_usd: ClassVar[float]
    timeout_ms: ClassVar[int]

    async def run(self, args: dict, ctx: Context) -> ToolResult: ...
```

`ToolResult` is always a typed success-or-failure, never an exception crossing the
boundary. A failed tool is data the model is told about, not a crashed request. Enablement
and timeouts live in `config/tools.yaml`.

**`doc_search` is where retrieval lives.** Backed by whatever is cheapest to stand up —
BM25 over a local corpus is entirely sufficient for the demo and needs no embedding
infrastructure. If a vector index later measures better on the benchmark, it slots in
behind the same tool interface with no change anywhere else in the system. That
substitutability is the point of making retrieval a tool.

## Budget allocation

The planner attaches a `Budget` to every plan:

```python
Budget(
    max_ms           = tier.latency_budget_ms,
    max_usd          = tier.cost_budget_usd,
    max_tokens       = tier.token_budget,
    max_escalations  = tier.max_escalations,       # T0:3  T1:2  T2:1  T3:0
    spent_ms = 0.0, spent_usd = 0.0, spent_tokens = 0,
)
```

Rules, enforced in `core/budget.py`:

- The budget is **passed explicitly** through the context, never read from a global.
- It is **cumulative across escalations.** A request that starts at T1 and escalates twice
  gets the *T3* budget total, not T1+T2+T3 summed. Escalation must not be a way to spend
  unbounded money.
- Every node checks remaining budget **before** executing and records actual spend after.
- Budget exhaustion is not an error. It returns the best draft so far with
  `status=budget_exhausted`, which is a legitimate outcome we report on.

## Worked routing examples

| Request | difficulty | risk | tools | Tier | Why |
|---|---|---|---|---|---|
| `"hey"` | — | — | — | T0 | Template match, estimator skipped |
| `"capital of France"` | trivial | none | — | T1 | Easy and harmless |
| `"what's 15% of $240"` | simple | none | calculator | T2 | Tool need overrides low difficulty |
| `"summarize our Q3 refund policy"` | moderate | low | doc_search | T2 | Private data |
| `"is 400mg ibuprofen safe with my BP meds"` | simple | **high** | web_search | T3 | **Risk dominates** — easy-looking, dangerous |
| `"does clause 7 waive our liability"` | hard | high | doc_search | T3 | Both axes high |
| `"write a limerick about routing"` | simple | none | — | T1 | Creative, zero risk |

Row 5 is the row to show a judge. A fixed small-model pipeline answers it cheaply and
possibly dangerously; a fixed large-model pipeline answers it expensively without current
drug-interaction data. NeuroRoute spends the most on it *and* gives it a tool *and*
verifies it — because risk, not apparent difficulty, drove the decision.

## Implementation: the V0 tool layer

> Added with the first tool code. Every number in `config/base/tools.yaml` was approved by
> the user on 2026-12-05. Merge: the executor's `Tool` is this protocol (re-exported from
> `pipeline/executor/base.py`); the model sees `schema["description"]` and
> `schema["parameters"]`. Prefetch arguments reach the executor through Agent 1's
> `PrefetchPlanner` protocol via `pipeline/planner/prefetch.py:ArgumentPrefetchPlanner`.
> A tool's cost is billed once (its own child span), not again on the executor span. Open questions are tracked as Q-A2-n in the build
> report until they get D-0NN entries.

**Code.** `providers/tools/base.py` holds the `Tool` protocol and `BaseTool`, the shared
`run()` wrapper. It validates arguments with a pydantic model per tool, opens one span
(`kind=tool`, `meta.node="tools"`, `meta.tool`, `meta.args_sha`) and applies the timeout,
which is `min(timeout_ms, time left before ctx.deadline)`. Every failure becomes
`ToolResult(ok=False, error=…)`: bad arguments, timeout, `ToolFailure`, or an unexpected
bug. `providers/tools/registry.py` builds the enabled tools from config, and
`registry.function_schemas()` returns provider-neutral function declarations
(`{name, description, parameters}`) for native function calling.

One change from the protocol above: `cost_usd` and `timeout_ms` are instance properties
read from config, not `ClassVar`s, because timeouts must come from config
([06](06-coding-patterns.md#rule-6--everything-external-is-async-with-an-explicit-timeout)).
The protocol also gains `prefetch_safe`.

| Tool | Implementation |
|---|---|
| `calculator` | A hand-written recursive-descent parser (`impls/_calc_parser.py`), with no `eval`, `exec` or `ast`. Supports `+ - * / ^ ( )`, percentages with phone-calculator rules (user decision: `240 + 10%` = 264, `240 - 10%` = 216, `15% of 240` = 36, a bare `15%` elsewhere = 0.15), `sqrt abs round floor ceil log(10) ln exp sin cos tan min max`, `pi e tau`, thousands separators and a leading currency symbol. Unit conversion is written `<expr> <unit> to|in|into|as <unit>`, and the unit table is config data. |
| `clock` | `now`, `convert`, `add`, `diff` over IANA timezones (stdlib `zoneinfo`). "Now" comes from `ctx.clock`, so tests and replays control it. With no timezone in the call, the request's `client_hints[timezone_hint_key]` is used, else UTC (user decision). |
| `doc_search` | BM25 (Okapi) over `docs/*.md`, split into passages at headings up to level 3. Headings inside code fences are ignored. Returns the file, the heading path (`A > B > C`), the score and the text. The index is built at boot. |
| `web_search` | `ddgs`, no key. Backends are tried in order (user decision): DuckDuckGo, then ddgs `auto` (multi-engine) if DuckDuckGo errors, is blocked or returns nothing. The value is `{backend, results, fallback_errors}`; the answering backend is also in span meta. All attempts share one timeout. If every backend fails, the result is `ok=False`. Record/replay (user decision): `ddgs` does not use httpx, so `CassetteWebBackend` wraps the backend. Calls are keyed by sha256(query, max_results, backend, region, safesearch) and stored under `cassette_dir`. A replay miss is `ok=False`, never a live call. |

**Prefetch.** `pipeline/planner/prefetch.py` exposes two functions.
`plan_prefetch(predictions, text, tools, cfg)` keeps a tool when it is predicted at
`≥ prefetch.min_probability`, is registered and `prefetch_safe`, and has an argument
builder. `prefetch(calls, tools, ctx)` runs all calls in one `asyncio.TaskGroup` and returns
one `ToolResult` per call, in order. Argument builders (user decision): `doc_search`/`web_search` use the request text as the
query. `calculator` uses the longest span matched by `prefetch.calculator_patterns`, and is
prefetched only when one is found. `clock` has no builder and is never prefetched; the
model can still call it through native function calling.

### `config/base/tools.yaml` keys

| Key | Meaning |
|---|---|
| `tools.<name>.enabled` | register the tool at boot |
| `tools.<name>.timeout_ms` | per-call timeout (bounded by the request deadline) |
| `tools.<name>.cost_usd` | marginal price per call, recorded on span and result |
| `tools.<name>.prefetch_safe` | the planner may run it before the model turn |
| `tools.calculator.max_expression_chars` | longer expressions are rejected |
| `tools.calculator.max_abs_exponent` | largest exponent magnitude allowed in `^` |
| `tools.calculator.max_abs_result` | largest magnitude of any intermediate or final value |
| `tools.calculator.significant_digits` | float results are rounded to this many significant digits |
| `tools.calculator.units.<dimension>.<symbol>` | `{factor, offset, aliases}`: `base = value * factor + offset` |
| `tools.clock.default_timezone` | timezone used when neither the call nor the client hint gives one |
| `tools.clock.timezone_hint_key` | `client_hints` key carrying the caller's timezone |
| `tools.doc_search.corpus_dir`, `corpus_glob` | the corpus (relative to the repo root) |
| `tools.doc_search.max_heading_level` | split passages at headings up to this level |
| `tools.doc_search.top_k` | passages returned |
| `tools.doc_search.bm25_k1`, `bm25_b` | BM25 parameters |
| `tools.doc_search.max_passage_chars` | passage text is truncated to this |
| `tools.web_search.max_results`, `snippet_max_chars` | result count and snippet length |
| `tools.web_search.backends` | ddgs backends, tried in order |
| `tools.web_search.region`, `safesearch` | passed to `ddgs` |
| `tools.web_search.cassette_dir` | record/replay store (mode from `NEUROROUTE_CASSETTE`) |
| `prefetch.min_probability` | prefetch threshold on `P(tool needed)` |
| `prefetch.calculator_patterns` | regexes for the arithmetic span used as calculator prefetch argument |
