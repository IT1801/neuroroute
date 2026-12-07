# 09 — Data Contracts

Every type that crosses a module boundary. These are the interfaces the stages agree on;
changing one is a cross-team change.

All models are pydantic v2, `model_config = ConfigDict(frozen=True)` unless mutation is
required (`Budget`, `Span`, `Context`).

## Enums

```python
class Tier(IntEnum):
    T0 = 0; T1 = 1; T2 = 2; T3 = 3     # IntEnum so `tier < Tier.T3` works

class Difficulty(StrEnum):
    TRIVIAL = "trivial"; SIMPLE = "simple"; MODERATE = "moderate"
    HARD = "hard"; EXPERT = "expert"

class Risk(StrEnum):
    NONE = "none"; LOW = "low"; MEDIUM = "medium"
    HIGH = "high"; CRITICAL = "critical"

class Domain(StrEnum):
    GENERAL = "general"; CODE = "code"; MATH = "math"
    LEGAL = "legal"; MEDICAL = "medical"; FINANCE = "finance"; OTHER = "other"

class Modality(StrEnum):
    TEXT = "text"; IMAGE = "image"; AUDIO = "audio"

class ToolName(StrEnum):
    CALCULATOR = "calculator"; CLOCK = "clock"; WEB_SEARCH = "web_search"
    DOC_SEARCH = "doc_search"; HTTP_GET = "http_get"; CODE_EXEC = "code_exec"

class SpanKind(StrEnum):
    INGEST = "ingest"; SIGNALS = "signals"; ESTIMATOR = "estimator"
    PLANNER = "planner"; MODEL = "model"; TOOL = "tool"
    VERIFIER = "verifier"; CONFIDENCE = "confidence"

class Status(StrEnum):
    OK = "ok"
    LOW_CONFIDENCE = "low_confidence"        # abstained
    UNVERIFIED = "unverified"                # FAIL at the top tier, answer returned flagged (D-032)
    BUDGET_EXHAUSTED = "budget_exhausted"
    ESCALATION_LIMIT = "escalation_limit"
    NO_IMPROVEMENT = "no_improvement"
    ERROR = "error"
```

`Tier` is an `IntEnum` deliberately — the escalation controller compares tiers ordinally
(`if tier < Tier.T3`).

## Graded values

```python
T = TypeVar("T")

class Graded(BaseModel, Generic[T]):
    value: T
    confidence: float = Field(ge=0.0, le=1.0)
```

**Every estimator output is `Graded`.** No bare labels anywhere. The planner routes on
confidence-weighted verdicts and the confidence check consumes the estimator's uncertainty
as a signal, so a label without its confidence is unusable
([02](02-complexity-estimator.md#what-it-must-output)).

## Stage 1 — Request

```python
class Attachment(BaseModel):
    modality: Modality
    uri: str | None = None
    data_b64: str | None = None
    mime: str

class Request(BaseModel):
    id: str                                   # "r_" + ULID
    text: str
    attachments: list[Attachment] = []
    modality: frozenset[Modality] = frozenset({Modality.TEXT})
    received_at: float
    client_hints: dict[str, str] = {}         # optional caller overrides, e.g. max_tier
    token_count: int
```

`client_hints` lets the demo force a tier (`{"force_tier": "T3"}`) for side-by-side
comparison. Hints are advisory and **never** lower the tier below what risk demands —
otherwise the hint becomes a safety bypass.

## Stage 2 — Signals

Cheap local features. Also concatenated onto the V1 encoder embedding before the heads
([02](02-complexity-estimator.md#v1a--shared-frozen-encoder-one-head-per-signal--recommended)).

```python
class Signals(BaseModel):
    token_count: int
    char_count: int
    length_band: Literal["tiny", "short", "medium", "long"]
    language: str                      # ISO 639-1

    has_question_mark: bool
    has_arithmetic: bool               # digits + operators
    has_temporal_reference: bool       # "today", "Q3", "latest", "now"
    has_code_markers: bool             # backticks, keywords, brackets
    has_url: bool
    imperative_count: int

    risk_lexicon_hits: dict[Domain, int]   # domain → keyword hit count
    risk_lexicon_terms: list[str]          # which terms — for the trace

    cache_key: str
    cache_hit: bool
    template_match: Graded[str] | None     # T0 gate

    extraction_ms: float
```

`risk_lexicon_terms` exists for explainability: when the system routes to T3, the trace can
say *why* ("matched 'ibuprofen', 'BP meds' in medical lexicon"). That is what makes a
routing decision defensible to a judge.

## Stage 3 — ComplexityVerdict

```python
class ComplexityVerdict(BaseModel):
    difficulty: Graded[Difficulty]
    risk:       Graded[Risk]
    domain:     Graded[Domain]

    needs_tools: dict[ToolName, float]      # tool → P(needed), only entries > 0.1
    needs_vision:       Graded[bool]
    needs_audio:        Graded[bool]
    needs_verification: Graded[bool]

    estimator:  str                          # "heuristic-v0" | "jev-v1" | "trained-v2a"
    latency_ms: float
    degraded:   bool = False
    raw:        dict = {}                    # provider response, for debugging
```

**Contract:** `estimate()` never raises. Provider failure returns a V0 heuristic verdict
with `degraded=True`. Callers may assume a verdict always arrives, and must check
`degraded` before trusting the confidences
([06](06-coding-patterns.md#rule-12--docstrings-state-contracts-not-restatements)).

## Stage 4 — ExecutionPlan and Budget

```python
class PlanNode(BaseModel):
    id: str
    kind: SpanKind
    name: str                                # model or tool name
    depends_on: list[str] = []               # node ids
    args: dict = {}
    timeout_ms: int
    est_usd: float                           # for pre-flight budget checks
    est_ms: float
    optional: bool = False                   # failure does not fail the plan

class ExecutionPlan(BaseModel):
    tier: Tier
    nodes: list[PlanNode]
    output_node: str
    verifier_node: str | None = None
    self_consistency_k: int = 1
    rationale: str                           # human-readable, goes in the trace

class Budget(BaseModel):
    model_config = ConfigDict(frozen=False)

    max_ms: float; max_usd: float; max_tokens: int; max_escalations: int
    spent_ms: float = 0.0; spent_usd: float = 0.0; spent_tokens: int = 0

    def remaining_ms(self) -> float: ...
    def remaining_usd(self) -> float: ...
    def allows(self, est: CostEstimate) -> bool: ...
    def debit(self, span: Span) -> None: ...
```

**Plan invariants**, asserted at construction:

- The node graph is a DAG (no cycles)
- `output_node` and `verifier_node` exist in `nodes`
- Σ `est_usd` ≤ `budget.max_usd` and critical-path `est_ms` ≤ `budget.max_ms`
- Nodes with no `depends_on` are the parallel prefetch set

`rationale` is a plain-English explanation of the routing decision. It costs nothing to
produce and it is what makes the demo convincing.

## Stage 5 — Draft, ToolResult, Span

```python
class ToolResult(BaseModel):
    tool: ToolName
    ok: bool
    value: Any = None
    error: str | None = None
    latency_ms: float
    usd: float = 0.0
```

A failed tool is **never** an exception past the node boundary — the model is told the tool
failed and the request continues
([06](06-coding-patterns.md#rule-5--errors-are-typed-and-never-silent)).

```python
class Draft(BaseModel):
    text: str
    tier: Tier
    attempt: int
    model: str
    self_reported_confidence: float | None = None
    logprob_stats: LogprobStats | None = None
    tool_results: list[ToolResult] = []
    samples: list[str] = []                  # self-consistency, k>1
    finish_reason: str

class LogprobStats(BaseModel):
    mean: float; min: float; entropy_mean: float; n_tokens: int
    available: bool = True                   # false if provider omits logprobs
```

`available=False` matters: the fusion must renormalize over present signals, not treat a
missing logprob as zero confidence.

`Span` is defined in [05 — Telemetry](05-telemetry-cost-latency.md#the-span-model).

## Stage 6 — ConfidenceReport

```python
class SignalValue(BaseModel):
    value: float = Field(ge=0.0, le=1.0)
    available: bool = True
    detail: str | None = None

class ConfidenceReport(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    signals: dict[str, SignalValue]
    threshold: float
    passed: bool
    hard_fails: list[str] = []
    reason: str
    scoring_ms: float
```

## Stage 7 — Decision and Response

```python
class Decision(BaseModel):
    action: Literal["terminate", "escalate", "abstain"]
    status: Status | None = None
    next_tier: Tier | None = None
    reason: str

class Attempt(BaseModel):
    tier: Tier
    plan_rationale: str
    draft: Draft
    confidence: ConfidenceReport
    decision: Decision
    span_ids: list[str]

class Response(BaseModel):
    request_id: str
    text: str
    status: Status
    confidence: float
    tier_path: list[Tier]
    total_ms: float
    total_usd: float
    total_tokens: int
    escalations: int
    degraded: bool
    trace_id: str
    # D-034: user-facing warning when the returned answer's final verifier check did not
    # pass (status unverified / low_confidence). None for verified answers and T0 replies.
    # Text from tiers.yaml `alerts`; includes the verifier's one-line reason.
    alert: str | None
    # D-036: v1 = our router + LLM verifier, v2 = Jev routes and verifies (also on Trace).
    version: Literal["v1", "v2"] = "v1"

class Trace(BaseModel):
    request_id: str
    request: Request
    signals: Signals
    verdict: ComplexityVerdict
    attempts: list[Attempt]
    response: Response
    spans: list[Span]
    config_sha: str
    git_sha: str
```

`Trace` is the full replayable record. It serializes to one JSONL line and is the training
input for V1 and for the learned confidence fuser — which is why it carries the config and
git SHAs. A trace we cannot attribute to a configuration is not training data we can trust.

## Protocols

```python
class ComplexityEstimator(Protocol):
    name: ClassVar[str]
    async def estimate(self, req: Request, sig: Signals, ctx: Context) -> ComplexityVerdict: ...

class ModelClient(Protocol):
    name: ClassVar[str]
    async def complete(self, prompt: Prompt, ctx: Context, **kw) -> Completion: ...

class Tool(Protocol):
    name: ClassVar[ToolName]
    cost_usd: ClassVar[float]
    timeout_ms: ClassVar[int]
    schema: ClassVar[dict]                   # JSON schema for the model's tool-call form
    async def run(self, args: dict, ctx: Context) -> ToolResult: ...

class ConfidenceSignal(Protocol):
    name: ClassVar[str]
    tiers: ClassVar[frozenset[Tier]]         # which tiers it applies to
    async def score(self, draft: Draft, verdict: ComplexityVerdict, ctx: Context) -> SignalValue: ...

class TelemetrySink(Protocol):
    async def write_span(self, span: Span) -> None: ...
    async def write_trace(self, trace: Trace) -> None: ...
```

Each protocol has a contract test suite in `tests/contract/`. Every implementation must
pass its suite — that is the mechanism that actually guarantees V0, V2 and V1 estimators
are interchangeable, rather than just claiming they are.

## Versioning these contracts

Pre-code, so change them freely now. Once V0-M9 produces benchmark results, a change to
`ComplexityVerdict`, `Span` or `Trace` invalidates stored traces and training data. From
that point:

- Add fields with defaults; don't remove or retype
- Bump `TRACE_SCHEMA_VERSION` and write it into `meta.json`
- `training/prepare.py` must handle every schema version it may encounter
