# 11 — Repository Structure (production grade)

Supersedes the sketch in [01 — Architecture](01-system-architecture.md#repo-layout).

Read the [cut list](#what-to-build-now-vs-later) before creating anything. The full
structure is the target; a hackathon should build about a third of it.

## The five rules the layout encodes

Every directory decision below follows from one of these.

**1. Only `src/neuroroute/` ships.** `training/`, `bench/`, `tests/`, `scripts/` are
development assets. The production container must not contain torch, matplotlib, or the
benchmark datasets. This is why training and benchmarking sit *outside* the package rather
than inside it as submodules.

**2. `src/` layout, not a flat package.** With a flat layout, `import neuroroute` silently
resolves to the working directory, so tests pass against uninstalled source and then fail
in the container. `src/` forces an install and makes the packaged artifact exactly what CI
tested.

**3. Egress is quarantined.** Everything that makes a network call lives under
`providers/`. One place to add timeouts, retries, circuit breakers, cassette recording and
cost accounting — rather than those concerns scattered across the pipeline.

**4. The pipeline's seven stages are one directory each, named after the brief.** A judge
reading the brief can find each stage. Also prevents the orchestration loop from leaking
into the stages.

**5. Config is layered data, secrets are never config.** `config/base/` holds defaults,
`config/environments/` overlays per environment, environment variables override both, and
credentials come from the environment or a secret manager — never from a YAML file in the
repo.

---

## The tree

```
neuroRoute/
│
├── src/neuroroute/                  ── THE ONLY THING THAT SHIPS ──
│   ├── __init__.py                  version, public exports
│   ├── __main__.py                  python -m neuroroute
│   ├── settings.py                  layered config → validated pydantic
│   ├── flags.py                     estimator rollout, shadow mode
│   │
│   ├── api/
│   │   ├── app.py                   create_app() factory
│   │   ├── deps.py                  dependency injection wiring
│   │   ├── health.py                /healthz /readyz /metrics
│   │   ├── middleware/
│   │   │   ├── request_id.py        correlation id in, trace id out
│   │   │   ├── auth.py              API key / JWT
│   │   │   ├── ratelimit.py         per-caller request + spend quota
│   │   │   ├── body_limits.py       max payload, max attachment
│   │   │   └── errors.py            exception → RFC 7807 problem+json
│   │   └── v1/
│   │       ├── routes_route.py      POST /v1/route
│   │       ├── routes_trace.py      GET  /v1/traces/{id}
│   │       ├── routes_admin.py      config reload, flag flip
│   │       └── schemas.py           HTTP DTOs — distinct from core contracts
│   │
│   ├── core/
│   │   ├── contracts/               every type from doc 09, one file per stage
│   │   │   ├── enums.py             Tier, Risk, Difficulty, Domain, Status …
│   │   │   ├── graded.py            Graded[T]
│   │   │   ├── request.py           Request, Attachment
│   │   │   ├── signals.py           Signals
│   │   │   ├── verdict.py           ComplexityVerdict
│   │   │   ├── plan.py              ExecutionPlan, PlanNode, Budget
│   │   │   ├── draft.py             Draft, ToolResult, LogprobStats
│   │   │   ├── confidence.py        ConfidenceReport, SignalValue
│   │   │   ├── decision.py          Decision, Attempt
│   │   │   └── trace.py             Trace, Response, Span
│   │   ├── context.py               Context, .span(), .child()
│   │   ├── budget.py                accounting + enforcement
│   │   ├── errors.py                error taxonomy
│   │   ├── clock.py                 injectable time
│   │   ├── ids.py                   ULID generation
│   │   ├── registry.py              name → impl
│   │   └── resilience/
│   │       ├── retry.py             bounded, jittered, span-per-attempt
│   │       ├── breaker.py           per-provider circuit breaker
│   │       └── limiter.py           outbound concurrency + token bucket
│   │
│   ├── pipeline/                    ── THE SEVEN STAGES ──
│   │   ├── orchestrator.py          the only place the escalation loop lives
│   │   ├── ingest/
│   │   │   ├── normalize.py
│   │   │   └── modality/            vision.py, audio.py
│   │   ├── signals/
│   │   │   ├── extract.py
│   │   │   ├── lexicon.py
│   │   │   └── cache.py             T0 probe
│   │   ├── estimator/
│   │   │   ├── base.py              ComplexityEstimator protocol
│   │   │   ├── heuristic.py         V0
│   │   │   ├── jev.py               V1
│   │   │   ├── trained.py           V2
│   │   │   ├── shadow.py            run two, serve one, log both
│   │   │   └── calibration.py
│   │   ├── planner/
│   │   │   ├── tiers.py             tier selection table
│   │   │   ├── planner.py
│   │   │   └── prefetch.py          planner-declared tool prefetch
│   │   ├── executor/
│   │   │   ├── runner.py            async DAG runner
│   │   │   ├── speculative.py       parallel optimistic path
│   │   │   └── nodes/               model.py, tool.py, verifier.py, consistency.py
│   │   ├── confidence/
│   │   │   ├── scorer.py            fusion
│   │   │   ├── fusion/              weighted.py, learned.py
│   │   │   └── signals/             prior.py, logprobs.py, self_report.py,
│   │   │                            verifier.py, grounding.py, consistency.py
│   │   └── escalation/
│   │       ├── controller.py
│   │       └── policy.py            thresholds, diminishing-returns rule
│   │
│   ├── providers/                   ── ALL EGRESS ──
│   │   ├── models/
│   │   │   ├── base.py              ModelClient protocol
│   │   │   ├── fake.py              for tests, and for building before Q-001
│   │   │   └── {provider}.py        one per provider
│   │   ├── tools/
│   │   │   ├── base.py              Tool protocol
│   │   │   ├── registry.py
│   │   │   └── impls/               calculator, clock, doc_search,
│   │   │                            web_search, http_get, code_exec
│   │   └── cassette/
│   │       ├── transport.py         httpx middleware
│   │       └── store.py             record / replay
│   │
│   ├── storage/
│   │   ├── base.py                  TraceStore, SpanSink protocols
│   │   ├── local_jsonl.py           dev + bench
│   │   ├── object_store.py          S3/GCS for production traces
│   │   └── sql/                     optional: models.py, repo.py, migrations/
│   │
│   ├── telemetry/
│   │   ├── spans.py
│   │   ├── cost.py                  price table lookup
│   │   ├── metrics.py               Prometheus counters/histograms
│   │   ├── logging.py               structlog JSONL
│   │   ├── otel.py                  OpenTelemetry export
│   │   └── redaction.py             PII scrub before persist
│   │
│   └── artifacts/
│       ├── loader.py                load pinned V2 head versions
│       └── manifest.py              artifact version resolution
│
├── config/                          ── LAYERED, NO SECRETS ──
│   ├── base/
│   │   ├── tiers.yaml               tier → node graph, budgets
│   │   ├── models.yaml              names, families, prices, limits
│   │   ├── tools.yaml               enablement, timeouts, prefetch-safe flags
│   │   ├── thresholds.yaml          confidence thresholds per risk level
│   │   ├── fusion.yaml              signal weights
│   │   ├── jev_questions.yaml       V1 criteria strings
│   │   └── lexicon.yaml             risk keyword lists per domain
│   └── environments/
│       ├── dev.yaml   staging.yaml   prod.yaml   bench.yaml
│
├── artifacts/                       trained V2 heads — binaries gitignored,
│   ├── manifest.json                manifest committed
│   └── heads/
│
├── training/                        ── NOT SHIPPED ──
│   ├── prepare.py                   traces → dataset
│   ├── label_outcomes.py            tier replay → oracle labels (also baseline B3)
│   ├── synthesize.py                fill low-difficulty/high-risk quadrant
│   ├── train_heads.py
│   ├── calibrate.py                 temperature / isotonic + ECE
│   ├── evaluate.py
│   ├── export.py                    → artifacts/ + manifest entry
│   └── configs/                     training hyperparameters
│
├── bench/                           ── NOT SHIPPED ──
│   ├── run.py                       harness entry point
│   ├── report.py                    tables
│   ├── charts.py                    the five charts
│   ├── judge.py                     LLM judge, frozen prompt
│   ├── baselines/                   b0_always_large … b3_oracle
│   ├── scoring/                     exact.py, contains.py, rubric.py
│   ├── stats.py                     bootstrap CIs
│   └── datasets/
│       ├── splits/                  train/ calibration/ eval/
│       ├── subsets/                 multimodal/ adversarial/
│       └── corpus/                  doc_search corpus
│
├── tests/
│   ├── conftest.py
│   ├── fixtures/
│   ├── unit/                        pure logic, no I/O
│   ├── contract/                    protocol conformance, incl. estimator swap suite
│   ├── golden/                      full pipeline against cassettes
│   ├── integration/                 real API, nightly only
│   └── load/                        latency under concurrency
│
├── cassettes/                       recorded external calls
├── runs/                            benchmark output (gitignored)
│
├── deploy/
│   ├── Dockerfile                   multi-stage, runtime extras only
│   ├── Dockerfile.train             includes torch
│   ├── docker-compose.yaml          local stack
│   ├── k8s/                         deployment, service, hpa, configmap
│   └── observability/               prometheus rules, grafana dashboards
│
├── scripts/
│   ├── probe_jev_latency.py         V1-M0 — the gate
│   ├── seed_corpus.py
│   ├── replay_trace.py              re-run one trace for debugging
│   └── check_prices.py              warn when models.yaml is stale
│
├── .github/
│   ├── workflows/
│   │   ├── ci.yaml                  lint, types, unit, contract, golden
│   │   ├── eval.yaml                nightly benchmark regression gate
│   │   └── release.yaml
│   ├── CODEOWNERS
│   └── pull_request_template.md
│
├── docs/                            00 … 11
├── .agents/
│
├── pyproject.toml                   deps + extras: dev, train, bench
├── Makefile                         the commands anyone needs
├── .env.example                     names only, never values
├── .gitignore
├── .dockerignore
├── .pre-commit-config.yaml
├── CLAUDE.md
├── context.md
└── README.md
```

---

## Why each non-obvious choice

### `api/v1/schemas.py` is separate from `core/contracts/`

HTTP DTOs and internal contracts drift apart. Internal `Request` carries `token_count` and
a cache key; the HTTP body should not. Coupling them means a wire-format change forces a
pipeline change, and an internal refactor breaks clients.

### `pipeline/orchestrator.py` holds the loop, alone

The escalation loop is the only cycle in the system. If it lives inside the escalation
controller, the controller needs to know how to re-plan and re-execute, and the stages
become mutually recursive. One orchestrator calls stages in order and owns the retry loop;
stages stay independently testable.

### `estimator/shadow.py` — the production answer to the V1/V2 swap

`ShadowEstimator` wraps two estimators: serves one verdict, runs both, logs the pair. Flip
`flags.estimator_primary` to promote the challenger.

This is how V2 actually gets deployed safely, and it generates the V1-vs-V2 comparison data
([02](02-complexity-estimator.md#v1-vs-v2--the-comparison-the-report-needs)) from real
traffic rather than a separate experiment. In a hackathon it is also the cheapest way to
collect distillation labels while V1 serves.

### `telemetry/redaction.py` — a real gap in the current design

Traces store full request text, and the same traces are V2's training data. In production
that means user prompts land in object storage and then in a model's training set.

Needed:

- redaction before persist (emails, phone numbers, card numbers, national IDs)
- a `pii_safe` flag on `Trace`, and a retention policy per store
- `bench/` and `training/` read only redacted traces

Hackathon-scope version: synthetic benchmark data only, no real user input, and say so
explicitly. But the module belongs in the tree because the moment anyone demos it with real
input, this becomes live.

### `api/middleware/ratelimit.py` carries a **spend** quota, not just a request quota

Specific to this system: an adversary who learns the risk lexicon can craft inputs that
always route to T3. Every request then costs the maximum — a denial-of-wallet attack
against our own cost claim. Rate limiting by request count does not stop it; the limiter
must track dollars per caller per window.

Worth a sentence in the submission: a cost-adaptive router has a cost-based attack surface
that a fixed pipeline does not.

### `artifacts/` with a committed manifest and gitignored binaries

V2's trained heads are versioned binary artifacts. Production must load a *pinned* version,
not "whatever is on disk," or a rollback becomes impossible and a trace cannot be
attributed to the model that produced it. `manifest.json` records version, training run id,
dataset split hash, and ECE per head.

### `providers/models/fake.py` is production code, not a test fixture

It lets `pipeline/` be built and tested completely before Q-001 resolves, and it backs the
contract suite. It ships because `tests/` does not.

### `scripts/check_prices.py`

`models.yaml` prices go stale and silently corrupt the headline claim. A script that warns
when the recorded read-date is older than N days is five minutes of work and protects the
one number the whole project rests on.

---

## What to build now vs later

Most of this tree is wrong for a hackathon. Build in three waves.

### Wave 1 — now, unblocked (V0-M1 … M9)

```
src/neuroroute/{core,pipeline,providers,telemetry}/
config/base/
tests/{unit,contract,golden}/
bench/
cassettes/
pyproject.toml  Makefile  .gitignore  .env.example
.github/workflows/ci.yaml
scripts/probe_jev_latency.py
```

Within that: `core/contracts/`, `core/context.py`, `core/budget.py`,
`telemetry/{spans,cost,logging}.py`, `providers/models/fake.py`,
`providers/cassette/`, and the seven stage directories. Flat files inside each stage —
don't create `confidence/fusion/` as a package for one weighted implementation.

### Wave 2 — when the thing works (V1/V2)

```
pipeline/estimator/{jev,trained,shadow}.py
training/
artifacts/
config/environments/
flags.py
telemetry/metrics.py
api/middleware/
deploy/{Dockerfile,docker-compose.yaml}
.github/workflows/eval.yaml
```

### Wave 3 — only if this becomes a real service

```
storage/{object_store,sql}/
core/resilience/
telemetry/{otel,redaction}.py
api/v1/routes_admin.py
deploy/k8s/
tests/{integration,load}/
```

### Explicitly not worth it for a hackathon

| Skip | Why |
|---|---|
| Postgres / migrations | JSONL + object storage covers every need at this scale |
| Kubernetes manifests | A container and a compose file demo fine |
| Auth middleware | Unless the demo is publicly reachable |
| OpenTelemetry export | The JSONL sink already answers every question we ask |
| `api/v1/` versioning | One client, which is our own demo |

**The one Wave 3 item to pull forward:** the **spend quota** in the rate limiter, *if* the
demo is publicly reachable. A hostile visitor routing everything to T3 is both a real bill
and a live demonstration that we did not think about it.

---

## Import rules

Enforced by review, and by `ruff`'s banned-import rules where possible.

| Layer | May import |
|---|---|
| `core/` | nothing from `neuroroute` except `core/` |
| `providers/` | `core/` |
| `pipeline/` | `core/`, `providers/` **base modules only** |
| `telemetry/`, `storage/` | `core/` |
| `api/` | everything |
| `training/`, `bench/` | the installed package, as an external consumer |

Two hard prohibitions, both from
[06](06-coding-patterns.md#rule-1--protocols-at-every-seam):

- **`pipeline/` never imports a concrete provider.** `planner/` imports
  `providers.models.base.ModelClient`, never `providers.models.openai`. Concrete wiring
  happens in `api/deps.py` and nowhere else.
- **`core/` imports nothing from the rest of the package.** If `core/` needs something from
  `pipeline/`, the dependency is backwards.

`training/` and `bench/` importing the package as an external consumer is deliberate: it
means the package's public API is exercised by two real clients, so a breaking change shows
up immediately.
