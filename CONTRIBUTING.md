# Contributing to NeuroRoute

Start with [context.md](context.md) (one page), then this file. Before writing code, read
[docs/06-coding-patterns.md](docs/06-coding-patterns.md); the rules there are enforced
in review and partly by lint.

## Set up (once)

Needs [uv](https://docs.astral.sh/uv/getting-started/installation/) and Node 20 (for the
UI). uv installs the right Python (3.13, from `.python-version`) by itself.

```bash
make install                        # uv sync (dev tools + bench extra) + pre-commit hooks
cp .env.example .env                # fill in keys only if you need live mode
make check                          # lint + types + tests: should pass on a clean checkout
```

Everything runs inside the project's `.venv` through `uv run` (`uv run pytest`,
`uv run python -m bench.runners.run ...`); nothing needs activating. Extras:
`uv sync --extra train` (router training), `--extra media` (audio/video), or
`make sync-all` for all of them.

Run it: `make serve` (API on :8000) and `make ui` (UI on http://localhost:5199). Replay
mode needs no keys. It also needs the router artifact (`artifacts/heads/neutral/`) and the
SPROUT cache (`training/cache/`), which are not in git; ask a maintainer for them or
rebuild them with `training/`.

## Where does my code go?

| You are changing | Folder | Area guide |
|---|---|---|
| A type that crosses stages | `src/neuroroute/core/contracts/` | [core-pipeline](.agents/core-pipeline.md) |
| The request loop, a pipeline stage | `src/neuroroute/pipeline/<stage>/` | [core-pipeline](.agents/core-pipeline.md) |
| How risk, tools or tier are estimated | `src/neuroroute/pipeline/estimator/`, `planner/` | [estimator](.agents/estimator.md) |
| A tool, a model client, the Jev client | `src/neuroroute/providers/` | [tools](.agents/tools.md) |
| Wiring (which concrete class is used) | `src/neuroroute/api/deps.py`, `runtime.py` | [core-pipeline](.agents/core-pipeline.md) |
| HTTP API | `src/neuroroute/api/app.py` | [core-pipeline](.agents/core-pipeline.md) |
| A threshold, price, timeout, model id | `config/base/*.yaml` (never code) | the YAML's header comment |
| Router training data / features / models | `training/data/`, `features/`, `models/`, `export/` | [estimator](.agents/estimator.md) |
| Benchmark | `bench/core/`, `runners/`, `reporting/` | [benchmark](.agents/benchmark.md) |
| The UI | `ui/src/` | [docs/14](docs/14-dag-ui.md) |
| Container, Cloud Run | `deploy/`, `scripts/` | [docs/15](docs/15-deployment.md) |

Full tree and import rules: [docs/11-repo-structure.md](docs/11-repo-structure.md).

## Rules that are not negotiable

| Rule | Why |
|---|---|
| Protocols at every seam; concretes are wired only in `api/deps.py` / `runtime.py` | Estimators (V0 / V1 / V2) swap without touching the pipeline |
| Typed pydantic objects cross boundaries, never dicts | Contracts stay checkable |
| No magic numbers: config lives in `config/base/*.yaml` | Tuning happens against the benchmark |
| State on `Context`; no globals or singletons | Requests run concurrently |
| Every external call has a span **and** a timeout | Untracked calls are holes in cost/latency numbers |
| Typed errors; never `except Exception: pass` | `core/errors.py` taxonomy |
| Tool failures return `ToolResult(ok=False)` | The model must be told the tool failed |
| Structured (JSONL) logging only | The benchmark and training read the logs |
| Secrets only in `.env` or Secret Manager | Pre-commit runs gitleaks |

Some behaviour looks like a bug and is a decision (risk before difficulty, uncertainty
routes up, unverified answers returned with an alert, ...). Check
[CLAUDE.md § Design invariants](CLAUDE.md#design-invariants--dont-fix-these) and
[docs/10](docs/10-decisions.md) before "fixing" one.

## Recipes

- **New config key:** YAML in `config/base/` → pydantic field in `core/config.py` →
  document it in the matching `docs/0x` file.
- **New tool or model:** follow [.agents/tools.md](.agents/tools.md#recipes).
- **New design choice:** append a `D-0NN` entry to [docs/10](docs/10-decisions.md). Never
  rewrite an old entry; amend it with a new one.
- **New dependency:** `uv add <pkg>` (runtime), `uv add --dev <pkg>` (tools),
  `uv add --optional bench|train|media <pkg>` (extras). This updates `pyproject.toml` and
  `uv.lock`; commit both. The serving image installs only the base and `media`, exactly
  as locked. Never `pip install` into the project: it bypasses the lock.

## Checks

| Command | When |
|---|---|
| `make check` | Before every commit (lint, format check, mypy strict, unit + contract tests) |
| `make test-all` | Before a PR touching the pipeline (adds golden cassette replays) |
| `make fmt` | Auto-fix formatting and lint |
| `uv run pre-commit run --all-files` | After changing hooks |
| `make lock` | After editing dependencies in `pyproject.toml` by hand |

Tests never call paid APIs: use the fakes in `tests/pipeline_fakes.py` or cassettes
(`NEUROROUTE_CASSETTE=replay`). Benchmarks and evaluations that spend money need the
project owner's approval and a `--max-usd` cap.

## Commits and pull requests

- Branch from `main`; one topic per PR.
- Commit messages: imperative summary line, decision id when there is one
  (`Stricter Jev verifier cutoff (D-038)`).
- CI runs lint, types, tests, the UI build, secret and dependency scans, and builds and
  scans the Docker image on every PR; HIGH/CRITICAL findings with a fix block the merge
  (docs/15 § CI/CD). Merging to `main` deploys to Cloud Run (skipped when only Markdown
  changed).
- Dependabot opens weekly update PRs; review them like any other change.
- Results go in as measured, with confidence intervals; a bad run is reported, not
  re-run until it looks good ([docs/08](docs/08-benchmark-plan.md#interpreting-bad-results)).
