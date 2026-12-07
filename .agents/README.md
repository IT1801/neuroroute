# .agents — area guides

One short guide per area of the code, for anyone (human or AI agent) about to change it.
Each says which folders belong to the area, the seams you must keep, the traps that look
like bugs but are decisions, and how to test a change.

Read [context.md](../context.md) and [docs/06-coding-patterns.md](../docs/06-coding-patterns.md)
first; these guides assume both.

| Working on | Guide |
|---|---|
| Orchestrator, executor, confidence, escalation, telemetry, core types, API | [core-pipeline.md](core-pipeline.md) |
| Risk / tool / tier estimation: V0 rules, V1 trained router, V2 Jev | [estimator.md](estimator.md) |
| Tools and model / Jev clients | [tools.md](tools.md) |
| Benchmark, datasets, scoring, reports | [benchmark.md](benchmark.md) |

Where a file goes: [docs/11-repo-structure.md](../docs/11-repo-structure.md).
Why something is the way it is: [docs/10-decisions.md](../docs/10-decisions.md).
