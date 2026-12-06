# NeuroRoute Documentation

Challenge **SNH-AI-02**, SpectoV National Hackathon — AI track.

Read in this order. Each doc is self-contained but assumes the ones before it.

| # | Doc | What it answers |
|---|---|---|
| 00 | [Problem and Brief](00-problem-and-brief.md) | What the hackathon asks for, and what "winning" means numerically |
| 01 | [System Architecture](01-system-architecture.md) | The seven stages, the data flow, the repo layout |
| 02 | [Complexity Estimator](02-complexity-estimator.md) | V2 (Jev) and V1 (own trained heads) in depth |
| 03 | [Routing Tiers and Tools](03-routing-tiers-and-tools.md) | The four tiers; why tool calls replaced RAG |
| 04 | [Confidence and Escalation](04-confidence-and-escalation.md) | How we know we're wrong, and what we do about it |
| 05 | [Telemetry, Cost and Latency](05-telemetry-cost-latency.md) | Span model, cost accounting, budget enforcement |
| 06 | [Coding Patterns](06-coding-patterns.md) | The rules every module follows. Read before writing code. |
| 07 | [Version Plan](07-version-plan.md) | V0 to V3 (the plan was written with Jev before the trained router), with milestones and exit criteria |
| 08 | [Benchmark Plan](08-benchmark-plan.md) | The baselines, the metrics, the charts that prove the claim |
| 09 | [Data Contracts](09-data-contracts.md) | Every type that crosses a module boundary |
| 10 | [Decisions](10-decisions.md) | Decision log and open questions |
| 11 | [Repo Structure](11-repo-structure.md) | Production-grade layout, import rules, and what to build in which wave |
| 12 | [Dataset Plan](12-dataset-plan.md) | V1 training data: one dataset, where rows and labels come from |
| 13 | [Model Architecture](13-model-architecture.md) | V1 training: the architecture ladder, head types, calibration, what we report |
| 14 | [DAG UI](14-dag-ui.md) | Live animated DAG of the request pipeline and training runs; span format, config, weights |
| 15 | [Deployment](15-deployment.md) | One container (API + streams + built UI) on Google Cloud Run; staging, Secret Manager, live passcode and rate limit |

## Related

- [`../context.md`](../context.md) — one-page orientation for a new human or agent
- [`../CLAUDE.md`](../CLAUDE.md) — entry point for Claude Code sessions
- [`../.agents/`](../.agents/) — per-area working instructions for AI agents

## Status

Pre-code. These docs are the design. The Wave 1 directory skeleton from
[11](11-repo-structure.md#wave-1--now-unblocked-v0-m1--m9) exists; no modules are written
yet.

Last reviewed: 2026-11-29.
