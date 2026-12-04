# 14 — DAG UI

A live, animated view of NeuroRoute as a directed graph. Each node is a stage, model, tool
or training script. Each edge is labelled with the latency and cost of moving from one node
to the next. Run it with `make ui` and open http://localhost:5199.

The app is React + Vite in `ui/` and is not shipped (docs/11). A Vite plugin in
`ui/server/` serves the data streams, so a single `npm run dev` runs everything.

## Tab 1: Request pipeline

Nodes follow [01](01-system-architecture.md): Input → Ingest (→ Modality) → Signals →
Estimator → Planner → Small / Tools → Medium / Large → Verifier → Confidence → Escalation →
Response / Abstain. There are three extra paths:

| Edge | Drawn as | Why |
|---|---|---|
| Signals → Reflex cache → Response | bottom lane | T0 skips the estimator (03) |
| Signals → Small model | dashed | Speculative call in parallel with the estimator (01, mitigation 2) |
| Escalation → Planner | dashed amber, top lane | The only cycle. A bounded re-plan one tier up (04) |

Each request is a glowing particle coloured by its tier. It moves along each edge for a
time scaled from that span's real duration on a log scale, so a 2 ms hop and a 2.5 s model
call are both visible. The real number is always on the edge label. Discarded speculative
work fades out in grey but still counts toward cost (docs/05).

**Edge label:** p50 latency · average cost per traversal, then traversal count and weight.
Latency and cost go to the critical-path edge only. For Tools → Medium, that is the last
tool to finish.

**Panels:**

- **KPI bar:** requests, in flight, throughput, end-to-end p50/p95, average and total cost,
  escalation and abstention rates, and the final tier mix.
- **Requests:** a live feed showing each request's `tier_path`. Click one to replay its
  trace in the waterfall.
- **Priority:** edges ranked by weight, with the traffic / cost / criticality breakdown.
- **Inspect:** p50/p95, cost, traversal count and a latency sparkline for any clicked edge
  or node.
- **Controls:** pause, speed (0.25×–4×), arrival rate, and one-click scenarios: greeting,
  simple, tools, escalation, high risk, abstain.

## Tab 2: Training

Nodes follow `training/*.py`: SPROUT → prepare_sprout → clean → embed / features →
tune_lgbm, tune_seeds → train_tier, train_lgbm → artifacts, onnx_router → Estimator V2,
plus jev_eval (with the Jev API) and live_check.

All numbers are real. The server reads `runs/*/report.json` and `artifacts/manifest.json`
and pushes a new snapshot whenever they change, so a finished run animates in with a
toast. Edge labels show the latest run's wall time and API cost. Jev is priced at
`jev_price_in_per_mtok`. **Replay history** steps through all runs in time order: each run
animates along its path and the node metrics count up to that run's values.

## Data sources

| Mode | When | Badge |
|---|---|---|
| live | `live.spans_path` exists and was written within `fresh_seconds` | ● LIVE |
| simulated | otherwise (D-021) | SIMULATED DATA + banner |

To force a mode, set `live.source` in `config/base/dag_ui.yaml` or open
`/api/stream/pipeline?source=live|simulated`.

### What the real pipeline must write

Append one JSON object per line to `runs/live/spans.jsonl`:

- **Span:** the docs/05 `Span`. Optional `meta.node` and `meta.from` (list, critical path
  first) name the graph edge. Without them, the UI infers the edge from `kind`, `name` and
  `attempt`.
- **Trace:** any object with `tier_path`, `final_status`, `total_ms` and `total_usd` ends a
  request. `final_status = low_confidence` routes the request to Abstain.
- **Request start (optional):** `{"type": "request", "request_id", "text", "risk",
  "modality", "started_at"}` fills in the feed text.

Write each span when it finishes, as `ctx.span()` already does on exit.

## Edge weight

```
weight = w_traffic × traffic + w_cost × cost_share + w_risk × criticality
```

- **traffic:** the share of requests (or training runs) that crossed the edge.
- **cost_share:** the edge's share of total USD. In training it is the share of wall-clock
  seconds instead.
- **criticality:** a fixed value per edge from config, so safety edges stay visible even
  when traffic is low.

Weight sets line thickness and opacity, and decides which labels stay visible (the top
`label_top_k`).

## Config keys (`config/base/dag_ui.yaml`)

| Key | Meaning |
|---|---|
| `live.spans_path`, `live.source`, `live.fresh_seconds`, `live.poll_ms` | live tail settings |
| `training.runs_dir`, `training.manifest_path`, `training.poll_ms` | training scan |
| `training.jev_price_in_per_mtok` | prices jev_eval input tokens |
| `training.criticality` | criticality per training edge |
| `weights.w_traffic`, `w_cost`, `w_risk` | weight formula coefficients |
| `weights.criticality` | criticality per pipeline edge |
| `weights.label_top_k` | number of edge labels always shown |
| `simulator.*` | arrival rate, tier/risk mix, stage and tool latency (p50/p95, lognormal), model TTFT and throughput, token counts, fail rate per tier, thresholds, scenarios |
| `simulator.estimator.measured_from` | `train_lgbm`: use the latest run's measured `router_total` |

Config edits apply live: the dev server watches `config/base/`.
