# 14 — DAG UI

A live, animated view of NeuroRoute as a directed graph. Each node is a stage, model, tool
or training script. Each edge is labelled with the latency and cost of moving from one node
to the next. In development, run `make serve` (the API) and `make ui`, then open
http://localhost:5199.

The app is React + Vite in `ui/`. The NeuroRoute API serves its data streams
(`src/neuroroute/api/ui_data.py`, D-028); `make ui` proxies `/api` and `/v1` to it. The
simulator runs in the browser from the config the stream's `hello` sends. Deployed, the API
also serves the built UI ([15](15-deployment.md)).

## Tab 1: Request pipeline

Nodes follow the order in `pipeline/orchestrator.py` (D-045): Input → Ingest → Signals →
Reflex cache → Estimator → Planner → Small / Tools → Medium / Large → Verifier →
Confidence → Escalation → Response / Abstain.

**Every request is probed at T0.** A cache or template hit goes straight to Response; a
miss continues to the Estimator, so the Estimator always comes after the Reflex cache.
**Signals** are recorded in the trace only; they do not affect routing.

**Media path.** Ingest → Media → Signals. Media is one node (D-027) for the detection step
(type sniffing / ffprobe, `media_fetch`, `image_prep`) and the parallel extraction
branches: OCR (image → text), keyframes (video → frames) and ASR (speech → text). Real
spans keep their own `meta.node` (`modality`, `ocr`, `keyframes`, `asr`); the UI draws
them all on Media.

**Vision models.** Vision answers come from the same models as the text tiers, so their
spans (`vision_medium`, `vision_large`) are drawn on Medium (T1–T2) and Large (T3). There
is no small vision model.

**Tools.** At T2 and T3 the planner can prefetch tools in parallel before the model turn
(Planner → Tools → model), and the model can call tools itself, up to 1 round at T2 and
2 at T3 (`tiers.yaml` `max_rounds`): model → Tools (dotted "tool call" edge) → model.
T1 gets no tools.

**Verifier.** Every draft is verified, at every tier, and Confidence is the verifier's
PASS / FAIL alone. In V1 the verifier model always comes from a different family than the
draft (D-008); in V2 it is Jev (D-036):

| Draft | Verifier |
|---|---|
| Llama (T1) | gpt-4o-mini |
| GPT (T2/T3) | llama-3.3-70b |
| Image/video answers | Llama 4 Maverick |

Its spans carry `meta.verifier_model`, and the waterfall shows it.

**V1 / V2 labels (D-046).** The Estimator and Verifier subtitles show the version the
focused request actually ran (announced in its request record, repeated in its trace):
V1 · Trained router with an LLM from another family checking, or V2 · Jev routing and
checking. With no request in focus they follow the query bar's V1 / V2 choice; simulated
requests model V1. The query bar names the versions "V1 · Trained router" and "V2 · Jev",
and in V2 the "What happened" panel labels the routing step "Router (Jev)".

**Response / Abstain.** A FAIL at T3 still returns the answer, flagged unverified (D-032);
Abstain means there is no answer at all (D-010).

There are three extra paths:

| Edge | Drawn as | Why |
|---|---|---|
| Reflex cache → Response | bottom lane | A T0 hit skips the estimator (03) |
| Medium / Large → Tools | dotted, lower lanes | The model's own tool calls; the results return on Tools → model |
| Escalation → Planner | dashed amber, top lane | The only cycle. A bounded re-plan one tier up (04) |

There is no speculative small-model call: the pipeline does not have one (D-045).

Each request is a glowing particle coloured by its tier. It moves along each edge for a
time scaled from that span's real duration on a log scale, so a 2 ms hop and a 2.5 s model
call are both visible. The real number is always on the edge label. Work a span marks as
`meta.discarded` fades out in grey but still counts toward cost (docs/05).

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
  simple, tools, escalation, high risk, abstain, image (OCR + vision), video (keyframes +
  ASR, vision escalation) and audio (ASR → small).

## Tab 2: Training

**Hidden since D-051.** The app shows only the Request pipeline; the code below
(`ui/src/training/`, `/api/stream/training`) is kept but not reachable from the UI.

Nodes follow `training/*.py`: SPROUT → prepare_sprout → clean → embed / features / knn
(nearest-neighbour outcome features, D-022) → tune_lgbm, tune_seeds → train_tier,
train_lgbm → artifacts, onnx_router → Estimator V1 · Trained router, plus jev_eval and live_check.
jev_eval's input node is **Jev stand-ins (local)**: those runs used laya and startlux, not
Jev, which was never accessed (D-030, D-033), so the graph never labels them as Jev.

All numbers are real. The server reads `runs/*/report.json` and `artifacts/manifest.json`
and pushes a new snapshot whenever they change, so a finished run animates in with a
toast. Edge labels show the latest run's wall time and API cost: what was billed, so
jev_eval (local stand-ins, D-030) counts as $0 and its latencies are labelled
"stand-in". **Replay history** steps through all runs in time order: each run
animates along its path and the node metrics count up to that run's values.

## Data sources

| Mode | When | Badge |
|---|---|---|
| live | `live.spans_path` exists and was written within `fresh_seconds` | ● LIVE |
| simulated | otherwise (D-021) | SIMULATED DATA + banner |

Pick the mode with the **Auto / Live / Simulated** switch in the top bar. Auto uses the rule
above, checked when the stream connects. `live.source` in `config/base/dag_ui.yaml` sets the
default, and `/api/stream/pipeline?source=live|simulated` forces a mode.

## Query box (D-027)

A highlighted bar pinned to the bottom of the window runs one query through the real
pipeline. Its answer card and History open just above it:
1. The UI dev server proxies `POST /v1/ask` to the NeuroRoute API at `query.api_url`.
2. The API runs the same runtime as the CLI and writes spans to `live.spans_path`.
3. Submitting a query switches the view to Live, so the query's spans animate on the graph.

**Modes:** Replay (free) or Live (paid model calls). The default is `query.default_mode`.
Replay (D-047) plays back one of the 40 pilot prompts' recorded runs, V1 or V2: the
recording's spans arrive at their recorded times, so latency and cost are what the benchmark
measured, and the card adds the benchmark's score against the reference answer. Greetings
get the T0 template; anything else is refused with "not in the replay set". The query box
shows a greeting chip, the first prompt of each dataset, and a list of all 40.

**Result card:** answer, status, tier path, final model, cost, latency (marked when
estimated), risk, escalations, the planner rule and its rationale, and the verifier's
reasons.

**History:** the session's last `query.history_max` queries; click one to show it again.

**What happened:** a numbered, plain-English list of the steps the request went through,
built by `src/neuroroute/api/explain.py` from the Trace. In Live, the graph lights up the
focused request's path and dims the rest. Clicking a history entry or a side-panel request
changes the focus. The simulation controls appear only in Simulated.

**Media node:** Modality, OCR, ASR and Keyframes are drawn as one Media node. Vision answers
appear on the Medium / Large nodes, which run the same models.

Run both processes:

```bash
make serve   # NeuroRoute API on :8000 (keeps the router and encoder loaded)
make ui      # UI on :5199
```

If the API is not running, the result card says so.

### What the real pipeline must write

Append one JSON object per line to `runs/live/spans.jsonl`:

- **Span:** the docs/05 `Span`. Optional `meta.node` and `meta.from` (list, critical path
  first) name the graph edge. Without them, the UI infers the edge from `kind`, `name` and
  `attempt`. The node ids are:

  | Group | Node ids |
  |---|---|
  | Entry and early stages | `input`, `ingest`, `modality`, `ocr`, `keyframes`, `asr`, `signals`, `cache`, `estimator`, `planner` |
  | Models and tools | `small`, `medium`, `large`, `vision_medium`, `vision_large`, `tools` (with `meta.tool`), `verifier` (with `meta.verifier_model`) |
  | Decision and exit | `confidence`, `escalation`, `response`, `abstain` |

  Inference without `meta.node`:

  - A `model` span whose name contains "vision" maps to `vision_large` at T3 and to
    `vision_medium` otherwise.
  - A name containing "ocr", "keyframe"/"video" or "asr"/"audio"/"speech" maps to that
    branch.
- **Trace:** any object with `tier_path`, `final_status`, `total_ms` and `total_usd` ends a
  request. `final_status = low_confidence` routes the request to Abstain; `unverified`
  (D-032) goes to Response, with a "!" status mark.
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
| `live.spans_path`, `live.source`, `live.fresh_seconds`, `live.poll_ms` | live tail settings ; CLI/demo requests write here, benchmark runs write to their own `runs/bench-*/spans.jsonl` |
| `query.api_url`, `query.default_mode`, `query.history_max` | query box: API the dev server proxies `/v1` to, default Replay/Live mode, history length (D-027) |
| `training.runs_dir`, `training.manifest_path`, `training.poll_ms` | training scan |
| `training.criticality` | criticality per training edge |
| `weights.w_traffic`, `w_cost`, `w_risk` | weight formula coefficients |
| `weights.criticality` | criticality per pipeline edge |
| `weights.label_top_k` | number of edge labels always shown |
| `simulator.*` | arrival rate, tier/risk mix, stage and tool latency (p50/p95, lognormal), model TTFT and throughput, token counts, fail rate per tier, thresholds, scenarios |
| `simulator.media.share`, `media.kinds.<kind>.{weight, detect_span, branches, vision}` | share of media requests; per kind, the Modality span name, the extraction branches it runs after Modality, and whether vision models answer it |
| `simulator.media.vision_extra_tokens_in` | extra input tokens for an image or frames |
| `simulator.vision_role`, `simulator.vision_node` | tier → vision model role (`medium` / `large`) and the graph node it is drawn on (`vision_medium` / `vision_large`) |
| `simulator.verifier_tiers` | tiers at which the verifier runs |
| `simulator.stages.{ocr, keyframes, asr}` | latency and cost of the media branches |
| `extra_roles.<role>` | empty since the merge: all roles come from models.yaml (`roles` and `extra_roles`). The old UI roles were renamed to models.yaml's: `vision_medium` -> `medium`, `vision_large` -> `large`, `verifier_t1` -> `medium`, `verifier_vision` -> `vision_verifier` |
| `simulator.verifier_for` | generator graph node → verifier role, always a different family (D-008): small → `medium`, medium/large → `verifier`, vision_medium/vision_large → `vision_verifier` |
| `simulator.scenarios.<id>.media` | pins the media kind for a scenario (`image`, `video`, `audio` scenarios) |
| `simulator.estimator.measured_from` | `train_lgbm`: use the latest run's measured `router_total` |

Config edits apply live: the dev server watches `config/base/`.
