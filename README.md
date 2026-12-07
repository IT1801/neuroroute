# NeuroRoute

**An inference system that plans its own compute path for every input.**

Challenge **SNH-AI-02** · SpectoV National Hackathon, AI track

**Live demo: <https://neuroroute-428225871058.asia-south1.run.app>**. Replay and simulated mode are free and open to anyone. Live mode
makes real model calls and needs a passcode. See [Try it](#try-it).

---

## The problem

`Input → Model → Output` is the wrong shape. A greeting and a multi-step medical question
go through the same large model and cost the same. A fixed pipeline either overspends on
easy queries or underserves hard ones.

## The approach

Treat every request as a planning problem:

```
Input → Signals → Complexity Estimator → Planner → Executor → Confidence → Escalate/Stop
```

Estimate how hard and how risky the input is. Build a small graph of models and tools sized
to that estimate. Run it. Check the system's own confidence. Then stop, or escalate.

## Try it

### In the browser

Open the [live demo](https://neuroroute-428225871058.asia-south1.run.app). The page shows the request pipeline as a graph, with a query
bar pinned at the bottom.

1. **Click an example chip** above the query bar, or type one of the 300 benchmark prompts.
   Replay mode is free: it answers from model outputs stored in the SPROUT dataset. The card
   shows the answer and a numbered "What happened" list (risk, router odds, tier decision,
   check), and the graph highlights the path the request took.
2. **Switch to Live** and enter the passcode to send any question through real models on
   OpenRouter. About a cent per query, limited to 10 per minute and 100 per day.
3. **Simulated / Live / Auto** (top bar) chooses what the graph shows: generated traffic, or
   the real requests sent to this server.
4. **Training tab**: the router's training runs and their metrics.

Replay only knows the benchmark prompts and greetings; anything else asks you to switch to
live. After a quiet period the first visit takes a few seconds while the server starts.

### Locally

```bash
make install                 # editable install + dev tools
# for live mode, put OPENROUTER_API_KEY=<your key> in a .env file at the repo root
make serve                   # API on :8000 (also serves the UI's data streams)
make ui                      # UI on http://localhost:5199
python -m neuroroute ask "what's 18% GST on 4380?" --mode live   # CLI
```

The trained router (`artifacts/heads/`) and the SPROUT cache (`training/cache/`) are not in
git, so a fresh clone needs them copied in or rebuilt with `training/`. With them in place,
`make docker && make docker-run` builds and runs the same container as the demo on
http://localhost:7860 ([docs/15](docs/15-deployment.md)).

## How a query is routed

```mermaid
flowchart TD
    Q([Query]) --> ING{"Ingest:<br/>what is attached?"}

    ING -->|text| SIG
    ING -->|"image, mostly text<br/>(receipt, document)"| OCR["OCR"]
    ING -->|"image<br/>(photo, chart)"| VIS
    ING -->|video| KF["Sample keyframes<br/>+ speech-to-text"]
    ING -->|audio| ASR["Speech-to-text"]
    OCR --> SIG
    ASR --> SIG
    KF --> VIS

    SIG{"Signals:<br/>cache hit or greeting?"}
    SIG -->|yes| T0["T0 Reflex<br/>cache / template<br/>≤ 40 ms"]
    SIG -->|no| EST["Estimator ~30 ms<br/>risk · P(T1 answer good) · P(T2 answer good)<br/>· which tools are needed"]

    EST --> PLAN{"Planner<br/>checked in this order"}
    PLAN -->|"1 · high risk"| T3
    PLAN -->|"2 · P(T1 good) ≥ 0.99"| T1
    PLAN -->|"3 · P(T2 good) ≥ 0.95"| T2
    PLAN -->|"4 · otherwise or unsure<br/>(unsure routes up)"| T3

    EST -->|"tool predicted"| TOOLS["Tools, run in parallel<br/>before the model:<br/>calculator · clock<br/>doc_search · web_search"]
    TOOLS -.->|"output goes into the<br/>chosen tier's prompt"| PLAN

    VIS{"Vision tier<br/>(risk + question type)"}
    VIS -->|default| V2["T2 vision<br/>GPT-4o-mini"]
    VIS -->|"high risk, charts,<br/>counting, spatial"| V3["T3 vision<br/>GPT-4o"]

    T1["T1 Direct<br/>Llama 3.1 8B<br/>≤ 120 ms"] --> CHK
    T2["T2 Medium<br/>GPT-4o-mini + tool calls<br/>≤ 600 ms"] --> CHK
    T3["T3 Deliberate<br/>GPT-4o + tool calls<br/>≤ 2.5 s"] --> CHK
    V2 --> CHK
    V3 --> CHK

    CHK{"Confidence check<br/>cross-family verifier:<br/>PASS / FAIL + reason"}
    CHK -->|PASS| RESP([Response])
    T0 --> RESP
    CHK -->|"FAIL, below T3"| ESC["Escalate one tier up<br/>T1 → T2 → T3"]
    ESC --> CHK2["re-run at the next tier"] --> CHK
    CHK -->|"FAIL at T3"| ABS(["Return the best answer,<br/>flagged unverified"])
```

A predicted tool does not choose the tier. Its output is fetched in advance and the router
still picks the tier ([D-026](docs/10-decisions.md)). Before D-026 a predicted tool sent the
request straight to T2; in the live run that bypassed the router on 64 % of requests.

Each answer is checked by a model from a **different family** from the one that wrote it,
because a model tends to approve its own family's mistakes:

| Answer written by | Checked by |
|---|---|
| T1 · Llama 3.1 8B | GPT-4o-mini |
| T2 · GPT-4o-mini, T3 · GPT-4o | Llama 3.3 70B |
| Image / video answers (GPT) | Llama 4 Maverick (sees the image) |

### Every route a query can take

| # | Route (`tier_path`) | When | Example |
|---|---|---|---|
| R0 | `T0` | cache hit, greeting | "hi", a repeated question |
| R1 | `T1` | easy, low risk, confident | "capital of France?" |
| R2 | `T1 → T2` | T1's answer failed the check | an under-estimated maths question |
| R3 | `T1 → T2 → T3` | still failing at T2 | a tricky reasoning question |
| R4 | `T2` | moderate difficulty | "explain TCP vs UDP" |
| R5 | `T1`/`T2`/`T3` + tools | needs a calculator, the clock, our docs or the web: the tool runs first, the router picks the tier | "what's 18% GST on ₹4,380?" |
| R6 | `T2 → T3` | T2 or tool answer failed the check | — |
| R7 | `T3` | hard, or high risk (risk is checked first) | "is ibuprofen safe with my BP meds?" |
| R8 | `… → unverified` | T3's answer also failed the check: it is returned, flagged ([D-032](docs/10-decisions.md); abstain only if no answer exists) | an unanswerable or ambiguous question |
| V1 | `OCR → text route` | image that is mostly text | receipt: "what's the total?" |
| V2 | `T2 vision → T3 vision` | general image question | "what's in this photo?" |
| V3 | `T3 vision` | risky or complex image | X-ray, dense chart |
| V4 | `keyframes + speech-to-text → vision` | video | "what happens after the goal?" |
| A1 | `speech-to-text → text route` | audio | a spoken question |

Four rules hold on every route:

- **Risk is checked before difficulty.** A trivial-looking high-risk question goes to T3.
- **Uncertainty routes up, never down.**
- **Escalation moves up one tier at a time.**
- **Escalation never returns a worse answer** than an earlier attempt.

## The tiers

| Tier | Path | Latency budget |
|---|---|---|
| **T0** Reflex | cache / template | ≤ 40 ms |
| **T1** Direct | small model | ≤ 120 ms |
| **T2** Tool-Augmented | medium model + tool calls | ≤ 600 ms |
| **T3** Deliberate | large model + tools + independent verifier | ≤ 2500 ms |

## What we have to prove

> Quality ≥ an always-use-the-big-model pipeline, at lower average cost and p95 latency.

Measured, not asserted — against four baselines including a cost-matched random router,
which is the one that tests whether the estimator actually adds value.

## Three design choices worth knowing up front

**Risk and difficulty are separate axes, and risk is checked first.**
`"is 400mg ibuprofen safe with my BP meds"` is trivial to parse and dangerous to get wrong.
It goes to T3. A single "complexity" score routes it cheaply — that's the bug this design
exists to avoid.

**Retrieval is a tool, not a subsystem.**
The brief says "RAG + medium model" for the middle tier; we do "tool calls + medium model,"
with `doc_search` as one tool alongside `calculator`, `clock` and `web_search`. Real failure
modes include arithmetic and current time, which retrieval doesn't address. Latency is
recovered by having the planner prefetch predicted tools in parallel, ahead of the model
turn.

**The confidence check matters more than estimator accuracy.**
The estimator will be wrong. The bet is that optimistic routing is safe because escalation
catches mistakes — so the engineering investment goes into confidence fusion.

## Estimator versions

The estimator predicts, for each request, whether the small model (T1) or the mid-size model
(T2) will answer well enough. Only the estimator changes between versions; the rest of the
pipeline stays the same behind Protocol seams.

| | Estimator | What happened |
|---|---|---|
| **V0** | Rules + nearest hand-written examples | **Used for risk and tool detection.** It does not pick the tier. |
| **V1** | Our router: frozen sentence encoder + LightGBM heads, trained on SPROUT outcomes | **Runs in the demo and the benchmark** (router v6, ~30 ms). On the 200 held-out live-test prompts its first-tier choices matched always-GPT-4o's quality at 31 % lower cost (scored on stored answers; [results](#jev-v2-vs-our-router-v1-on-the-same-prompts)). |
| **V2** | [Jev](https://openrouter.ai/~typesafe/jev-latest) (TypeSafe's System One model): six routing questions in one call, with our models' measured profiles and prices disclosed | **Optional per request (live only); V1 is the default.** Offline it routed as well as our router at the same cost, never reached GPT-4o's quality, and added ~280 ms per request against ~30 ms. In V2 Jev also verifies answers ([results](#jev-v2-vs-our-router-v1-on-the-same-prompts), [D-035](docs/10-decisions.md), [D-036](docs/10-decisions.md)). Not yet run live end to end. |

V1 learned only from SPROUT's real outcomes: whether each model's stored answer was judged
good enough. The design docs were written with Jev as V1 and the trained router as V2; they
were renumbered on 2026-12-07 (D-035). Milestone IDs (V0-M1, V1-M0, …) and code names
(`trained-v2-lgbm`) keep their original form.

## Status

- **Models chosen** ([D-013](docs/10-decisions.md)): Llama 3.1 8B (T1), GPT-4o-mini (T2) and
  GPT-4o (T3), all via OpenRouter. They match the
  [SPROUT](https://huggingface.co/datasets/CARROT-LLM-Routing/SPROUT-o3mini) routing dataset,
  so its per-model judge scores are outcome labels for our own tiers.
- **Estimator trained** (`training/`): a LightGBM router over sentence embeddings, hand
  features and nearest-neighbour outcomes, with 5 seeds per head and isotonic calibration.
  It predicts whether T1's and T2's answers will be good enough.
  - At runtime it is served from a neutral artifact with an ONNX encoder, so there is no
    PyTorch. Its eval AUC is identical to the trained model.
  - The encoder's p95 is 26 ms on 4 CPU threads.
- **Runtime pipeline** (`src/neuroroute/`): every route in the diagram above.
  - **Risk and tools:** risk and tool detection, prefetched tools (calculator, clock,
    doc_search over `docs/`, web_search), and native tool calling at T2/T3.
  - **Confidence:** a cross-family verifier at every tier, escalation, unverified flagging, and T0 cache
    and templates.
  - **Media:** ingest for images (OCR or vision), video (keyframes + speech-to-text) and
    audio.
  - **Telemetry:** one span per stage.
  - **Running it:** `python -m neuroroute ask "…" [--image/--video/--audio PATH]
    [--mode live|replay]`.
- **Benchmark harness** (`bench/`): replay and live modes, 4 baselines, bootstrap CIs, charts
  and a judge spot-check sheet ([docs/08](docs/08-benchmark-plan.md)).
- **Live DAG UI** (`ui/`, `make serve` + `make ui`): an animated view of the request pipeline
  and training runs ([docs/14](docs/14-dag-ui.md)).
  - Its query box runs real queries, in free replay or paid live mode.
  - It has a Simulated / Live switch.
- **Deployed** ([docs/15](docs/15-deployment.md), [D-029](docs/10-decisions.md)): one
  container on Google Cloud Run (Mumbai) serves the API, the UI's data streams and the built
  UI. Live mode needs a passcode and is rate limited; replay and simulated are open.
- **Live benchmark run** (results below). Still pending: a live run of the vision path.

## Results so far

> **Live measurements**, run on 2026-12-05. Real calls through OpenRouter, every answer graded
> by Claude Haiku 5.5 against the reference answer with a frozen prompt. Cost is as billed
> and latency is measured wall-clock.

### Full pipeline vs baselines (236 eval prompts, stratified by source)

| System | Quality [95 % CI] | Pass rate | Cost / 1k | Cost vs GPT-4o | p50 latency | p95 latency | Escalated | Abstained |
|---|---|---|---|---|---|---|---|---|
| Always GPT-4o (T3), the fixed pipeline | **0.716 [0.665, 0.767]** | 68.8 % | $4.50 | 1.00× | 3.1 s | 6.4 s | — | — |
| Always Llama 3.1 8B (T1) | 0.489 [0.430, 0.547] | 40.7 % | $0.05 | 0.01× | 0.6 s | 2.1 s | — | — |
| Random router, same final-tier mix as NeuroRoute | 0.666 [0.614, 0.720] | 63.0 % | $1.61 | 0.36× | 4.1 s | 10.5 s | — | — |
| NeuroRoute, routing only (no escalation) | 0.630 [0.575, 0.683] | 57.0 % | $1.48 | 0.33× | 6.4 s | 14.0 s | 0 % | 0.8 % |
| NeuroRoute, full | 0.620 [0.563, 0.676] | 57.2 % | $3.24 | 0.72× | 6.6 s | 23.9 s | 14.4 % | 10.2 % |

**The claim is not met live.**

- **Quality:** NeuroRoute scores below always-GPT-4o. The paired difference is −0.083 for
  routing only and −0.091 for the full pipeline, and neither 95 % CI includes 0. It also scores
  slightly below a random router at a similar cost.
- **Escalation:** the full pipeline costs 2.2× more than routing only and adds no quality. The
  verifier escalates 14 % of requests, and 10 % end as abstentions. If those abstentions are
  graded on the answer they returned instead of as 0, the score rises only to 0.648.
- **Latency:** NeuroRoute's own stages take under 30 ms (estimator, risk, planner), and the
  verifier takes about 0.65 s. Most of the latency comes from the tier choice. The router sends
  81 % of prompts to GPT-4o-mini, and on OpenRouter that model answered more slowly than
  GPT-4o: 4.3 s vs 3.0 s median.
- **Weakest area:** GPQA (n = 11) scores 0.15 with routing only and 0.10 with the full
  pipeline, vs 0.29 for GPT-4o.

Run: `runs/bench-live236-merged-20261205T121354Z`. An abstention is scored 0.

- **Why 236, not 300:** to keep the worst-case spend inside a fixed budget.
- **Rate limit:** OpenRouter's 20 requests/minute limit for new accounts on GPT-4o broke 98
  always-GPT-4o answers. They were re-run and merged in. The same limit hit a model call
  in 8 of 472 NeuroRoute requests, which were not re-run.
- **Unscored:** 4 of 1,180 grades.

Details are in [D-025](docs/10-decisions.md). The table above used the original planner
settings.

### Why it fell short, and a re-tuning attempt

We diagnosed the shortfall at no cost, using the cached live answers:

- **A planner rule bypassed the router.** "A tool is predicted → use T2 + tools" chose the tier
  on 64 % of requests before the router was consulted. The calculator alone triggered it on
  244 of 472.
- **The router was calibrated on a more lenient judge.** It learned when GPT-4o-mini is "good
  enough" from SPROUT's judge, under which mini reaches 95 % of GPT-4o. Under the stricter
  live judge, the prompts routed to mini scored 0.640, against 0.728 for GPT-4o on the same
  prompts.
- **The pipeline itself did not hurt answers.** Answers through the pipeline scored within 0.03
  of plain answers from the same model.

**The change ([D-026](docs/10-decisions.md), now the default):**
- Tools are still prefetched, but the router always picks the tier.
- The GPT-4o-mini threshold was raised from 0.85 to 0.95.
- Simulated on the same 236 prompts (in-sample, so optimistic), this reached 0.701 against
  GPT-4o's 0.716, at 0.68× the cost.

**Held-out check (64 prompts never used for tuning, routing only):**
- The laptop slept during the run, which broke 17 requests with network timeouts.
- On the other 47:

| System | Quality | Δ vs GPT-4o [95 % CI] | Cost / 1k | p50 / p95 latency | Abstained |
|---|---|---|---|---|---|
| Always GPT-4o (T3) | 0.668 | — | $4.00 | 2.6 s / 4.9 s | — |
| NeuroRoute, re-tuned | 0.600 | −0.068 [−0.164, +0.023] | $5.23 | 5.3 s / 14.8 s | 17 % |

The re-tuning **did not hold up**. The simulation used plain model answers, so it missed two
effects of the real pipeline:
- **Abstentions:** with 69 % of prompts now at GPT-4o, a verifier FAIL on a GPT-4o answer has
  no higher tier to go to. Those requests abstain, and an abstention scores 0.
- **Higher GPT-4o cost:** about 1 in 4 requests made a second GPT-4o call for a tool round
  trip, and prefetched tool output lengthens the prompt. This made the pipeline cost more
  than plain GPT-4o.

Runs: `runs/bench-heldout64-20261205T143102Z`; analysis scripts are in its `analysis/`
folder.

### Second re-tune, tested on unseen prompts ([D-032](docs/10-decisions.md))

**The changes, now the default:**
- When the verifier fails GPT-4o's answer, there is no higher tier. The answer is now
  returned with status `unverified` instead of abstaining. Those answers averaged 0.37 with
  the judge, not 0.
- Tool calling is offered only when a tool is predicted. A bug had offered it on every
  T2/T3 request.
- The GPT-4o-mini threshold moved from 0.95 to 0.94, chosen on 99 live-graded prompts.

**How it was checked before spending.** A simulation on cached live answers predicted
−0.016 quality vs GPT-4o (95 % interval −0.039 to +0.007) at 0.73× cost, on 135 prompts not
used for tuning.

**Live test: 200 prompts never used for tuning.**
- OpenRouter's new-account rate limit and then the account's credit limit broke 33 of the
  NeuroRoute requests. All 33 had been routed to GPT-4o.
- On the other 167:

| System | Quality | Δ vs GPT-4o [95 % CI] | Pass rate | Cost / 1k | p50 / p95 latency |
|---|---|---|---|---|---|
| Always GPT-4o (T3) | 0.739 | — | 71.3 % | $4.30 | 2.8 s / 6.4 s |
| NeuroRoute, D-032 | 0.712 | −0.027 [−0.070, +0.018] | 65.9 % | $4.05 | 4.9 s / 10.6 s |

- **Quality:** the gap shrank from −0.091 to −0.027, and its CI now includes 0. This run
  cannot show that NeuroRoute matches GPT-4o; it also cannot rule it out.
- **Cost:** 0.94×, not the predicted 0.73×. Inside the pipeline a GPT-4o answer costs
  1.39× a plain one: the prompt carries tool definitions and prefetched tool output (median
  646 input tokens), 10 % of requests make a second call for a tool round trip, and the
  verifier adds about $0.0005. The simulation priced plain answers only.
- **Latency:** still worse than GPT-4o. GPT-4o-mini is not faster per token than GPT-4o on
  OpenRouter (71 vs 84 tokens/s), and the verifier adds a call.
- **The excluded 33** would most likely land near GPT-4o's quality, since both answer with
  GPT-4o, and raise the cost ratio further.

**So the claim is still not met.** Quality is close, but the cost saving is small and
latency is worse.

Runs: `runs/bench-d032-test200-20261205T223553Z`, `runs/bench-d032-rerun109-20261205T223923Z`;
the split, simulation and analysis scripts are in `runs/d032-tuning/`.

**What we would change next.** None of these has been tested yet.
- Cut the GPT-4o prompt overhead: send tool definitions only for the predicted tools, and
  trim prefetched output.
- ~~Skip the verifier call at T3~~: rejected (D-034). The verifier stays on every answer; an
  answer that fails it is returned with a visible low-confidence alert.
- Retrain the router heads on labels from the live judge.

### Router alone, offline (5,526 eval prompts)

Offline: scored on the answers SPROUT stored for each model, not live calls. Quality is
SPROUT's judge score, 0–1. Cost is per 1,000 requests, from token counts × list
prices.

| Policy | Quality | % of always-GPT-4o | Cost / 1k | Saving |
|---|---|---|---|---|
| Always GPT-4o (T3), the fixed pipeline | 0.837 | 100 % | $4.99 | — |
| **NeuroRoute router**, 98 % target | 0.821 | 98.1 % | $2.15 | −57 % |
| **NeuroRoute router**, 99 % target | 0.829 | 99.1 % | $3.24 | −35 % |
| Random router, same tier mix as the 98 % row | 0.797 | 95.3 % | $1.99 | — |
| Random router, same tier mix as the 99 % row | 0.809 | 96.7 % | $3.25 | — |
| Always GPT-4o-mini (T2) | 0.797 | 95.2 % | $0.35 | −93 % |
| Oracle: cheapest tier that passes (upper bound) | 0.888 | 106 % | $0.97 | −81 % |

- The router beats a random router with the same tier mix by about 2 points of quality at
  equal cost. That gap is the value the estimator adds.
- Without escalation, routing alone stays just under always-GPT-4o's quality. The oracle row
  shows the headroom: a cheaper tier often passes where GPT-4o fails. The confidence check and
  escalation are designed to close that gap; in the live run above they did not.
- Router quality: eval AUC 0.802 (will T1's answer pass?) and 0.809 (will T2's answer pass?).

### Jev (V2) vs our router (V1), on the same prompts

Real Jev (`jev-latest`, TypeSafe API), six questions per call: difficulty, risk, fresh data
(clock / web), computation, document lookup, verification, with our three models' measured
pass rates and prices in the request. Scored offline on SPROUT's stored answers. Jev's
thresholds were chosen on 600 separate calibration prompts, never on the prompts below.

**The 200 held-out live-test prompts** (the D-032 test set):

| Policy | Quality | vs always-GPT-4o [95% CI] | Cost vs GPT-4o |
|---|---|---|---|
| Perfect routing, in hindsight (upper bound) | 0.877 | +0.099 | 0.17× |
| Always GPT-4o | 0.777 | — | 1.00× |
| **V1, deployed router** (its live first-tier choices) | **0.777** | **−0.000 [−0.022, +0.022]** | **0.69×** |
| Route classifier on the same encoder (ExtraTrees), cheap setting | 0.770 | −0.008 [−0.050, +0.035] | 0.27× |
| **V2, Jev**, best setting | 0.765 | −0.013 [−0.057, +0.031] | 0.39× |
| Always GPT-4o-mini | 0.755 | −0.023 [−0.078, +0.034] | 0.07× |

**600 eval prompts, Jev vs the route classifier at the same cost (≈0.37×):** Jev −0.005
[−0.025, +0.017] quality, a tie. Naming the right route: macro-F1 0.50 vs 0.63; on tool,
docs, greeting and high-risk prompts 97.5 % vs 99.4 %.

- Jev is strong on intent: greeting, time/date, high risk and project-docs questions were
  clear-cut. It is weak on difficulty: it called hard competition math "simple" and flagged
  44 % of the 200 prompts (mostly math) as needing a calculator.
- Latency: Jev p50 267–283 ms, p95 333–489 ms per request; our router ~30 ms.
- Cost of all Jev calls: 1.97 M input tokens (about $0.08 at TypeSafe's published price).
- Verdict: no gain in quality or cost, a large latency cost, so V1 stays the default
  router. An earlier "Jev" result in this repo came from a local stand-in model, not Jev
  (D-033).

**Jev as the verifier (V2 only, D-036).** Three yes/no questions in one call (correct,
complete, safe); the threshold is set on 500 calibration answers to pass 96 % of right
answers, the LLM verifier's level. Measured offline:

| | Right answers passed | Wrong answers caught | Latency p50 / p95 |
|---|---|---|---|
| LLM verifier (V1), 168 live answers | 96.4 % | 20.7 % | 872 / 1,920 ms |
| Jev (V2), same 168 answers | 100 % | 6.9 % [1.7, 13.8] | 282 / 352 ms |
| Jev (V2), 500 SPROUT eval answers | 97.2 % | 22.4 % [17.2, 27.6] | |

Jev is about 0.6 s faster per check and ranks answers well (AUC 0.91 on the live
answers), but at that threshold it catches fewer wrong answers than the LLM verifier.
Since D-038 V2 uses a stricter threshold (80 % of right answers pass; offline it catches
69–71 % of wrong answers). V2 is picked per request in the UI or API (`"version": "v2"`);
V1 is unchanged.

**Public eval set, pilot (D-037).** 40 prompts from GSM8K, ARC-Challenge, TruthfulQA and
Natural Questions, none from SPROUT, run live end to end:

| | Quality [95% CI] | vs always-GPT-4o [95% CI] | Cost vs GPT-4o | p50 / p95 latency |
|---|---|---|---|---|
| Always GPT-4o | 0.863 [0.769, 0.943] | — | 1.00× | not valid* |
| **V1**, our router + LLM verifier | **0.888** [0.800, 0.961] | +0.026 [−0.008, +0.062] | 1.23× | 4.7 s / 9.3 s |
| V2, Jev, lenient verifier (cutoff 0.0046) | 0.742 [0.610, 0.861] | −0.121 [−0.210, −0.045] | 0.39× | 4.2 s / 8.0 s |
| **V2**, Jev, stricter verifier (cutoff 0.36, D-038) | **0.823** [0.710, 0.916] | −0.039 [−0.100, +0.003] | **0.67×** | 4.4 s / 10.7 s |

\* 28 of GPT-4o's 40 answers were reused from a run during a network slowdown and keep
its slow timings.

- The stricter verifier failed 9 of 45 Jev checks (was 2 of 41): 5 answers escalated to
  GPT-4o and 4 came back with the low-confidence alert. Quality +0.082 [+0.020, +0.158]
  over the lenient V2, at 0.67× instead of 0.39× of GPT-4o's cost.
- V2 (stricter) vs V1: −0.065 [−0.134, −0.009] quality at about half V1's cost. Most of the
  gap is TruthfulQA (0.50 vs 0.59).
- A pilot of 40, not a verdict, and the stricter cutoff was chosen looking at these same 40
  prompts, so its row confirms the mechanism rather than giving a fair result. The fair
  comparison is the other 260 prompts of the set, not yet run.

## Docs

Start with **[context.md](context.md)** — one page, orients you completely.

| | |
|---|---|
| [docs/](docs/README.md) | Full design: architecture, estimator, tiers, confidence, telemetry, coding patterns, version plan, benchmark, contracts, decisions |
| [CLAUDE.md](CLAUDE.md) | Entry point for Claude Code sessions |
| [.agents/](.agents/README.md) | Per-area working instructions for AI agents |

**Before writing any code:** [docs/06-coding-patterns.md](docs/06-coding-patterns.md)

## Stack

Python 3.11+ · pydantic v2 · FastAPI · httpx · LightGBM · ONNX Runtime · OpenRouter · React 18 + React Flow + Vite · Docker · Google Cloud Run · pytest · ruff · mypy
