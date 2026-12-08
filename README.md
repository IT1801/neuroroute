# NeuroRoute

**An inference system that plans its own compute path for every input.**

Challenge **SNH-AI-02** · SpectoV National Hackathon, AI track

**Live demo: <https://neuroroute-428225871058.asia-south1.run.app>**. Replay and simulated
mode are free and open to anyone. Live mode makes real model calls and needs a passcode.

---

## The problem and the approach

`Input → Model → Output` is the wrong shape. A greeting and a multi-step medical question
go through the same large model and cost the same. A fixed pipeline either overspends on
easy queries or underserves hard ones.

NeuroRoute treats every request as a planning problem:

```
Input → Signals → Complexity Estimator → Planner → Executor → Confidence → Escalate/Stop
```

Estimate how hard and how risky the input is, build a small graph of models and tools sized
to that estimate, run it, check the answer with an independent model, then stop or escalate.

**The claim to prove:** quality ≥ always using the big model, at lower cost and p95 latency.

## Try it

### In the browser

Open the [live demo](https://neuroroute-428225871058.asia-south1.run.app). The page shows
the request pipeline as a graph, with a query bar at the bottom.

1. **Pick one of the 40 benchmark prompts** (chips or the "All 40 prompts" list) and pick
   V1 or V2. Replay mode is free: it plays back that prompt's recorded run from the
   benchmark pilot, with its real answer, checks, latency and cost, and shows the
   benchmark's score for the answer. The card also has a "What happened" list (risk,
   router odds, tier, check) and the path in the graph. Greetings work too; anything else
   needs Live.
2. **Switch to Live** and enter the passcode to send any question through real models
   (about a cent per query, 10 per minute, 100 per day).
3. **V1 or V2**: V1 is our trained router with an LLM verifier; V2 lets Jev route and
   verify ([versions](#versions)).
4. **Training tab**: the router's training runs and their metrics.

### Locally

```bash
make install                 # uv sync: .venv with dev tools (needs uv)
# live mode: OPENROUTER_API_KEY=<key> in .env at the repo root (V2 also needs JEV_API_KEY)
make serve                   # API on :8000
make ui                      # UI on http://localhost:5199
uv run neuroroute ask "what's 18% GST on 4380?" --mode live   # CLI
```

The trained router (`artifacts/heads/`) and the SPROUT cache (`training/cache/`) are not in
git; copy them in or rebuild them with `training/`. `make docker && make docker-run` builds
the same container as the demo ([docs/15](docs/15-deployment.md)).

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
    PLAN -->|"3 · P(T2 good) ≥ 0.94"| T2
    PLAN -->|"4 · otherwise or unsure<br/>(unsure routes up)"| T3

    EST -->|"tool predicted"| TOOLS["Tools, run in parallel<br/>before the model:<br/>calculator · clock<br/>doc_search · web_search"]
    TOOLS -.->|"output goes into the<br/>chosen tier's prompt"| PLAN

    VIS{"Vision tier<br/>(risk + question type)"}
    VIS -->|default| V2["T2 vision<br/>GPT-4o-mini"]
    VIS -->|"high risk, charts,<br/>counting, spatial"| V3["T3 vision<br/>GPT-4o"]

    T1["T1 Direct<br/>Llama 3.1 8B"] --> CHK
    T2["T2 Medium<br/>GPT-4o-mini + tool calls"] --> CHK
    T3["T3 Deliberate<br/>GPT-4o + tool calls"] --> CHK
    V2 --> CHK
    V3 --> CHK

    CHK{"Confidence check<br/>independent verifier:<br/>PASS / FAIL"}
    CHK -->|PASS| RESP([Response])
    T0 --> RESP
    CHK -->|"FAIL, below T3"| ESC["Escalate one tier up<br/>T1 → T2 → T3"]
    ESC --> CHK2["re-run at the next tier"] --> CHK
    CHK -->|"FAIL at T3"| ABS(["Return the answer with<br/>a low-confidence alert"])
```

Every answer is checked by a model from a **different family** from the one that wrote it,
because a model tends to approve its own family's mistakes:

| Answer written by | Checked by (V1) | Checked by (V2) |
|---|---|---|
| T1 · Llama 3.1 8B | GPT-4o-mini | Jev |
| T2 · GPT-4o-mini, T3 · GPT-4o | Llama 3.3 70B | Jev |
| Image / video answers | Llama 4 Maverick (sees the image) | Llama 4 Maverick |

Four rules hold on every route:

- **Risk is checked before difficulty.** "Is 400 mg ibuprofen safe with my BP meds?" is
  trivial to parse and dangerous to get wrong, so it goes to T3.
- **Uncertainty routes up, never down.**
- **Escalation moves up one tier at a time** and never returns a worse answer than an
  earlier attempt.
- **An answer that fails its final check is still returned, with a visible alert** ([D-034](docs/10-decisions.md)).

### Every route a query can take

| Route (`tier_path`) | When | Example |
|---|---|---|
| `T0` | cache hit, greeting | "hi", a repeated question |
| `T1` | easy, low risk, confident | "capital of France?" |
| `T2` | moderate difficulty | "explain TCP vs UDP" |
| `T3` | hard, or high risk | "is ibuprofen safe with my BP meds?" |
| any tier + tools | needs the calculator, clock, our docs or the web: the tool runs first, then the model | "what's 18% GST on ₹4,380?" |
| `T1 → T2 → T3` | the check failed, so escalate | an under-estimated maths question |
| `… → unverified` | T3's answer also failed: returned with an alert | an ambiguous question |
| `OCR → text route` | image that is mostly text | receipt: "what's the total?" |
| `T2 vision → T3 vision` | image question | "what's in this photo?" |
| `keyframes + speech-to-text → vision` | video | "what happens after the goal?" |
| `speech-to-text → text route` | audio | a spoken question |

## The tiers

| Tier | Model | Path |
|---|---|---|
| **T0** Reflex | — | cache / template |
| **T1** Direct | Llama 3.1 8B | one model call |
| **T2** Tool-augmented | GPT-4o-mini | model + tool calls |
| **T3** Deliberate | GPT-4o | model + tools |

All models run on OpenRouter ([D-013](docs/10-decisions.md)). They match the
[SPROUT](https://huggingface.co/datasets/CARROT-LLM-Routing/SPROUT-o3mini) routing dataset,
whose stored answers and judge scores trained the router.

## Design choices worth knowing

**Risk and difficulty are separate axes.** A single "complexity" score would route a
dangerous-but-simple question cheaply; that is the bug this design exists to avoid.

**Retrieval is a tool, not a subsystem.** `doc_search` sits alongside `calculator`, `clock`
and `web_search`. Predicted tools are fetched in parallel before the model runs, and the
router still picks the tier ([D-026](docs/10-decisions.md)).

**The confidence check matters as much as the estimator.** The estimator will be wrong
sometimes; the verifier and escalation are there to catch it.

## Versions

Only the routing and checking parts change between versions; the rest of the pipeline is
shared.

| | Router | Verifier | Status |
|---|---|---|---|
| **V0** | Rules + nearest hand-written examples | — | Used for risk and tool detection only |
| **V1** | Our router: sentence encoder + LightGBM heads trained on SPROUT outcomes (~30 ms) | LLM from a different family | **Default**, in the demo and the benchmark |
| **V2** | [Jev](https://openrouter.ai/~typesafe/jev-latest) (TypeSafe System One): six routing questions in one call, with our models' profiles and prices | Jev: correct, complete, safe in one call | Optional per request: live, or replay of its recorded pilot runs ([D-036](docs/10-decisions.md), [D-047](docs/10-decisions.md)) |
| **V3** · *future work* | Our own Jev-like judgment model, trained from scratch: one call answers the routing questions as typed values with probabilities | The same model checks the answer | Planned, not started ([D-048](docs/10-decisions.md)) |

**V3 is future work.** V2 depends on an outside service: every request makes Jev calls
over the network (in the pilot, routing p50 507 ms and checking p50 368 ms per call). V3
would replace Jev with a home-grown model of the same kind, trained from scratch, that
runs inside NeuroRoute. That would remove the Jev dependency. It is not started:
training such a model needs far more labelled data and GPU time than this project has.
The goal, not a measurement, is to route and check locally in tens of milliseconds, as
V1's router already does (~30 ms).

## Results

Latest: a live, end-to-end run on **public datasets outside SPROUT** that neither router was
built on: 10 prompts each from GSM8K, ARC-Challenge, TruthfulQA and Natural Questions
([D-037](docs/10-decisions.md)). GSM8K and ARC are graded by exact match, the rest by Claude
Haiku against the gold answers. Cost is as billed.

| 40 prompts | Quality [95 % CI] | vs always-GPT-4o [95 % CI] | Cost vs GPT-4o | p50 / p95 latency |
|---|---|---|---|---|
| Always GPT-4o | 0.863 [0.769, 0.943] | — | 1.00× | not valid* |
| **V1** | **0.888** [0.800, 0.961] | +0.026 [−0.008, +0.062] | 1.23× | 4.7 s / 9.3 s |
| V2, lenient verifier | 0.742 [0.610, 0.861] | −0.121 [−0.210, −0.045] | 0.39× | 4.2 s / 8.0 s |
| **V2**, stricter verifier ([D-038](docs/10-decisions.md)) | **0.823** [0.710, 0.916] | −0.039 [−0.100, +0.003] | **0.67×** | 4.4 s / 10.7 s |

\* All 40 prompts were answered and scored for every policy. Only GPT-4o's latency is not
valid: 28 of its 40 answers were reused from an earlier run made during a network slowdown,
and they keep that run's slow timings. Its quality and cost are unaffected.

- **V1** matched GPT-4o's quality but cost more than it on this set: the verifier, tool
  rounds and routing 62 % of prompts to GPT-4o add up.
- **V2** with the stricter verifier is within noise of GPT-4o at two-thirds of the cost,
  but scores below V1 (−0.065 [−0.134, −0.009]), mostly on TruthfulQA.
- **Not a verdict.** 40 prompts give wide intervals, and V2's stricter cutoff was chosen on
  these same prompts. The fair comparison is the other 260 prompts of the frozen set, not
  yet run.

**So the claim is not proven yet:** on these 40 prompts V1 matches GPT-4o's quality but
costs more, and V2 is cheaper but scores lower. Every run, re-tune and diagnosis is
recorded in the [decision log](docs/10-decisions.md) (D-025, D-026, D-032, D-035 to D-038).

### Projection for the full 300-prompt set (not run, not a result)

The frozen set has 300 prompts, 75 per dataset; the pilot ran 40 of them. The other 260
have not been run. The table below is a **projection**: it keeps the pilot's point
estimates and shows how wide the 95 % intervals would be at 300 prompts **if** the unrun
prompts behaved like the pilot's 10 per dataset. Method: paired bootstrap, each resample
drawing 75 prompts per dataset from that dataset's measured pilot prompts
(`bench/reporting/project_n.py`, the benchmark's 2,000 resamples and seed).

| Projected, n = 300 | Quality [projected 95 % CI] | vs always-GPT-4o [projected 95 % CI] |
|---|---|---|
| Always GPT-4o | 0.863 [0.841, 0.884] | — |
| V1 | 0.888 [0.867, 0.909] | +0.026 [+0.013, +0.038] |
| V2, stricter verifier | 0.823 [0.792, 0.851] | −0.039 [−0.060, −0.021] |

- **What it says:** at 300 prompts the intervals would be about ±0.02–0.03 instead of
  ±0.08–0.10, narrow enough to separate the policies, *if* the pilot's results held.
- **What it cannot say:** whether they hold. Ten prompts per dataset cannot represent the
  other 65, so these intervals are too narrow, and V2's verifier cutoff was tuned on the
  pilot prompts, which flatters V2. Only the real run can confirm or overturn the pilot.
- **Cost to run the other 260 prompts:** about **$0.90** at the pilot's billed cost per
  prompt (GPT-4o $0.31, V1 $0.38, V2 $0.22, judging included). Not yet run.

## Docs

Start with **[context.md](context.md)**, one page that orients you.

| | |
|---|---|
| [docs/](docs/README.md) | Full design: architecture, estimator, tiers, confidence, benchmark, contracts, decisions |
| [docs/10-decisions.md](docs/10-decisions.md) | Every design decision and every benchmark result |
| [CLAUDE.md](CLAUDE.md) · [.agents/](.agents/README.md) | Working instructions for AI coding agents |

## Stack

Python 3.11+ · pydantic v2 · FastAPI · httpx · LightGBM · ONNX Runtime · OpenRouter ·
TypeSafe Jev · React 19 + React Flow + Vite · Docker · Google Cloud Run · pytest · ruff · mypy
