# 01 — System Architecture

## The seven stages

The brief's pipeline, implemented literally. Each arrow is a typed object; each box is a
module with one public entry point.

```
                        ┌──────────────────────────────────────────┐
  text / image / audio  │                                          │
  ───────────────────►  │  1. INGEST                               │
                        │     normalize → Request envelope         │
                        │     modality detection, token count      │
                        └────────────────┬─────────────────────────┘
                                         │ Request
                        ┌────────────────▼─────────────────────────┐
                        │  2. SIGNALS            (<5 ms, local)    │
                        │     length, language, risk lexicon,      │
                        │     cache probe, syntactic markers       │
                        └────────────────┬─────────────────────────┘
                                         │ Signals
                        ┌────────────────▼─────────────────────────┐
                        │  3. COMPLEXITY ESTIMATOR                 │
                        │     V0 heuristic │ V1 Jev │ V2 own heads │
                        └────────────────┬─────────────────────────┘
                                         │ ComplexityVerdict
                        ┌────────────────▼─────────────────────────┐
                        │  4. PLANNER  (graph generation)          │
                        │     verdict → tier → ExecutionPlan DAG   │
                        │     + Budget allocation                  │
                        └────────────────┬─────────────────────────┘
                                         │ ExecutionPlan + Budget
                        ┌────────────────▼─────────────────────────┐
                        │  5. EXECUTOR                             │
                        │     async DAG runner                     │
                        │     model nodes │ tool nodes │ verifier  │
                        │     emits a Span per node                │
                        └────────────────┬─────────────────────────┘
                                         │ Draft + Spans
                        ┌────────────────▼─────────────────────────┐
                        │  6. CONFIDENCE CHECK                     │
                        │     fuse signals → ConfidenceReport      │
                        └────────────────┬─────────────────────────┘
                                         │ ConfidenceReport
                        ┌────────────────▼─────────────────────────┐
                        │  7. ESCALATION CONTROLLER                │
                        │     terminate │ re-plan at higher tier   │
                        │     │ abstain                            │
                        └──────┬───────────────────────┬───────────┘
                               │                       │
                      ┌────────▼────────┐     ┌────────▼─────────┐
                      │ Response        │     │ back to stage 4  │
                      │ + Trace         │     │ (bounded loop)   │
                      └─────────────────┘     └──────────────────┘
```

The loop from 7 back to 4 is the only cycle in the system. It is bounded by
`Budget.max_escalations` (default 2) and by remaining cost/time budget. See
[04 — Confidence and Escalation](04-confidence-and-escalation.md).

## Stage contracts

Full type definitions live in [09 — Data Contracts](09-data-contracts.md). The summary:

| Stage | Input | Output | Target budget |
|---|---|---|---|
| 1 Ingest | raw HTTP body | `Request` | < 2 ms |
| 2 Signals | `Request` | `Signals` | < 5 ms |
| 3 Estimator | `Request`, `Signals` | `ComplexityVerdict` | V0 < 1 ms · V1 70–500 ms · V2 < 15 ms |
| 4 Planner | `ComplexityVerdict` | `ExecutionPlan`, `Budget` | < 1 ms |
| 5 Executor | `ExecutionPlan`, `Budget` | `Draft`, `list[Span]` | tier-dependent |
| 6 Confidence | `Draft`, `Spans`, `Verdict` | `ConfidenceReport` | < 10 ms (no extra model call at T0–T2) |
| 7 Escalation | `ConfidenceReport`, `Budget` | `Response` or re-plan | < 1 ms |

**The estimator's latency is the central architectural risk.** The brief's easy-tier budget
is 120 ms end to end. V1 (Jev) is a network call that TypeSafe's own blog puts at
70–500 ms. At the top of that range the router alone is 4× the whole budget. Three
mitigations, all in the design rather than bolted on:

1. **Tier 0 bypasses the estimator entirely.** A cache hit or a high-confidence cheap
   signal gate answers without ever calling stage 3.
2. **Speculative parallel execution.** For requests the signal gate marks *probably easy*,
   fire the small model and the estimator concurrently; if the verdict comes back "easy",
   the small model's answer is already in hand and we cancel nothing. If it comes back
   "hard", we discard the small answer and re-plan. We pay for one wasted small call to
   save the estimator's latency on the common path.
3. **Measure before committing.** Milestone V1-M0 in [07](07-version-plan.md) is a
   latency probe against the real Jev API. If measured p95 exceeds ~60 ms we route the
   easy tier around V1 permanently and keep V1 only for T2/T3 decisions, where a 500 ms
   router is affordable against a 2.5 s budget.

## Component inventory

The brief needs "at least 3 computational components." We have substantially more, and
they fall into four kinds.

### Model nodes

| Role | Used by | Notes |
|---|---|---|
| `tiny` | T0 reflex | Intent/template classification, or a local sentence model |
| `small` | T1 | Fast, cheap chat model. The workhorse. |
| `medium` | T2 | Tool-use capable, better instruction following |
| `large` | T3 | Strongest reasoning model available |
| `verifier` | T3 | **A different model family than the generator**, deliberately |

The verifier must not be the same model as the generator. A model checking its own work
agrees with itself; cross-family disagreement is the signal we actually want. Concrete
choices are deferred to [10 — Decisions](10-decisions.md#open-questions) because they
depend on which API keys the team has.

### Tool nodes

Tools are the replacement for a RAG subsystem. See
[03](03-routing-tiers-and-tools.md#the-tool-catalogue) for the catalogue. Minimum set for
the demo: `calculator`, `clock`, `web_search`, `doc_search`, `http_get`.

### Judgment nodes

The complexity estimator (stage 3) and the confidence scorer (stage 6). V1 makes the
estimator a hosted model call; V2 makes it a local neural forward pass. Either way it is a
real computational component, not an if-statement.

### Modality nodes

| Node | Trigger | Output |
|---|---|---|
| `vision` | `Request.modality` contains image | caption / OCR text merged into the prompt |
| `audio` | `Request.modality` contains audio | transcript merged into the prompt |

Both run *before* the estimator when present, because the estimator needs text to judge.
This means multimodal requests have a latency floor above the easy tier by construction —
a known and acceptable consequence.

#### Ingest and modality implementation (added with the ingest stage)

Code: `src/neuroroute/pipeline/ingest/` (stage entry `LocalIngestor.ingest()` in
`normalize.py`, output `IngestResult` in `base.py`) and the vision router
`src/neuroroute/pipeline/planner/vision.py` (`RuleVisionRouter`). Config:
`config/base/modality.yaml`. Numeric values there were approved by the user on 2026-12-05.

**Merge wiring (2026-12-05).** The orchestrator sees ingest through
`core/contracts/ingest.py` (`texts`, `images`, `last_node`); Agent 3's richer `IngestResult`
stays internal. The one mapping is `pipeline/ingest/adapter.py:to_core_result` (OCR text ->
source `ocr`, audio/video transcripts -> `asr`, drop/partial notes -> `other`, labelled
`attachment <n>`), wrapped by `CoreIngestor`. Factories `build_ingestor` /
`build_vision_router` in `api/deps.py`, wired in `runtime.yaml`. ASR (faster-whisper) is the
optional `media` extra.

**Detection is deterministic.** Attachment bytes are sniffed by magic number (the caller's
declared mime/modality is recorded but never trusted); containers (mp4/mov/webm/mkv/ogg)
are probed with `ffprobe` and become VIDEO if they have a real video stream (cover art
does not count), else AUDIO.

**URI attachments and media links.** Image/video URLs in the request text (by file
extension) and attachments given by `uri` are downloaded by `HttpMediaFetcher`
(`src/neuroroute/providers/fetch/http_media.py`, protocol in `providers/fetch/base.py`),
then go through the same sniff → OCR / vision / video / audio paths. Only `http`/`https`
are allowed; `file://`, bare local paths and other schemes are rejected. Each download has
a `media_fetch` span (`meta.node = modality`), a timeout bounded by the remaining budget,
and a byte cap checked on Content-Length and while streaming. Media are numbered
attachments first, then links in order of appearance.

*SSRF guard.* The fetcher resolves the host itself and rejects it if **any** resolved
address is non-global or multicast (private, loopback, link-local incl.
169.254.169.254, shared 100.64/10, unspecified, IPv6 ULA/link-local, IPv4-mapped IPv6).
It then connects to the checked IP, sending the original name in `Host` and as the TLS
SNI / certificate hostname (httpcore `sni_hostname`), so DNS is consulted once per hop
and a rebinding answer cannot slip in between check and connect. Redirects are followed
manually (≤ `max_redirects`) and every hop is re-checked. Environment proxies are
ignored (`trust_env=False`), since a proxy would resolve the name itself.
*Retries:* up to `max_retries` more attempts with full jitter
(`U(0, retry_backoff_base_ms·2^k)`), on connection errors and HTTP 5xx only.

**Failures drop the item, not the request.** An attachment or link that cannot be used
(unsupported, too large/long, download failed, rejected scheme, tool failure, timeout, or
beyond `max_attachments`) is dropped: it is listed in `IngestResult.failures`, a note
(`text_labels.failed`) is appended to `extracted_text` so the model is told, the failing
step's span is `ok=False`, and the `ingest` span lists it under `meta.dropped`. The stage
raises `NoUsableInputError` only when no item was usable and the request has no other
text (link URLs removed).

**Partly used items.** Audio/video longer than `asr.max_audio_duration_s` /
`video.max_duration_s` is not rejected: only the first N seconds are used (ffmpeg `-t`
for keyframes and audio decode), `DetectedMedia.truncated` is set and a
`text_labels.truncated` note is added. If a video's sound-track transcription fails, its
keyframes are still used and a `text_labels.asr_failed` note is added. Both appear in
`IngestResult.warnings` and the `ingest` span's `meta.warnings`.

| Input | Path | Route | Models it may reach |
|---|---|---|---|
| Image that is mostly text, OCR confident | Tesseract OCR (local CLI, TSV) | TEXT: text joins the prompt | T1–T3 |
| Mostly-text image with mean OCR confidence < `ocr.min_mean_conf_for_text` | re-encoded JPEG data URL | VISION | T2 / T3 |
| Other image | re-encoded JPEG data URL | VISION | T2 `gpt-4o-mini` / T3 `gpt-4o` |
| Video | ffmpeg scene keyframes (+ faster-whisper on the sound track if speech) | VISION | T2 / T3 |
| Audio | faster-whisper `base` (local CPU) | TEXT: transcript joins the prompt | T1–T3 |

**"Mostly text" test.** One tesseract run per image gives words, confidences and boxes.
The image is mostly text when, counting only words with confidence ≥
`ocr.min_word_conf`, there are ≥ `ocr.mostly_text_min_words` of them **and** their boxes
cover ≥ `ocr.mostly_text_min_coverage` of the image area. Tesseract's mean word
confidence is kept as a signal (`OcrSignal.mean_word_conf`); if it is below
`ocr.min_mean_conf_for_text` the OCR text is not trusted and the image takes the VISION
route instead (`OcrSignal.used_as_text = false`). Photos pay one OCR pass too.

**Keyframes.** ffmpeg `select=eq(n,0)+gt(scene,video.scene_threshold)`: the first frame
plus every scene change, at most `video.max_candidates`; if more than
`video.max_keyframes`, an evenly spaced subset is kept. ffmpeg's scene score is luma-based,
so two scenes of equal brightness may not register as a change.

**Has speech.** Audio is decoded with the ffmpeg CLI to 16 kHz mono PCM, then transcribed
with VAD on. The transcript is used only if speech after VAD ≥ `asr.speech_min_seconds`,
words ≥ `asr.speech_min_words` and the duration-weighted mean `no_speech_prob` ≤
`asr.speech_max_no_speech_prob`.

**Vision router** (`vision_router:`). Default `T2` with detail `low` (current user
decision, **pending a small live measurement** once the API key exists; it is a config
value, so changing it is a YAML edit); `T3` with detail
`high` if risk ∈ `escalate_risk_levels`, or the question matches a `keywords` group
(chart / counting / spatial; case-insensitive, whole word). T1 is rejected at config load:
the small model is text-only. Risk confidence below `uncertain_risk_confidence_below`
also routes up (D-004). Keywords are matched in the question and then in ASR transcripts
(`IngestResult.transcript_text()`, passed as `choose(..., extra_text=...)`), never in OCR
text. `client_hints[force_tier_hint]` may raise the choice to the escalated tier but
never lowers it; a lower or invalid hint is ignored and the reason says so. On the
VISION route, OCR'd images are sent as images too, with their OCR text.

**Image parts.** `IngestResult.image_parts(detail)` returns OpenAI-style
`{"type": "image_url", "image_url": {"url": <data URL>, "detail": ...}}` parts, built on
demand from one stored encoding, so the generator and the verifier reuse the same images.

**Spans** (`meta.node`): `ingest` (whole stage), `modality` (detection, image re-encode),
`ocr`, `keyframes`, `asr`; the vision router emits a `planner` span with
`meta.target_node` = `vision_medium` | `vision_large`. Every local subprocess (ffprobe,
ffmpeg, tesseract) has a timeout bounded by the remaining budget and is killed on expiry.
Whisper runs in a thread; on timeout the thread is abandoned, not stopped.

Config keys (`config/base/modality.yaml`):

| Key | Meaning |
|---|---|
| `ingest.limits.max_attachments`, `max_attachment_bytes`, `max_image_pixels` | input limits (attachments + links count together); an item over a limit is dropped |
| `ingest.detection.sniff_bytes` | header bytes read for sniffing |
| `ingest.detection.link_image_extensions`, `link_video_extensions` | what counts as a media link in text |
| `ingest.binaries.ffmpeg`, `ffprobe`, `tesseract` | executable names or paths |
| `ingest.image.max_side_px`, `jpeg_quality` | vision re-encode |
| `ingest.ocr.lang`, `psm`, `max_side_px`, `timeout_ms` | tesseract run |
| `ingest.ocr.min_word_conf`, `mostly_text_min_words`, `mostly_text_min_coverage` | mostly-text test |
| `ingest.ocr.min_mean_conf_for_text` | below this mean word confidence, a mostly-text image goes to VISION |
| `ingest.video.max_duration_s` | longer videos: only the first N seconds are used |
| `ingest.video.scene_threshold`, `max_candidates`, `max_keyframes`, `keyframe_max_side_px` | keyframe sampling |
| `ingest.video.ffprobe_timeout_ms`, `ffmpeg_timeout_ms` | subprocess timeouts |
| `ingest.asr.model_size`, `device`, `compute_type`, `cpu_threads`, `beam_size`, `vad_filter` | faster-whisper |
| `ingest.asr.max_audio_duration_s` | longer audio: only the first N seconds are used |
| `ingest.asr.timeout_ms`, `decode_timeout_ms` | ASR timeouts |
| `ingest.asr.speech_min_seconds`, `speech_min_words`, `speech_max_no_speech_prob` | has-speech rule |
| `ingest.text_labels.ocr`, `audio`, `video`, `separator` | how extracted text is labelled in `extracted_text` |
| `ingest.text_labels.failed`, `failure_reasons.*` | note added for each dropped item |
| `ingest.text_labels.truncated`, `asr_failed` | notes for partly used items |
| `media_fetch.block_non_global_addresses` | SSRF guard on/off (on) |
| `media_fetch.max_retries`, `retry_backoff_base_ms` | download retries |
| `media_fetch.allowed_schemes` | `[http, https]`; everything else is rejected |
| `media_fetch.max_bytes`, `timeout_ms`, `max_redirects`, `user_agent` | download limits |
| `vision_router.default_tier`, `default_detail`, `escalated_tier`, `escalated_detail` | the two vision choices |
| `vision_router.escalate_risk_levels` | risk levels that force the escalated choice |
| `vision_router.uncertain_risk_confidence_below` | D-004: lower risk confidence routes up; `null` = off |
| `vision_router.force_tier_hint` | `client_hints` key that may raise (never lower) the vision tier |
| `vision_router.keywords.{chart,counting,spatial}` | question keyword rules |

## Repo layout

```
neuroRoute/
├── neuroroute/
│   ├── api/
│   │   ├── app.py              FastAPI app, /route, /trace/{id}, /health
│   │   └── schemas.py          HTTP request/response models
│   ├── core/
│   │   ├── envelope.py         Request, Response, Trace
│   │   ├── budget.py           Budget, BudgetExceeded accounting
│   │   ├── errors.py           error taxonomy (see doc 06)
│   │   ├── registry.py         generic name → impl registry
│   │   └── clock.py            injectable time source (tests need this)
│   ├── signals/
│   │   ├── extract.py          stage 2
│   │   └── lexicon.py          risk keyword lists, per-domain
│   ├── estimator/
│   │   ├── base.py             ComplexityEstimator protocol
│   │   ├── heuristic.py        V0
│   │   ├── jev.py              V1
│   │   ├── trained.py          V2
│   │   └── calibration.py      temperature / isotonic fitting
│   ├── planner/
│   │   ├── tiers.py            tier definitions, loaded from config
│   │   ├── planner.py          stage 4
│   │   └── plan.py             ExecutionPlan, PlanNode
│   ├── executor/
│   │   ├── runner.py           async DAG runner, stage 5
│   │   └── nodes/              one module per node kind
│   ├── models/
│   │   ├── base.py             ModelClient protocol
│   │   └── providers/          one module per provider
│   ├── tools/
│   │   ├── base.py             Tool protocol
│   │   └── impls/              one module per tool
│   ├── confidence/
│   │   ├── scorer.py           stage 6, fusion
│   │   └── signals/            one module per confidence signal
│   ├── escalation/
│   │   └── controller.py       stage 7
│   ├── telemetry/
│   │   ├── spans.py            Span, span context manager
│   │   ├── cost.py             price table lookup
│   │   └── sink.py             JSONL writer
│   └── config/
│       ├── tiers.yaml          tier → node graph, budgets
│       ├── models.yaml         model names, prices, limits
│       ├── thresholds.yaml     confidence thresholds per risk level
│       └── tools.yaml          tool enablement and timeouts
├── bench/
│   ├── datasets/               stratified request sets + labels
│   ├── baselines/              B0 always-large … B3 oracle
│   ├── run.py                  harness entry point
│   └── report.py              tables + charts
├── training/                   V2 only
│   ├── prepare.py              logs → labelled dataset
│   ├── train_heads.py
│   └── evaluate.py
├── cassettes/                  recorded external calls, for offline replay
├── tests/
│   ├── unit/                   pure logic, no I/O
│   ├── contract/               fake providers, protocol conformance
│   └── golden/                 full pipeline against cassettes
├── docs/
├── .agents/
├── context.md
└── CLAUDE.md
```

Rationale for the shape: **every stage is its own package with a `base.py` protocol**, so
V1 and V2 of the estimator are two files behind one interface and selectable by config.
The same applies to models and tools. Nothing in `planner/` imports from `estimator/jev.py`
— it imports the protocol. See [06 — Coding Patterns](06-coding-patterns.md).

## Request lifecycle, concretely

A moderate request, `"What did our Q3 refund policy change to, and what's 15% of $240?"`:

1. **Ingest** — text only, 68 tokens. `Request(id=r_01h…, text=…, modality={text})`
2. **Signals** — no cache hit; `has_arithmetic=True`; `has_temporal_reference=True`
   ("Q3"); risk lexicon clean; length band `short`
3. **Estimator** — `difficulty=moderate (p=0.71)`, `risk=low (p=0.88)`,
   `needs_tools=[doc_search, calculator] (p=0.79, 0.93)`, `needs_verification=no (p=0.84)`
4. **Planner** — tier **T2**. Plan DAG:
   ```
   doc_search ─┐
               ├─► medium_model ─► done
   calculator ─┘
   ```
   Both tools run in parallel *before* the model turn — planner-declared prefetch, the
   mechanism that buys back the latency a tool-call round-trip would cost. Budget:
   `max_ms=600, max_usd=0.004, max_escalations=1`
5. **Executor** — tools resolve in 90 ms (parallel), model turn 310 ms. Total 400 ms.
   Four spans emitted.
6. **Confidence** — answer cites both tool results; mean logprob healthy; grounding
   signal strong → `confidence=0.86`
7. **Escalation** — `0.86 ≥ threshold(risk=low) = 0.70` → terminate. Response returned
   with trace id.

Cost: one medium-model call and two cheap tool calls. The always-large baseline would have
spent a large-model call and, lacking tools, probably got the arithmetic wrong.

## Where the stages can fail

| Failure | Stage | Handling |
|---|---|---|
| Estimator unreachable | 3 | Fall back to V0 heuristic, flag `degraded` on the trace |
| Estimator says easy, request was hard | 3 | Confidence check catches it → escalate. This is the designed-for case. |
| Estimator says hard, request was easy | 3 | Overspend. Invisible without the oracle baseline — which is why B3 exists in [08](08-benchmark-plan.md). |
| Tool timeout | 5 | Node returns typed `ToolFailure`; model told the tool failed; grounding signal drops |
| Model rate-limited | 5 | Bounded retry with jitter, then escalate tier or abstain |
| Budget exhausted mid-plan | 5 | Stop, return best draft so far with `status=budget_exhausted` |
| Confidence never clears threshold | 7 | Abstain with `status=low_confidence`. Never silently return a bad answer at high risk. |

The second row is the thesis of the whole project: the estimator is *allowed* to be wrong,
because the confidence check is the safety net. That is why we spend design effort on
confidence fusion rather than on making the estimator perfect.
