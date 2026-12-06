# 07 — Version Plan

Four versions. **V0 and V2 are what we submit; V1 is the differentiator; V3 is a stretch.**
Every version ships a working end-to-end system — no version is a half-built foundation
waiting on the next one.

The estimator is the only thing that changes across versions. The pipeline, tiers, tools,
confidence fusion and telemetry are built once in V0 and reused. That is the payoff of the
protocol seams in [06](06-coding-patterns.md#rule-1--protocols-at-every-seam).

| | V0 | V2 | V1 | V3 |
|---|---|---|---|---|
| Estimator | heuristics | Jev (hosted) | own encoder + heads | learned routing policy |
| Per-call cost | $0 | ~$0.00004 | $0 | $0 |
| Estimator latency | <1 ms | 70–500 ms | ~10 ms | ~10 ms |
| Offline | yes | **no** | yes | yes |
| Training data needed | none | none | yes | logged rewards |
| Risk | none | vendor access | data volume | time |
| Status | **required** | **required** | **target** | stretch |

---

## V0 — Heuristic baseline

**Purpose:** get the whole pipeline working end to end with a trivial estimator, so that
every other component is finished and tested before an external dependency is introduced.
If V2 access never materializes, V0 is still a complete, submittable system.

**Estimator:** rules over `Signals` — token count bands, arithmetic/temporal markers, risk
lexicon hits, question-word patterns. Confidences are hand-assigned constants.

### Milestones

| ID | Deliverable | Exit criterion |
|---|---|---|
| V0-M1 | `core/`, contracts, `Context`, `Budget` | Unit tests for budget math green |
| V0-M2 | Telemetry: spans, cost table, JSONL sink | A request emits a complete, costed span tree |
| V0-M3 | Model clients for `small`/`medium`/`large` + cassette layer | Replay mode works offline |
| V0-M4 | Tools: `calculator`, `clock`, `doc_search` | Each has a contract test |
| V0-M5 | Executor DAG runner with parallel prefetch | Parallel tools measurably beat sequential |
| V0-M6 | Planner + tier table + heuristic estimator | All 7 routing examples in [03](03-routing-tiers-and-tools.md#worked-routing-examples) route correctly |
| V0-M7 | Confidence fusion + escalation controller | Escalation fires on a deliberately under-routed request |
| V0-M8 | FastAPI `/route`, `/trace/{id}`, `/metrics` | End-to-end request returns a trace |
| V0-M9 | Benchmark harness + baselines B0–B3 | First cost/quality/latency table produced |

**Exit:** a measured comparison against always-large exists, however unflattering. From
V0-M9 onward every change can be evaluated instead of guessed at.

> V0-M9 before V2 is deliberate. Without a benchmark we cannot tell whether Jev improved
> routing or just added latency — and that is the central question of V2.

---

## V2 — Jev as the judgment layer

See [02 — V2](02-complexity-estimator.md#v2--jev-as-the-judgment-layer).

**Purpose:** real calibrated judgment with zero training, and a teacher that generates V1's
training data.

### Milestones

| ID | Deliverable | Exit criterion |
|---|---|---|
| **V1-M0** | **Access + latency probe** | **p50/p95 latency measured over ≥100 real calls** |
| V1-M1 | `JevEstimator` behind the protocol | Contract test suite passes identically to V0 |
| V1-M2 | `jev_questions.yaml` — the criteria strings | Routing accuracy vs. oracle beats V0 on the benchmark |
| V1-M3 | Cassette recording for all Jev calls | Benchmark reproducible offline |
| V1-M4 | V0 fallback on timeout/error, `degraded` flag | Kill the network mid-run; requests still complete |
| V1-M5 | Speculative parallel path for probably-easy requests | T1 p95 wall-clock within the 120 ms budget |
| V1-M6 | Jev as T3 verifier (if V1-M0 is favourable) | Verifier agreement correlates with correctness |

### V1-M0 is a gate, not a task

Run it **first**, before writing `JevEstimator`. It decides the architecture:

| Measured p95 | Decision |
|---|---|
| < 60 ms | Jev on all tiers including T1. Best case. |
| 60–200 ms | Jev on T2/T3 only; V0 or V1 gates the fast path. Speculative execution required. |
| > 200 ms | Jev restricted to T3 routing and verification. V1 becomes the primary estimator and jumps the queue. |
| No access granted | Skip V2 entirely. V0 → V1 directly; document the vendor-access risk in the submission. |

Each outcome is a viable project. None of them is a crisis — provided we measure early
enough to act on it. Discovering a 400 ms router the night before submission would be a
crisis.

### Risks

Carried in full in [02](02-complexity-estimator.md#risks-we-are-carrying-with-v2). The
headline: early access with a waitlist, closed hosted model, latency possibly above our
easy-tier budget. Every one is mitigated by the protocol seam plus cassettes.

---

## V1 — Our own trained estimator

See [02 — V1](02-complexity-estimator.md#v1--our-own-trained-estimator).

**Purpose:** remove the vendor dependency, cut estimator latency to ~10 ms, zero per-call
cost — and produce the best result in the submission: *a distilled student matching its
hosted teacher at a fraction of the latency.*

### Milestones

| ID | Deliverable | Exit criterion |
|---|---|---|
| V2-M1 | `training/prepare.py` — logs → dataset | ≥2000 examples with soft labels from V2 |
| V2-M2 | Outcome labels via tier replay over the benchmark set | Oracle tier label for every benchmark request |
| V2-M3 | Synthetic data for low-difficulty/high-risk | That quadrant has ≥200 examples |
| V2-M4 | V1a: frozen encoder + 6 heads | Trains in <10 min on CPU |
| V2-M5 | Per-head calibration + ECE report | ECE < 0.10 on every head |
| V2-M6 | `TrainedEstimator` behind the protocol | Contract suite passes; p95 < 15 ms |
| V2-M7 | V2 vs V1 comparison table | The table in [02](02-complexity-estimator.md#v2-vs-v1--the-comparison-the-report-needs) filled with measured numbers |
| V2-M8 | *(conditional)* V1b fine-tune for the weakest head | Only if V2-M7 shows a head is the bottleneck |
| V2-M9 | Learned confidence fuser (logistic regression) | Beats hand weights on held-out data |

### The data problem is the real risk

V1's risk is not modelling, it is **having enough labelled data**. Three sources, in order
of value:

1. **Outcome labels** (V2-M2) — ground truth for the only question that matters, but
   expensive (N × 4 tiers of inference). Compute once, cache forever.
2. **Soft labels from V2** (V2-M1) — free, covers the long tail, carries the teacher's
   calibration. Train with KL divergence against the full distribution, not the argmax.
3. **Synthetic** (V2-M3) — fills the rare dangerous quadrant. Kept in its own split so we
   can report real vs. synthetic performance honestly.

Mitigation if data runs short: shrink the heads (linear probe instead of MLP), freeze more,
and lean harder on concatenated hand-built `Signals` features. A linear probe on a good
frozen encoder plus explicit features is a strong baseline at small N, and far better than
an overfitted MLP.

**V1b is conditional.** Six separately fine-tuned models — the literal reading of "train
separate models for each" — will probably *lose* to V1a at this data scale through
overfitting, at six times the cost. Build V1a, measure, then promote a single head to a
fine-tune only if the numbers justify it. The likely candidate is risk, because risk errors
are the expensive ones.

---

## V3 — Learned routing policy *(stretch)*

**Purpose:** replace the hand-written tier table in
[03](03-routing-tiers-and-tools.md#tier-selection) with a policy learned from logged
outcomes.

Shape: contextual bandit over tiers, reward = `quality − λ·cost − μ·latency`, trained
off-policy on the traces V0–V1 have already logged. λ and μ expose the cost/quality
tradeoff as a tunable dial, which is a genuinely compelling thing to demonstrate live.

**Only start V3 if V1 is complete, benchmarked and demo-ready.** A hand-written decision
table that we can explain to a judge beats a learned policy we cannot. Auditability is
worth more than marginal accuracy in a presentation setting.

---

## Sequencing

```
V0-M1 ─ M2 ─ M3 ─ M4 ─ M5 ─ M6 ─ M7 ─ M8 ─ M9 ──┬──► V1-M0 (gate) ─ M1 … M6 ──┐
                                                 │                             │
                                   (M0 unfavourable or no access)              │
                                                 └─────────────────────────────┼──► V2-M1 … M9 ──► V3
                                                                               │
                                                                      V2 logs feed V2-M1
```

Hard ordering constraints:

- **V0-M2 (telemetry) before everything.** Untracked calls make every later number a guess.
- **V0-M9 (benchmark) before V2.** Without it, V2's value is unmeasurable.
- **V1-M0 before V1-M1.** The latency measurement determines the architecture.
- **V2 running before V2-M1.** V2 is V1's teacher.
- **V2-M2 (outcome labels) is independent** and can run in parallel with V2 — it needs only
  the tier implementations from V0, not an estimator. Start it early; it is slow.

## Submission readiness

Regardless of which version we reach, the submission must have:

- [ ] All 6 brief deliverables demonstrably satisfied ([00](00-problem-and-brief.md#required-deliverables))
- [ ] Measured headline claim: quality ≥ B0 at X% cost, Y% p95 latency
- [ ] Beats B2 (cost-matched random router) — the claim that the *estimator* adds value
- [ ] Live demo where the tier distribution visibly shifts with input difficulty
- [ ] A trace showing escalation (`tier_path: ["T1","T2"]`) — the thing a fixed pipeline cannot do
- [ ] Calibration/reliability diagram
- [ ] Known risks stated plainly, including V2's vendor dependency
- [ ] Only numbers we measured ourselves — never the vendor's self-reported figures
