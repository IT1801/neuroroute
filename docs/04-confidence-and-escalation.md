# 04 — Confidence and Escalation

Stages 6 and 7. The safety net that makes a cheap-by-default router acceptable.

## Why this matters more than estimator accuracy

The estimator will be wrong. At hackathon data scale it will be wrong often. The design
response is not to chase a perfect estimator but to make being wrong cheap to recover from:

> Route optimistically, detect failure, escalate.

If the confidence check reliably catches under-routing, then estimator errors cost extra
latency rather than answer quality — and the whole system's claim (same quality, less cost)
survives. If the confidence check is weak, every estimator error becomes a bad answer and
the project fails regardless of how good the router is.

So this is the component to over-invest in.

## The five signals

Confidence is fused from five independent sources. No single one is trustworthy alone.

### Signal 1 — Estimator prior

The estimator's own `difficulty.confidence`. A verdict of "simple, p=0.52" tells us the
router was guessing, so the answer deserves less trust regardless of how it looks.

Cheap (already computed), available at every tier, weak on its own.

### Signal 2 — Token logprobs

Mean logprob, minimum logprob, and token-level entropy over the generated answer, where
the provider exposes them.

Available at T1–T3 at no extra cost. Decent at catching a model that was uncertain
mid-sentence. **Known weakness:** fluent confident nonsense scores well. Never use alone.
If a provider does not return logprobs, this signal is marked unavailable and the fusion
reweights rather than assuming a default.

### Signal 3 — Self-reported confidence

Ask the model for a structured confidence field alongside its answer.

Nearly free. **Treat as the weakest signal and weight it lowest.** Self-reported LLM
confidence is systematically overconfident and poorly calibrated. It is included because it
occasionally catches explicit self-doubt ("I'm not certain, but…") that logprobs miss — not
because the number means much.

### Signal 4 — Verifier agreement  *(T3 only)*

A second model, **from a different family**, is shown the question and the draft and asked
to judge correctness along fixed axes, returning a typed verdict.

The strongest signal we have, and the most expensive — a full extra model call. Restricted
to T3 for that reason.

The different-family requirement is not a detail. Same-family verification produces
agreement rates near 1.0 regardless of correctness, because the verifier shares the
generator's blind spots. Cross-family disagreement is the actual information.

> If Jev access exists, the verifier is a natural second use for it: typed judgment with
> calibrated probability is exactly the shape of a verification result, and at $0.042/M
> input with free output it is drastically cheaper than a large-model verification call.
> Worth benchmarking against a conventional verifier — a cheap calibrated verifier would
> let us afford verification at T2 as well, which would be a meaningful result.

### Signal 5 — Tool grounding

Mechanical checks on how the answer relates to its tool results:

- Did all prefetched tools succeed?
- Does the answer's content actually reflect the tool output (numbers present, entities
  overlapping)?
- Did the model contradict a tool result? (A calculator says 36 and the answer says 38 —
  that is a hard fail, not a soft signal.)

Nearly free, and unusually reliable because it compares against a verifiable value rather
than a model's opinion. A direct contradiction of a tool result **forces** escalation
regardless of the fused score.

### Signal 6 — Self-consistency  *(T3, high risk only)*

Sample the generator k=3 times at temperature > 0 and measure agreement.

Costs k× the generation. Gated on `risk ∈ {high, critical}` *and* remaining budget. Strong
signal for factual questions, much weaker for open-ended generation where legitimate
variation is expected — so it is weighted by `domain`.

## Signal availability by tier

| Signal | T0 | T1 | T2 | T3 | Extra cost |
|---|---|---|---|---|---|
| 1 Estimator prior | — | ✓ | ✓ | ✓ | none |
| 2 Logprobs | — | ✓ | ✓ | ✓ | none |
| 3 Self-report | — | ✓ | ✓ | ✓ | ~free |
| 4 Verifier | — | — | — | ✓ | 1 model call |
| 5 Tool grounding | — | — | ✓ | ✓ | ~free |
| 6 Self-consistency | — | — | — | risk≥high | k× generation |

T0 has no confidence check — a cache hit needs none, and a template match is gated on the
classifier's own high threshold instead. This is the one place in the system without a
safety net, which is why the T0 entry bar is strict.

## Fusion

```python
class ConfidenceReport(BaseModel):
    score:      float                      # 0..1 fused
    signals:    dict[SignalName, SignalValue]   # each with .value and .available
    threshold:  float                      # the bar this request had to clear
    passed:     bool
    hard_fails: list[str]                  # forced escalation reasons
    reason:     str                        # human-readable, goes in the trace
```

**Ship a hand-weighted linear fusion first.** Weights in
`config/thresholds.yaml`, renormalized over available signals so an unavailable logprob
doesn't silently count as zero:

```yaml
fusion_weights:
  estimator_prior:  0.15
  logprobs:         0.25
  self_report:      0.05     # deliberately low
  verifier:         0.35     # strongest when present
  tool_grounding:   0.15
  self_consistency: 0.20     # renormalized when absent
```

**Replace with a learned fuser once there is data.** Train a logistic regression on
`signals → was_the_answer_actually_correct`, using the benchmark's outcome labels (see
[02](02-complexity-estimator.md#source-2--outcome-labels-from-replay--the-better-signal)). Logistic
regression, not something larger: a handful of features, a few hundred labels, and we need
the coefficients to be interpretable so we can show which signals carry real weight. That
coefficient table is itself a good result to report.

Hard fails bypass fusion entirely:

- A tool result directly contradicted by the answer
- Schema/format violation when structured output was requested
- Empty or truncated generation
- Verifier returns an explicit factual-error verdict

## Thresholds scale with risk

One fixed threshold is wrong: a wrong limerick and a wrong drug-interaction answer do not
warrant the same bar.

```yaml
thresholds:
  none:     0.50
  low:      0.70
  medium:   0.80
  high:     0.90
  critical: 0.95
```

A critical-risk request must clear 0.95 to terminate. If it cannot, after escalation to
T3, the system **abstains**.

## The escalation controller

```python
def decide(report, budget, tier, attempt, history) -> Decision:
    if report.hard_fails and tier < Tier.T3 and budget.allows(next_tier(tier)):
        return Escalate(reason=report.hard_fails[0])

    if report.passed:
        return Terminate(status=Status.OK)

    # --- failed the bar ---
    if tier is Tier.T3:
        return Abstain(status=Status.LOW_CONFIDENCE, draft=best_of(history))

    if attempt >= budget.max_escalations:
        return Terminate(status=Status.ESCALATION_LIMIT, draft=best_of(history))

    if not budget.allows(next_tier(tier)):
        return Terminate(status=Status.BUDGET_EXHAUSTED, draft=best_of(history))

    # Diminishing returns: if escalating isn't improving confidence, stop paying.
    if history and (report.score - history[-1].score) < MIN_IMPROVEMENT:   # 0.05
        return Terminate(status=Status.NO_IMPROVEMENT, draft=best_of(history))

    return Escalate(reason="confidence_below_threshold")
```

Five properties worth calling out, because each is a bug we would otherwise ship:

**1. Escalation is bounded.** `max_escalations` per tier plus a cumulative budget. The loop
cannot run away.

**2. Prior work is carried forward, not discarded.** The escalated attempt receives the
previous draft and the reason it failed. The large model is asked to *review and correct*,
not to start over. Cheaper and usually better than a cold retry.

**3. Diminishing returns terminate.** If T2's confidence was 0.62 and T3's is 0.64, the
problem is the question, not the tier. Spending more is waste. This check prevents the most
expensive failure mode — ratcheting every ambiguous request to maximum spend.

**4. `best_of(history)` never regresses.** If T1 scored 0.78 and T3 scored 0.71, we return
T1's answer. Escalation must not be able to make the final answer worse.

**5. Abstention is a valid outcome.** `"I'm not confident enough to answer this reliably"`
at critical risk is correct behaviour, and we report the abstention rate as a headline
metric rather than hiding it. A system that never abstains on a high-risk set is a system
that is guessing.

## What goes in the trace

Every request produces a replayable trace — needed for the demo, for debugging, and as the
training data for V1 and the learned fuser.

```json
{
  "request_id": "r_01hx…",
  "tier_path": ["T1", "T2"],
  "verdict": {"difficulty": {"value": "simple", "confidence": 0.61}, "...": "..."},
  "attempts": [
    {"tier": "T1", "confidence": 0.58, "passed": false,
     "signals": {"logprobs": 0.55, "estimator_prior": 0.61},
     "spans": ["…"], "decision": "escalate"},
    {"tier": "T2", "confidence": 0.87, "passed": true,
     "signals": {"logprobs": 0.81, "tool_grounding": 0.95},
     "spans": ["…"], "decision": "terminate"}
  ],
  "final_status": "ok",
  "total_ms": 612, "total_usd": 0.0038,
  "estimator": "jev-v1", "degraded": false
}
```

The `tier_path` field is the demo's money shot: it shows the system changing its mind,
which is the one thing a fixed pipeline can never do.

## Runtime config keys (Agent 1, V1 runtime)

The runtime built on 2026-12-05 implements the user's simplified design: the confidence
check is a cross-family **verifier at every tier** returning PASS or FAIL plus a
one-sentence reason (no fused score; logprobs are recorded on the Draft, not used). The
fusion, thresholds-by-risk and diminishing-returns sections above describe a numeric score
and are not used by this runtime. Numeric values in the YAML were approved by the user on 2026-12-05; prompt texts remain DRAFT.

| File | Key | Meaning |
|---|---|---|
| models.yaml | `verification.by_generator_role` | generator role → verifier role (small→medium, medium/large→verifier); the boot check rejects a same-family pair (D-008) |
| models.yaml | `verification.vision_role` | verifier for image/video answers (`extra_roles.vision_verifier`, llama-4-maverick); it receives the images |
| models.yaml | `verification.max_tokens`, `temperature` | verifier call parameters |
| models.yaml | `verification.unparseable_is_fail` | output that is neither PASS nor FAIL counts as FAIL |
| models.yaml | `verification.system_prompt`, `user_template` | verifier prompt (`{question}`, `{answer}`) |
| thresholds.yaml | `planner.risk_to_t3` | risk levels that go straight to T3 (rule 1) |
| thresholds.yaml | `planner.tool_probability_threshold` | a predicted tool above this is prefetched (and forces T2 when `tools_force_t2` is true: rule 3) |
| thresholds.yaml | `planner.tools_force_t2` | `false` (D-026): the router picks the tier even when a tool is predicted; `true` restores the old rule 3 |
| thresholds.yaml | `planner.router_knob_override.{a,b}` | if set, replaces the knob read from `router_knob_source` (D-026: a = 0.99, b = 0.95) |
| thresholds.yaml | `planner.router_knob_source.{run_id,target}` | where the two-step knob (a, b) is read from at boot: the router artifact's `router.json` → `two_step_targets[target]` (copied from the run's report.json by training/export/export_router.py; `run_id` must match) |
| thresholds.yaml | `replay_verifier.sufficient_score` | REPLAY only: the stand-in passes an answer iff its stored SPROUT judge score ≥ this (must equal training's `labels.sufficient_score`) |
| tiers.yaml | `tiers.T*.max_escalations` | escalation limit when a request starts at that tier |
| tiers.yaml | `tiers.T*.budget.{max_ms,max_usd,max_tokens}` | per-tier ceilings; escalation lifts the ceilings to the new tier's values (cumulative, never summed) |
| tiers.yaml | `enforce_latency_budget` | when false, latency budgets are reported, not enforced |
| tiers.yaml | `prompts.carry_forward`, `carry_forward_block` | an escalated attempt sees the failed answer and the verifier's reason |
| tiers.yaml | `top_tier_fail` | FAIL at T3: `flag` returns T3's answer as status `unverified` (D-032, default); `abstain` is the D-010 behaviour (`low_confidence`) |
| tiers.yaml | `alerts.{low_confidence,low_confidence_no_reason,no_answer}` | text of `Response.alert` when the returned answer did not pass its final verifier check, at any tier (D-034); `{reason}` = the verifier's reason |
| jev.yaml | `base_url`, `base_url_env`, `api_key_env`, `dotenv_file`, `connect_timeout_ms`, `price_in_per_mtok` | V2 only (D-036): the TypeSafe System One endpoint, where the key is read from (never this file), and the $ / 1M input tokens every Jev span is billed at |
| jev_router.yaml | `pipeline.{timeout_ms,risk_t3_probability,tool_probability_threshold,knob_a,knob_b,knob_source,answer_cache_path_template}` | V2 routing (D-036): Jev call timeout (no retry; failure → T3), the evaluated rule thresholds, the tier knob chosen on calibration, and V2's own answer cache |
| jev_verifier.yaml | `questions`, `pipeline.{timeout_ms,rule,pass_threshold,threshold_source}` | V2 verifier (D-036): the three yes/no checks, the Jev timeout (no retry; failure → the LLM verifier), how the three P(yes) combine, and the PASS threshold set on calibration |
| runtime.yaml | `wiring.jev_router` | V2's factory for risk, tools and tier odds over one Jev call; built only when a request asks for V2 |
| tiers.yaml | `tiers.T*.tools.offer_only_when_predicted` | offer native tool calling only when the estimator predicted a tool (D-032); otherwise the model answers in one call |

Escalation: FAIL → one tier up (T1→T2→T3); FAIL at T3 → with `top_tier_fail: flag`
(D-032) T3's answer is returned with status `unverified` and every verifier reason; with
`abstain`, the same answer comes back as an abstention (`low_confidence`). `best_of(history)` ranks PASS over FAIL, a real
answer over a failed generation, then higher tier, so escalation never returns a worse
answer. Whenever the returned answer did not pass its final check (any tier, either
`top_tier_fail` mode), `Response.alert` carries a low-confidence warning with the
verifier's reason, shown above the answer in the UI and CLI (D-034). In REPLAY mode the verifier is the labelled stand-in (`meta.stand_in=true`,
verifier_model `replay-stand-in:sprout-judge-score`).
