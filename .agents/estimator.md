# Estimator (risk, tools, tier odds)

## What lives here

| Where | What |
|---|---|
| `src/neuroroute/pipeline/estimator/base.py` | Protocols: `RiskAssessor`, `ToolPredictor`, `TierSuccessEstimator`, `VisionRouter`, `PrefetchPlanner`. |
| `pipeline/estimator/heuristic.py` | V0 rules + nearest hand-written examples (`config/base/risk_examples.yaml`, `tool_examples.yaml`, `lexicon.yaml`). Risk and tool detection in V1. |
| `pipeline/estimator/trained.py` + `src/neuroroute/artifacts/` | V1: the trained LightGBM router served from the neutral artifact under `artifacts/heads/neutral/<run>/`. |
| `pipeline/estimator/jev.py` | V2: one Jev call per request feeds risk, tools and tier odds (D-036). |
| `pipeline/planner/tiers.py` | Turns the verdict into a tier (first match wins; rules in its docstring). |
| `training/` | Everything that builds the V1 router (see below). Not shipped. |

## Training pipeline (V1)

```
training/data/prepare_sprout → data/clean → features/embed → models/train_lgbm
  → export/export_router → export/verify_router_export → artifacts/heads/neutral/<run>/
```
Config: `training/configs/sprout_tier.yaml`. Caches in `training/cache/` (git-ignored).
`src/` never imports `training/`: features are *ported* to `artifacts/features.py`, and
`verify_router_export` checks both give identical probabilities. Change one, change both.

Finished studies (tuning, ceiling, kNN, post-gen, laya/startlux) are in
`training/experiments/` with a README mapping each to its decision.

## Decisions that look like bugs

- Risk and difficulty are separate axes; risk is checked first (D-003).
- A failed or low-confidence estimate routes **up**, never down (D-004); a failed
  estimator raises and the orchestrator sends the request to T3.
- Jev is not an encoder and returns no embeddings (D-002).
- The old "Jev" router numbers (D-030) came from local stand-ins; see D-033. Never cite
  them as Jev.
- Thresholds (a, b, risk cut-offs) live in `config/base/thresholds.yaml` and
  `jev_router.yaml`, tuned on calibration data; never in code.

## Principles that are easy to break

- **Every output carries a confidence** (`Graded[T]`); the planner routes on it and low
  confidence routes up. Never emit a bare label.
- **Hand features stay.** Length, maths notation, options, code: cheap and informative
  for a small model; the router concatenates them to the embedding (`features/features.py`,
  ported to `src/neuroroute/artifacts/features.py`).
- **Calibration is a required step.** Raw classifier probabilities are overconfident;
  heads are calibrated (isotonic) on the calibration split and the thresholds are chosen
  there, never on eval.
- **Split discipline:** train / calibration / selection / eval are fixed. Training and
  threshold tuning never touch eval; prompts used for tuning are excluded from reported
  comparisons (e.g. `tuning_pilot40.json`).
- **Jev's question wording is a hyperparameter**: it lives in `config/base/jev_*.yaml`,
  is changed against measurements, and each change is recorded. Never inline it.
- **Vendor numbers are not evidence** (D-012): only our own measurements of Jev or any
  model go into results.

## Definition of done

- [ ] Implements the estimator-stage protocol and passes the same tests as the other versions
- [ ] Failure path tested: a raise routes the request up (to T3), never down
- [ ] A span wraps every estimator call, with its latency visible
- [ ] Thresholds, criteria strings and hyperparameters in config, not code
- [ ] For a new router: AUC and calibration reported per head on eval, run id recorded,
      and `verify_router_export` passes

## Testing

`tests/unit/test_heuristic_detectors.py`, `test_artifacts.py`, `test_v2_jev.py`,
`test_planner_tiers.py`; `tests/router_fixture.py` builds a tiny router. Detector
accuracy on the labelled subsets: `python -m bench.runners.eval_detectors`.
