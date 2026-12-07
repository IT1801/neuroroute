# Benchmark

## What lives here

| Folder | Holds |
|---|---|
| `bench/core/` | Types (`contracts`), config (`settings`, reads `config/environments/bench.yaml`), per-run state (`env`), bootstrap CIs (`stats`), the SPROUT sample (`dataset`). |
| `bench/runners/` | `run` (entry point), `pipeline` (seam to `src/`), `live` (OpenRouter with cache + spend cap), `judge`, `eval_detectors`. |
| `bench/baselines/` | B0 always-T3, B1 always-T1, B2 random cost-matched. |
| `bench/scoring/` | Exact match for GSM8K numbers and ARC letters. |
| `bench/reporting/` | `metrics`, `report` (markdown tables), `charts`, `spotcheck` (judge vs human). |
| `bench/datasets/` | `build_public.py` and the **frozen** public set `public/public_eval_300.jsonl` (D-037). |

Output goes to `runs/bench-<name>-<timestamp>/` (git-ignored): `report.json`,
`scores.jsonl`, `sample.jsonl`, spans.

## Running

```bash
make bench                                                     # replay, free
python -m bench.runners.run --mode live --items bench/datasets/public/public_eval_300.jsonl \
  --exclude bench/datasets/public/tuning_pilot40.json --systems B0_always_T3,neuroroute,neuroroute_v2 \
  --max-usd <cap> --chunk 20                                    # live, paid
python -m bench.reporting.report runs/bench-<...>/report.json  # tables
```
Live runs cost money: estimate first (`per_prompt_usd_est` in `bench.yaml`), always set
`--max-usd`, and get approval before spending.

## Rules

- `bench/` imports the package as an external consumer, never the reverse; `src/` only
  names `bench.runners.pipeline.PipelineBinding` in a docstring.
- Never rebuild or edit the frozen public set. Prompts used for tuning
  (`tuning_pilot40.json`) are excluded from the comparison that counts.
- Report confidence intervals and bad results as they are; diagnose with the table in
  [docs/08](../docs/08-benchmark-plan.md#interpreting-bad-results). Never cite vendor
  figures as ours (D-012).
- Replay latency is **estimated**, and every table says so.

## What the numbers have to show

- **B2 (cost-matched random router) is the baseline that can sink the project.** It keeps
  NeuroRoute's tier mix and randomises which request gets which tier. Not beating B2
  means the estimator adds nothing.
- **Per-source quality, always.** Matching B0 on average while losing badly on one
  source (e.g. high-risk or TruthfulQA) is a bad result wearing a good average.
- **Escalation is the safety net:** report how often it fires and whether escalated
  answers actually improved.
- **The cost–quality scatter** (`reporting/charts.py`): NeuroRoute must sit up and left
  of B0.

## Experimental hygiene

- Fixed seeds; config, git SHA and seed recorded in each run's `report.json` / `meta.json`.
- Bootstrap 95 % CIs on everything; paired deltas against B0. Differences inside the CI
  are noise.
- The judge (Claude Haiku) is a different family from every generator and verifier, sees
  question, reference and answer but never which system wrote it, and uses the frozen
  `training/configs/judge_prompt.md`. Judge–human agreement: `reporting/spotcheck.py`.
- Count discarded speculative work: those spans are real money.
- Live answers are cached; a rerun of the same prompt costs nothing.

## Definition of done for a reported run

- [ ] Every policy ran on the same items (paired); skipped policies listed with a reason
- [ ] CIs on quality, cost and latency; replay latency marked as estimated
- [ ] Tuning prompts excluded from the comparison
- [ ] Result and diagnosis recorded in docs/10, good or bad

## Testing

`tests/unit/test_bench.py`, `test_exact_grading.py`; `tests/golden/` replays SPROUT end
to end (`make test-all`).
