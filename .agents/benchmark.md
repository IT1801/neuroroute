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

## Testing

`tests/unit/test_bench.py`, `test_exact_grading.py`; `tests/golden/` replays SPROUT end
to end (`make test-all`).
