# Benchmark pilot results (D-037, D-038)

Live runs on prompts from GSM8K, ARC-Challenge, TruthfulQA and Natural Questions (public
datasets outside SPROUT). Copied from `runs/` (not in git) on 2026-12-08.

| Folder | Run | Policies |
|---|---|---|
| `gpt4o-v1-v2lenient/` | `bench-public-pilot-20261207T130607Z` | always GPT-4o, V1, V2 with the lenient Jev cutoff |
| `v2-strict/` | `bench-public-pilot-v2strict-20261207T131940Z` | V2 with the stricter Jev cutoff (D-038) |

- `report.md` / `report.json`: the summary tables, with 95 % bootstrap intervals.
- `scores_regraded.jsonl` / `scores.jsonl`: one row per answer, with the answer, its score,
  tier path, cost and latency. The first run's answers were regraded after a letter-grader
  fix (D-037); only two V1 ARC answers changed.
- `sample.jsonl`: the prompts, with their reference answers and grading method.
