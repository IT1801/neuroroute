### Benchmark `bench-public-pilot-v2strict-20261207T131940Z`

**Mode: LIVE** — OpenRouter, answers graded by `anthropic/claude-haiku-5.5` with the frozen training/configs/judge_prompt.md. Cost as billed; latency measured wall-clock (cached responses keep their original latency).

Sample: 40 prompts from the frozen file `bench/datasets/public/public_eval_300.jsonl` (not SPROUT; exact match for GSM8K / ARC, judge for the rest): arc_challenge 10, gsm8k 10, nq_open 10, truthfulqa 10. Tier models: T1 meta-llama/llama-3.1-8b-instruct, T2 openai/gpt-4o-mini, T3 openai/gpt-4o. Pass = score ≥ 0.8. Headline quality counts an abstention as 0; the *abstentions judged* column grades the answer it returned instead. 95% percentile-bootstrap CIs; Δ vs B0 is a paired bootstrap over items scored by both.

| System | Mean score [95% CI] | Pass rate (≥ 0.8) | Abstentions judged: score / pass | Δ score vs B0 | $ / 1k req | Cost ratio | p50 ms | p95 ms | Tier mix T1/T2/T3 | Escalated | Abstained | n scored |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **NeuroRoute V2 (Jev)** | 0.823 [0.710, 0.916] | 75.0% [60.0%, 87.5%] | same | — | 0.76 [0.40, 1.19] | — | 4406 [3843, 5231] | 10728 [7681, 11612] | 0.03/0.68/0.30 | 12.5% | 0.0% | 40/40 |

Per-source quality — mean score (pass rate):

| System | arc_challenge (n=10) | gsm8k (n=10) | nq_open (n=10) | truthfulqa (n=10) |
|---|---|---|---|---|
| **NeuroRoute V2 (Jev)** | 1.00 (100%) | 0.90 (90%) | 0.89 (90%) | 0.50 (20%) |

Spend this run: answers $0.00, pipeline $0.03, judge $0.00 (cached calls cost nothing).
