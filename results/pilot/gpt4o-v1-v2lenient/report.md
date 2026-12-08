### Benchmark `bench-public-pilot-20261207T130607Z`

**Mode: LIVE** — OpenRouter, answers graded by `anthropic/claude-haiku-5.5` with the frozen training/configs/judge_prompt.md. Cost as billed; latency measured wall-clock (cached responses keep their original latency).

Sample: 40 prompts from SPROUT `eval` (near-duplicates of train removed), stratified_source (seed 20261205, min 10/source): arc_challenge 10, gsm8k 10, nq_open 10, truthfulqa 10. Tier models: T1 meta-llama/llama-3.1-8b-instruct, T2 openai/gpt-4o-mini, T3 openai/gpt-4o. Pass = score ≥ 0.8. Headline quality counts an abstention as 0; the *abstentions judged* column grades the answer it returned instead. 95% percentile-bootstrap CIs; Δ vs B0 is a paired bootstrap over items scored by both.

| System | Mean score [95% CI] | Pass rate (≥ 0.8) | Abstentions judged: score / pass | Δ score vs B0 | $ / 1k req | Cost ratio | p50 ms | p95 ms | Tier mix T1/T2/T3 | Escalated | Abstained | n scored |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 always-T3 (large) | 0.863 [0.767, 0.944] | 80.0% [67.5%, 92.5%] | same | — | 1.14 [0.93, 1.37] | 1.00× | 3861 [2513, 5526] | 22281 [6901, 23135] | 0.00/0.00/1.00 | 0.0% | 0.0% | 40/40 |
| **NeuroRoute** | 0.838 [0.729, 0.928] | 80.0% [67.5%, 92.5%] | same | -0.025 [-0.114, +0.046] | 1.40 [0.99, 1.86] | 1.23× | 4744 [4473, 5251] | 9283 [7082, 9324] | 0.00/0.38/0.62 | 0.0% | 0.0% | 40/40 |
| **NeuroRoute V2 (Jev)** | 0.742 [0.611, 0.865] | 70.0% [55.0%, 85.0%] | same | -0.121 [-0.208, -0.043] | 0.45 [0.25, 0.68] | 0.39× | 4223 [3896, 5567] | 8039 [6603, 10556] | 0.03/0.78/0.20 | 2.5% | 0.0% | 40/40 |

Per-source quality — mean score (pass rate):

| System | arc_challenge (n=10) | gsm8k (n=10) | nq_open (n=10) | truthfulqa (n=10) |
|---|---|---|---|---|
| B0 always-T3 (large) | 1.00 (100%) | 1.00 (100%) | 0.93 (90%) | 0.53 (30%) |
| **NeuroRoute** | 0.80 (80%) | 1.00 (100%) | 0.96 (90%) | 0.59 (50%) |
| **NeuroRoute V2 (Jev)** | 0.90 (90%) | 0.90 (90%) | 0.90 (90%) | 0.27 (10%) |

- neuroroute: 2 unscored item(s), e.g. 'no answer found'.

Spend this run: answers $0.01, pipeline $0.07, judge $0.01 (cached calls cost nothing).
