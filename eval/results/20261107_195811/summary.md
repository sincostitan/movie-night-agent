# Eval 20261107_195811: 30 cases, LLM ollama/qwen3.5:9b, judge ollama/qwen3:4b-instruct

| system | requests | picks | violation_rate | disclosed_relaxation_rate | title_halluc_rate | quote_halluc_rate | relevance_mean | outcome_accuracy | conflict_recall | extraction_acc | followup_ok_rate | retry_rate | llm_calls_mean | tokens_mean | latency_p50_s | latency_p95_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| agent | 30 | 93 | 0.0 | 0.022 | 0.0 | 0.0 | 4.01 | 1.0 | 0.857 | 0.928 | 1.0 | 0.167 | 2.4 | 5942 | 58.9 | 73.7 |
| agent_no_verifier | 30 | 97 | 0.0 | 0.0 | 0.0 | 0.041 | 4.15 | 1.0 | 0.857 | 0.928 | 1.0 | 0.0 | 2.33 | 5887 | 36.0 | 62.4 |
| baseline | 30 | 108 | 0.463 | 0.0 | 0.037 | 1.0 | 3.82 | 0.867 | – | – | 1.0 | 0.0 | 1.23 | 643 | 18.7 | 27.9 |
