# Experiment results

| Comparison | Evaluation questions | Download or inspect |
|---|---:|---|
| Qwen3 base, 1k adapter and 5k adapter | 318 course-test | [Metrics for all nine conditions](colab-main-2026-11-08/main-audit/metrics.csv) · [Question-by-question gains and losses](colab-main-2026-11-08/main-audit/paired_transitions.csv) · [Run record](colab-main-2026-11-08/README.md) |
| Qwen3 development pilot | 100 validation | [Pilot scores and training settings](colab-2026-11-08/pilot/audit.md) |
| Local Qwen2.5 and SmolLM2 baselines | 318 course-test | [Six baseline scores](../docs/analysis/final-test-318/six-group-summary.csv) · [Alias-only oracle replay](alias-only-oracle/scores.csv) |
| Kev with a fixed Qwen2.5 reader | 30 validation | [Per-question scores across all variants](../docs/experiments/04-kev-development/qa_scores.csv) · [Accuracy, latency and call counts](../docs/experiments/04-kev-development/SEMANTIC_TESTS.md) |

The two course-test comparisons reuse the same 318 questions. The Kev variants also share their 30 questions. Each row in the paired tables is an observation for a particular model, condition or comparison. [Recompute the scores on CPU](../docs/reproduction-guide.md)
