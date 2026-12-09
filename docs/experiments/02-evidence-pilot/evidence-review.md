# Evidence review sample

Before fine-tuning, 24 questions were selected from the first 100 validation questions to examine why a retrieved passage or generated answer could contain a gold alias while still producing an Exact Match error. Selection used the saved local Qwen2.5 baseline predictions.

| Screening group | Questions in the 100-question slice | Sampled |
|---|---:|---:|
| Exact answer | 38 | 6 |
| Non-exact answer containing an accepted alias | 22 | 6 |
| Non-exact answer without an alias, with an alias in the context | 18 | 6 |
| Non-exact answer without an alias in either answer or context | 22 | 6 |

The selection was deterministic within each group. The resulting sample has equal group sizes, so its proportions differ from those in the original slice. The review fields were left unannotated. The published QLoRA runs used lexical evidence labels. [Review sample](review-queue.csv) · [Selection rules](triage-manifest.json) · [Completed pilot](COLAB_RESULTS_2026-11-08.md)
