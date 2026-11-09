# Completed main 5k QLoRA results

Completed and independently audited on 9 November 2026. The directory retains the
original run-start date; the final 35 updates continued from Colab checkpoint 590
on Kaggle. All 625 updates succeeded, zero were skipped, and the final comparison
contains 2,862 predictions: 318 course-test questions x 3 conditions x 3 versions.

| Version | Condition | EM (%) | F1 (%) |
|---|---|---:|---:|
| base | closed_book | 41.51 | 47.86 |
| base | rag | 78.93 | 84.92 |
| base | oracle | 83.96 | 89.58 |
| pilot_1k | closed_book | 44.34 | 49.43 |
| pilot_1k | rag | 84.91 | 88.27 |
| pilot_1k | oracle | 88.68 | 91.73 |
| main_5k | closed_book | 39.31 | 44.22 |
| main_5k | rag | 84.91 | 88.00 |
| main_5k | oracle | 87.11 | 91.00 |

RAG EM improves by 5.97 percentage points for 5k versus base (paired 95% CI
[+1.57,+10.39]); the 1k adapter has the same EM and slightly higher F1. The 5k and
1k recipes differ in context construction, so the comparison does not isolate
training-set size. The 318 test questions were historically inspected and reused.

Read the [full result note](../../docs/experiments/03-main-5000/COLAB_MAIN_RESULTS.md),
[compact audit](main-audit/audit.md), [unrounded metrics](main-audit/metrics.csv),
[paired transitions](main-audit/paired_transitions.csv), and
[native recovery verification](native-recovery-verification.json).
The compact audit only attests binary hashes; the separate native verification
rehashes the actual 62-file archive locally. Neither establishes local tensor
state equality or a fresh-VM restore from that final archive.

The [original compact archive](exports/triviaqa-main-compact-results.zip) is
502,266 bytes, SHA256
`78ef31fd86a3be4c866da5c3a03a7b642c5f9e83605d0e8cabd4fe7d1a261ee6`.
`main-audit/raw/` preserves all 44 original JSON/JSONL/CSV evidence files and
`main-audit/audit.json` contains independently recomputed analyses. The private
991 MB native archive, model weights and optimizer/scaler/RNG binaries are
excluded from GitHub. Their checksum is in the native verification metadata.

Reproduce the compact audit from the repository root with a fresh destination:

```bash
.venv/bin/python scripts/audit_colab_main_results.py \
  --archive results/colab-main-2026-11-08/exports/triviaqa-main-compact-results.zip \
  --bundle-zip output/colab-main-5000/triviaqa_colab_main_5000_bundle.zip \
  --output-dir /tmp/triviaqa-main-audit-replay \
  --migration-mode
```

Use the [Colab main notebook](../../notebooks/03_colab_qlora_main.ipynb) for the
original 5k workflow and the [Kaggle continuation notebook](../../notebooks/04_kaggle_qlora_resume_590.ipynb)
for the frozen 590-to-625 continuation. The result audit does not execute GPU
training. The report, poster and presentation still require final integration.
