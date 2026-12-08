# Kaggle continuation and course-test evaluation

Colab completed 590 of the planned 625 optimizer updates. The team resumed the same training run on a Tesla T4 on Kaggle. The final 35 updates took about 21 minutes. All 625 updates succeeded. Evaluation then produced 2,862 predictions across the same 318 course-test questions, three evidence conditions and three Qwen3 versions.

## Reproduce the results from GitHub

For the term project, the public inputs and predictions are sufficient to recompute the nine EM/F1 pairs, the paired differences and the recorded evaluation costs. From the repository root, choose a fresh output directory and run:

```bash
python3 scripts/audit_colab_main_results.py \
  --archive results/colab-main-2026-11-08/exports/triviaqa-main-compact-results.zip \
  --bundle-zip output/colab-main-5000/triviaqa_colab_main_5000_bundle.zip \
  --output-dir output/kaggle-audit-replay \
  --migration-mode
```

Compare the resulting `metrics.csv` with the [published nine-row table](../../../results/colab-main-2026-11-08/main-audit/metrics.csv). The [results note](COLAB_MAIN_RESULTS.md) gives question-level uncertainty, runtime and limitations. The [report](../../report/project-report.pdf), [poster](../../poster/project-poster.pdf) and [oral notes](../../presentation/project-talk.md) summarize the comparison.

## Training workflow

The [Kaggle notebook](../../../notebooks/04_kaggle_qlora_resume_590.ipynb) records the historical continuation. An exact training replay needs the original saved training state held by the authors. A reader with the repository alone can run the public audit above on CPU. The [Colab guide](COLAB_MAIN_5K.md) describes the training recipe and its public input bundle.

The notebook checks compatible state before continuing training or generation. Evaluation uses the frozen question set and a separate file for the official answers. A completed compact export includes the records for all three model versions. Training and evaluation on another platform can produce different numerical results.

## Interpretation

The 5k model reached 84.91 EM and 88.00 F1 with RAG. The 1k adapter reached the same EM and 88.27 F1. The adapters differ in the construction of their training contexts as well as the number of examples. The course test had already been inspected before this evaluation.
