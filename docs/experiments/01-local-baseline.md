# Experiment 1 — Local inference baseline

Status: completed baseline; project improvement remains open. Recorded 2 November 2026; evaluation performed 31 October 2026.

Update, 7 November: the [completed report analyses](../analysis/report-analysis-completion.md)
add full retrieval metrics and alias-conditioned QA results from the same saved
outputs. The six-page report remains an Experiment 1 draft; the final project
comparison, including the separate Colab pilot, is still being developed.

## Purpose and scope
Establish a reproducible first step for ATNLP (Edoardo Besteghi and Luka Sagolj): compare two small instruction models using only local inference on Apple Silicon. This experiment did not train or fine-tune weights, use Colab/Kaggle, or run on a remote GPU. Local SmolLM2 4-bit conversion is quantization, not training.

## Design
Prescribed splits: validation7900, training53988 (unused for training here), test318. Evidence is limited to documents associated with each question. BM25 k1=1.5,b=.75,140-word chunks/40overlap; retrieve10 and supply5. Qwen2.5-1.5B and SmolLM2-1.7B are4-bit, with native templates and a common evidence prefix fitting3072 inputtokens, greedy24 newtokens. Closedbook/RAG/lexicaloracle use the same model per comparison. Prompt and retrieval alternatives were explored on validation; legacyprompt+BM25 retained before freezing test.

## Results
| Model | Condition | EM (%) | F1 (%) |
|---|---|---:|---:|
| Qwen2.5 1.5B | Closed book |22.96|34.82|
| Qwen2.5 1.5B | RAG |57.23|68.13|
| Qwen2.5 1.5B | Oracle |65.72|75.74|
| SmolLM2 1.7B | Closed book |28.30|35.20|
| SmolLM2 1.7B | RAG |51.26|59.56|
| SmolLM2 1.7B | Oracle |27.67|44.55|

318 questions,1908 outputs,0generationerrors. Retrieval aliasRecall@1/5/10:67.92/91.19/94.03%. OfficialTriviaQA scorer used. Neither these scores nor zeroexecutionerrors imply an optimized or error-free answering system.

## Lessons and limits
RAG improves both models over closedbook, but substantial answer errors remain despite high aliascoverage. Qwen gains133 exactanswers and loses24; SmolLM2 gains103 and loses30. SmolLM2 degrades under lexicaloracle; contextlength, evidencecomposition and modelbehavior are not isolated. Question-associatedevidence, quantization, potentialpretrainingcontamination and one318questiontest limit conclusions. Lexicaloracle is not a strictupperbound.

## Preserved artifacts
- [Frozen protocol](../protocols/final-evaluation.frozen.json)
- [Detailed test analysis and examples](../analysis/final-test-318.md)
- [Paired question results](../analysis/final-test-318/paired-results.csv)
- [Prompt validation study](../analysis/prompt-study-validation-200.md)
- [Retrieval validation study](../analysis/retrieval-study-validation-400.md)
- [Reproduction guide](../reproduction-guide.md)
- [Snapshot report](../../output/pdf/triviaqa-two-model-final-report.pdf)
- [Snapshot poster](../../output/pdf/triviaqa-two-model-final-poster-A1.pdf)

Large rawruns, datasets and weights remain local and excluded fromGit. Compact results, code, protocol and editable report/poster sources are archived here. Filenames containing `final` refer to this baseline's frozen evaluation. Report/poster are first-experiment drafts, not finalsubmission.

## Step 2 — Colab pilot pending completion and audit
The separate Qwen3-4B QLoRA pilot and corrected notebook are described in the
[Colab guide](02-evidence-pilot/COLAB_FINETUNING.md). Its early-stopped result is
user-reported and development-only; complete exported artifacts and a fresh
corrected-notebook execution remain pending. Keep the local baseline fixed and
follow [project status](../PROJECT_STATUS.md) for remaining work. The historical
test has already been used; do not tune on its answers or hide later reuse.
