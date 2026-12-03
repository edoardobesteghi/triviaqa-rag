# TriviaQA RAG

An ATNLP project by Edoardo Besteghi and Luka Sagolj: BM25 retrieval over
TriviaQA evidence documents, local generator baselines, and Qwen3 QLoRA
fine-tuning on Colab and Kaggle. Each experiment preserves its data, settings and results.

## Current status — 3 December 2026

[Download the report](docs/report/project-report.pdf?raw=1) · [Report preview](docs/report/project-report.pdf) · [A1 poster](docs/poster/project-poster.pdf?raw=1) · [Two-speaker presentation and Q&A](docs/presentation/project-talk.md)

The [report source](docs/report/project-report.tex), [poster source](docs/poster/project-poster.tex) and [reproduction guide](docs/reproduction-guide.md) include the data and build instructions for these materials. To check the published scores and PDF page counts, run `python3 scripts/verify_project_materials.py` from the repository root with Poppler's `pdfinfo` on your path.

**Main experiment completed and independently audited:** Qwen3-4B QLoRA on
5,000 training examples, 625 successful updates and zero skipped updates.
The matched base / 1k / 5k comparison covers all 318 course-test questions in
three conditions, with 2,862 predictions.

| Qwen3 version | RAG EM (%) | RAG F1 (%) |
|---|---:|---:|
| Base | 78.93 | 84.92 |
| Historical 1k adapter | 84.91 | 88.27 |
| Main 5k adapter | 84.91 | 88.00 |

The 5k adapter improves RAG EM over base by **5.97 percentage points**
(paired 95% question-bootstrap CI: **+1.57 to +10.39**). It provides no measured
RAG advantage over the 1k adapter. The recipes differ in context construction,
and the 318-question test was historically inspected and reused. These are
one-seed course-project results, not untouched confirmation or a SOTA claim.

| Stage | Status | Evaluation |
|---|---|---|
| Experiment 1: local inference baseline | Completed | Two models, three conditions, all 318 course-test questions |
| Experiment 2: Colab Qwen3 fine-tuning | Completed development run | Base versus adapted model on 100 development questions |
| Main 5k Qwen3 run | Completed and audited | Base / 1k / 5k, three conditions, all 318 course-test questions |
| Kev-0.8B controller and passage ranking | Exploratory local evaluation | Three studies on the same 30 development questions with a fixed Qwen2.5 reader |

Start with the [complete main results](docs/experiments/03-main-5000/COLAB_MAIN_RESULTS.md),
[Kaggle continuation notebook](notebooks/04_kaggle_qlora_resume_590.ipynb),
[main Colab notebook](notebooks/03_colab_qlora_main.ipynb),
[main run guide](docs/experiments/03-main-5000/COLAB_MAIN_5K.md),
[historical pilot notebook](notebooks/02_colab_qlora_resumable.ipynb),
[historical pilot guide](docs/experiments/02-evidence-pilot/COLAB_FINETUNING.md),
[verified pilot results](results/colab-2026-11-08/README.md),
[audited main artifacts](results/colab-main-2026-11-08/README.md), and
[project status](docs/PROJECT_STATUS.md).

### Which assignment extensions did we evaluate?

| Extension | What the experiments establish |
|---|---|
| Fine-tuning with noisy context | Completed. QLoRA on 5,000 training questions with BM25 distractors increased RAG exact matches from 251 to 270 on the 318-question comparison. The 1k adapter also scored 270. [Results and paired intervals](docs/experiments/03-main-5000/COLAB_MAIN_RESULTS.md) |
| Adaptive RAG | Development study. Kev could answer, expose more passages from an existing BM25 ranking, or abstain. In three comparisons against fixed top-2, both scored 11/30 each time. [Option-order tests](docs/experiments/04-kev-development/TOP2_THREE_TESTS.md) |
| Reranking | Small-pool study. Kev selected two of up to five passages and scored 14/30, versus 11/30 for fixed top-2 and 15/30 for fixed top-5. The study measured QA and cost. A larger candidate pool and before/after Recall@k remain open. [Semantic tests and costs](docs/experiments/04-kev-development/SEMANTIC_TESTS.md) |
| LLM-as-a-judge and RAG versus long context | Neither extension has been evaluated. |

The Kev studies used the same 30 previously inspected validation questions throughout. A retrieval expansion exposed more passages from the original ranking. The number of independent questions stayed at 30 across repeated runs.

## Experiment 1 — local inference baseline

The local baseline compares `closed_book`, `rag`, and `oracle` on Apple Silicon
using MLX and 4-bit models, without training. The educational entry point is
`notebooks/01_triviaqa_rag_it.ipynb`; `triviaqa_rag` contains the implementation.

Start with the [Experiment 1 record](docs/experiments/01-local-baseline.md),
[full test analysis](docs/analysis/final-test-318.md), and
[reproduction guide](docs/reproduction-guide.md).

| Model | Closed-book EM / F1 | RAG EM / F1 | Lexical oracle EM / F1 |
|---|---:|---:|---:|
| Qwen2.5 1.5B 4-bit | 22.96 / 34.82 | 57.23 / 68.13 | 65.72 / 75.74 |
| SmolLM2 1.7B 4-bit | 28.30 / 35.20 | 51.26 / 59.56 | 27.67 / 44.55 |

All 318 prescribed test questions were evaluated: 1,908 outputs, zero execution
errors. Retrieval alias Recall@5 was 91.19%; alias occurrence does not guarantee
useful supporting evidence or correct generation. These are baseline results,
not state-of-the-art claims. SmolLM2's oracle degradation remains an observation
whose cause was not isolated.

[Report](output/pdf/triviaqa-two-model-final-report.pdf) and
[poster](output/pdf/triviaqa-two-model-final-poster-A1.pdf) are **Experiment 1
snapshot drafts**, not final project deliverables. Their historical filenames
use `final` to identify this experiment's frozen test, not project completion.

**Update, 7 November 2026:** the baseline report now includes complete
Recall@1/5/10 comparisons and QA accuracy/F1 conditional on alias occurrence in
the supplied passages. See the [completed analyses](docs/analysis/report-analysis-completion.md).
The six-page PDF remains an Experiment 1 draft; its ACL layout still needs review.

## Experiment 2 — Colab Qwen3 fine-tuning

The Colab fine-tuning workflow has one audited development result. The
current Qwen3-4B workflow completed 125 attempted optimizer boundaries on 1,000
original training rows with 125 successful updates and zero AMP skips. On the
same 100 already-exposed development prompts, official TriviaQA EM/F1 changed
from **57.00 / 66.47** before adaptation to **63.00 / 71.00** after adaptation.
Forty-two predictions changed, with 9 gained, 3 lost, 54 both-correct and 34
both-incorrect questions. This is one-seed, frozen natural-noisy development
evidence and is not directly comparable with the different-model,
318-question baseline. The current
[output-free Colab notebook](notebooks/02_colab_qlora_resumable.ipynb) and
[verified input bundle](output/colab/triviaqa_colab_bundle.zip) implement a
native Transformers `Trainer` checkpoint workflow, mandatory Drive persistence,
a two-process stop/resume smoke, and separate smoke/pilot run names. See the
[run guide](docs/experiments/02-evidence-pilot/COLAB_FINETUNING.md).
A real Tesla T4 two-process smoke now passes. The audit verifies step 0-to-1,
fresh-process step 1-to-2, two successful updates, zero skipped updates and the
saved JSON evidence. Its five-question base/adapted EM/F1 is 60.0/70.0 in both
conditions, a software integration result reported for provenance rather than
accuracy. See the [audited smoke](results/colab-2026-11-08/smoke/audit.md).
The [audited pilot](results/colab-2026-11-08/pilot/audit.md) records the
measured development result, full configuration and per-question transitions.
An earlier interrupted 20-step run reported EM 57.0 to 59.0 and remains
unaudited historical evidence; it is distinct from this completed run.

## Main 5k experiment — completed comparison on all 318 questions

The approved workflow trains a fresh adapter on 5,000 unique original-training
questions for 625 accumulation-8 boundaries. Each fitted training prompt keeps
one highest-ranked lexical-alias support passage and one to four distinct
alias-negative BM25 distractors selected from the question's original supplied
documents. The system then evaluates the frozen base, historical 1k adapter and
new 5k adapter on all 318 course-test questions under closed-book, query-only
BM25 RAG and explicitly gold-guided oracle conditions.

Use the [output-free main notebook](notebooks/03_colab_qlora_main.ipynb) and
[exact run guide](docs/experiments/03-main-5000/COLAB_MAIN_5K.md). The portable
bundle is `output/colab-main-5000/triviaqa_colab_main_5000_bundle.zip`.
Colab produced checkpoint 590; the [Kaggle workflow](docs/experiments/03-main-5000/KAGGLE_RESUME_590.md)
finished the remaining 35 updates and all three evaluation versions on a T4.
The compact export passed independent official rescoring and paired-analysis
replay. The separate native backup retains checkpoints 620 and 625; all 62
manifest files were rehashed locally. See the [audit](results/colab-main-2026-11-08/main-audit/audit.md)
and [native verification](results/colab-main-2026-11-08/native-recovery-verification.json).

The full results also show lower closed-book scores for the 5k adapter than
both comparison versions. The 5k recipe does not outperform the historical 1k
checkpoint on this evaluation. Their different context construction prevents
a controlled training-set-size conclusion.

The [project report](docs/report/project-report.pdf) discusses all three generator versions and the separate Kev development study. The [full results](docs/experiments/03-main-5000/COLAB_MAIN_RESULTS.md) include all nine scores, uncertainty, retrieval coverage and cost.
The 318 test questions have already been evaluated; any later reuse must be
disclosed and must not guide method selection. See [project status](docs/PROJECT_STATUS.md).

## What it measures

- Original data: the official RC archive, `wikipedia-train.json`, and
  `verified-wikipedia-dev.json`.
- Split: the first 7,900 questions in `wikipedia-train.json` form validation;
  the remaining questions form training; all questions in the verified file
  form the test set.
- Initial benchmark: the first 100 validation questions. This is a diagnostic
  subset, not a complete validation or test evaluation.
- Corpus: only the Wikipedia documents associated with each question
  (`EntityPages`/`SearchResults`). This is not open-domain evaluation over a
  global corpus.
- Retrieval: explicit BM25, deterministic 140-word chunks with a 40-word
  overlap, and Recall@1/5/10 using the official normalized answer aliases.
- Generation: `mlx-community/Qwen2.5-1.5B-Instruct-4bit`, revision
  `8b403126fc14f14cfc99bb4cfa72ecbc129ea677`, greedy decoding, at most 24 new tokens.
- Scoring: the official TriviaQA v1.0 script, vendored without modifications,
  at upstream revision `51b53595131828a00a1fed09cca9c87f512090e2`.

`triviaqa_rag/vendor/TRIVIAQA_NOTICE.md` records provenance and licensing.
The preparation manifests are `data/processed/split_manifest.json` and
`data/processed/evidence_manifest.json`.

## Start now

The environment, data, model, evidence, and benchmark results are already
available on this machine. Double-click `Avvia.command`, or run this from the
project directory:

```bash
.venv/bin/python scripts/launch_jupyter.py
```

Jupyter listens only on localhost, uses a generated authentication token, and
opens the educational notebook directly. No additional downloads are needed.

## Set up another copy

Python 3.12 and `uv` are required. From a copy without `.venv`:

```bash
if command -v uv >/dev/null 2>&1; then
  uv sync --extra dev
else
  /Library/Frameworks/Python.framework/Versions/3.12/bin/uv sync --extra dev
fi
```

The second command is a fallback for this Mac's Python installation.
Download and preparation commands are optional when `data/` and `models/`
already exist. To recreate them:

```bash
.venv/bin/triviaqa-rag download-data
.venv/bin/triviaqa-rag prepare --evidence-limit 100
.venv/bin/triviaqa-rag download-model
```

`download-data` resumes downloads using HTTP Range requests. The official
archive is 2,665,779,500 bytes with SHA-256
`ef94fac6db0541e5bb5b27020d067a8b13b1c1ffc52717e836832e02aaed87b9`.
The 4-bit model occupies 880,173,133 bytes, including download metadata.

Commands can be interrupted and restarted. The benchmark saves one result at a
time and only resumes rows whose fingerprint matches the current data, split,
evidence, model, prompt, chunking, configuration, and code. An incompatible
change raises an error; choose a different `--run-name` to start a new experiment.

## Benchmark

```bash
.venv/bin/triviaqa-rag benchmark --limit 100
```

This runs the complete diagnostic benchmark. Run it when you intend to execute
or resume that experiment.

## Paired prompt study

The bounded prompt study compares the unchanged legacy prompt with one locked
concise-answer candidate. Both prompt variants use the same question-associated
evidence under the shared 3,072-token input budget. The study writes separate
resumable rows for each prompt, condition, and validation question; it never
selects evidence independently for the two prompts.

Prepare the first 200 validation questions' evidence from the local official
archive without modifying the original 100-question evidence directory:

```bash
.venv/bin/python -m triviaqa_rag.cli prepare-prompt-study-evidence \
  --offset 0 --limit 200
```

Run the inspected slice, then the disjoint holdout slice:

```bash
.venv/bin/python -m triviaqa_rag.cli prompt-study --offset 0 --limit 100 \
  --run-name prompt-study-validation-0-100-qwen2.5-1.5b-instruct-4bit
.venv/bin/python -m triviaqa_rag.cli prompt-study --offset 100 --limit 100 \
  --run-name prompt-study-validation-100-200-qwen2.5-1.5b-instruct-4bit
```

Each run directory contains 600 raw rows: 100 questions x 3 conditions x 2
prompts. Combine the compact paired-question tables with:

```bash
.venv/bin/python -m triviaqa_rag.cli prompt-study-report \
  --run-dir outputs/runs/prompt-study-validation-0-100-qwen2.5-1.5b-instruct-4bit \
  --run-dir outputs/runs/prompt-study-validation-100-200-qwen2.5-1.5b-instruct-4bit \
  --output-csv docs/analysis/prompt-study-validation-200-paired.csv
```

The study is a bounded diagnostic on validation slices, not a full-validation
or test evaluation. Its run manifest records the exact prompt texts, validation
offset and IDs, model and data hashes, shared-context policy, scorer, and
implementation fingerprint.

See
[`docs/analysis/prompt-study-validation-200.md`](docs/analysis/prompt-study-validation-200.md)
for the English scientific report, per-slice score tables, paired transitions,
retrieval metrics, provenance hashes, and concrete gain/regression examples.

## Notebook

The notebook explains the splits and evidence, demonstrates BM25, and displays
saved results. It also contains an optional single-question run, disabled by
default. It never automatically starts all 300 generations. To reopen it, use
`Avvia.command` or the command in "Start now".

Quick environment and saved-result checks:

```bash
.venv/bin/pytest
.venv/bin/triviaqa-rag check
```

## Outputs

The default output directory is:

```text
outputs/runs/validation-100-qwen2.5-1.5b-instruct-4bit/
  run_manifest.json
  execution_history.jsonl
  results/{closed_book,rag,oracle}.jsonl
  predictions/{closed_book,rag,oracle}.json
  summary.json
  summary.csv
  runtime.json
```

Each row records the question, prediction, any error, retrieved chunks,
document provenance, supplied context, evidence coverage, official per-question
metrics, fingerprint, and timings. The summary distinguishes missing evidence,
missing oracle coverage, and generation errors.

## Limitations and next phase

Experiment 1 is local, inference-only and uses question-associated evidence,
small quantized models and a lexical oracle. It includes bounded validation
prompt/retrieval studies and a frozen test, not a full 7,900-question validation
sweep. Results and drafts are preserved as the starting point for improvement.

The Qwen3 pilot and the main 5k comparison are now complete. Their separate CUDA
stack and larger model prevent interpreting differences from the MLX baseline
as an isolated training effect. The integrated report is ready for team review.
The A1 poster and speaker notes are ready for a team rehearsal. The [alias-only oracle replay](docs/analysis/alias-only-oracle.md) documents the course definition and its effect on the two local readers.
