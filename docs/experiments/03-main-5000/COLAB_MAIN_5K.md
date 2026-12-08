# Main 5,000-example Qwen3 QLoRA comparison

The main experiment completed on 9 November 2026. Colab produced checkpoint 590,
and Kaggle completed the remaining 35 updates and the evaluation. All 625
updates succeeded, and the compact export passed an independent audit of all
2,862 predictions. The [result note](COLAB_MAIN_RESULTS.md) describes the measured
results and paired comparisons. The published notebook is an output-free copy
of the Colab workflow.

## Entry points

The [Colab notebook](../../../notebooks/03_colab_qlora_main.ipynb) contains the training workflow. The [public audit](../../../results/colab-main-2026-11-08/README.md) recomputes the original comparison from the published ZIP files on CPU. For instructions on rebuilding the course materials, see the [reproduction guide](../../reproduction-guide.md).

## Frozen experiment

- Model: `Qwen/Qwen3-4B-Instruct-2507`, revision
  `cdbee75f17c01a7cc42f958dc650907174af0554`.
- Runtime: bitsandbytes NF4 double quantization and FP16; the notebook preserves
  Colab's CUDA PyTorch module and performs the NF4 preflight in the runner.
- LoRA: rank 16, alpha 32, dropout 0.05, attention and MLP projections.
- Training: 5,000 unique questions from the original training split, stable
  seed-42 order, one epoch, microbatch 1, accumulation 8, 625 attempted
  optimizer-step boundaries, learning rate `2e-4`, constant schedule and
  `adamw_torch`.
- Supervision: exact bundled Qwen chat template, prompt/padding labels `-100`,
  answer tokens and EOS supervised, 1,536-token sequence cap.
- Evidence: training-only alias-guided support plus one to four distinct,
  deduplicated BM25 alias-negative distractors. Every accepted row was fitted
  with its support and at least one distractor. The support position is
  deterministic from question ID and seed after fitting.
- Evaluation: all 318 course-test questions in original order, greedy 24-token
  generation, official TriviaQA scorer, closed-book, query-only BM25 RAG and
  explicitly gold-guided oracle.
- Versions: frozen base, historical 1k pilot adapter and new 5k adapter.
  Expected complete output: `318 x 3 conditions x 3 versions = 2,862` rows.

Alias presence and absence are lexical screens, not human evidence labels.
The historical pilot used natural top-five BM25 contexts. The new recipe uses
gold-selected support plus BM25 distractors, so comparing the 1k and 5k adapters
describes two configurations and does not isolate training-set size. The
318-question test was inspected historically and is reused, not untouched
confirmation. Bootstrap intervals describe evaluation uncertainty for one saved
model per version, not training-seed variability.

## Built artifacts

The deterministic bundle was generated from the local official archive, frozen
splits, exact bundled tokenizer and official scorer. Download the original
[input ZIP](../../../output/colab-main-5000/triviaqa_colab_main_5000_bundle.zip)
to reproduce the recorded protocol:

```text
output/colab-main-5000/triviaqa_colab_main_5000_bundle.zip
output/colab-main-5000/preparation_summary.json
output/colab-main-5000/protocol.json
output/colab-main-5000/frozen_selection.json
```

Original ZIP SHA-256:

```text
aa968a7adabe9f60e0d26aa14a92e096eabc23a4001536bdade2351ca6d1716b
```

The bundle has 5,000 training rows, 954 course-test prompt rows, 318 label rows
and 318 retrieval diagnostics. The safe ZIP/manifest helpers verify every
member before the notebook imports the runner.

The unpacked bundle is generated locally. For a new preparation, first recreate
the official data and splits using the [reproduction guide](../../reproduction-guide.md).
Extract the [historical pilot ZIP](../../../output/colab/triviaqa_colab_bundle.zip)
after verifying its SHA-256 against the pilot notebook. Build into a fresh
directory with its extracted tokenizer:

```bash
python3 -m zipfile -e output/colab/triviaqa_colab_bundle.zip output/colab/triviaqa_colab_bundle
.venv/bin/python scripts/prepare_colab_main.py \
  --tokenizer-dir output/colab/triviaqa_colab_bundle/tokenizer \
  --output output/colab-main-5000-reproduction
```

If the new preparation changes the bundle hash or training identity, register
it in a separate notebook and choose a new run name. Keep the archived ZIP and
original notebook together for the recorded audit and resume workflow.

## Completed evaluation

The public archives preserve the frozen training selection and evaluation inputs. Each reader version generated 954 answers across closed book, BM25 RAG and a gold-guided oracle. The [complete results](COLAB_MAIN_RESULTS.md) include all nine EM/F1 pairs, paired confidence intervals and measured inference costs.

Run these checks from the repository root:

```bash
python3 scripts/audit_course_alias_recall.py
python3 scripts/verify_project_materials.py
```

The first command reconstructs strict retrieval coverage and scores the saved answers by evidence availability. The second checks the score tables and PDF page counts. It requires Poppler's `pdfinfo`. The [Kaggle note](KAGGLE_RESUME_590.md) records where the last 35 updates and the final evaluation ran.
