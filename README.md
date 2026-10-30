# Local TriviaQA + RAG starter

This project provides a reproducible first experiment on TriviaQA:
BM25 retrieval over each question's evidence documents, followed by a comparison
of `closed_book`, `rag`, and `oracle` using the same local MLX generator.
The notebook `notebooks/01_triviaqa_rag_it.ipynb` is the educational entry point;
the `triviaqa_rag` package contains the executable implementation.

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

## Limitations and remaining work

This version completes the initial local setup and diagnostic experiment.
The full course project still requires:

- evaluating the full validation set, then the test set without tuning on test;
- comparing additional generators and retrievers under consistent conditions;
- reporting the full evaluation, analysing errors, and preparing the report
  and poster;
- maintaining a genuine Git development history as experiments and code evolve.
  The initial commit records the working starter; subsequent commits should
  document actual changes made during the project.

A Colab generation backend is a possible future alternative. The current MLX
backend is designed for Apple Silicon; Colab support needs a separate backend.
