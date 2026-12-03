# Reproduction guide

## Supported environment

The recorded test was executed on macOS with Apple Silicon and MLX. The project
environment uses Python 3.12 with the dependencies pinned in `pyproject.toml`
and `uv.lock`. The local SmolLM2 conversion used `mlx-lm` 0.32.2.

The package is not presented as a Linux or CUDA implementation. MLX model
loading and generation require a compatible Apple Silicon runtime. Dataset
preparation, analysis, and LaTeX builds do not require model inference.

## Fresh checkout

This guide reproduces the local baseline. For the completed Qwen3 experiment, see the [5k training guide](experiments/03-main-5000/COLAB_MAIN_5K.md) and [verified results](experiments/03-main-5000/COLAB_MAIN_RESULTS.md). The [Kev guide](experiments/04-kev-development/README.md) covers the separate development runs and their offline checks.

To rebuild the [integrated report](report/project-report.pdf) from the repository root with a LaTeX installation and BibTeX, run:

```bash
cd docs/report
latexmk -pdf -interaction=nonstopmode -halt-on-error project-report.tex
```

The baseline report and poster have their original build instructions below.

Clone the course repository, enter its root, and create the environment:

```bash
git clone https://github.com/edoardobesteghi/triviaqa-rag.git triviaqa-rag
cd triviaqa-rag
ROOT="$(pwd)"
uv sync --extra dev
uv pip install --python "$ROOT/.venv/bin/python" 'matplotlib>=3.9,<4'
```

Matplotlib is used only to rebuild the scientific figures from accepted CSV
data. It is not an inference dependency.

No paid API, remote model code, network inference, or pickle weight is used.

## Download data and prepare splits

The official TriviaQA archive is 2,665,779,500 bytes with SHA-256
`ef94fac6db0541e5bb5b27020d067a8b13b1c1ffc52717e836832e02aaed87b9`.

```bash
(
  cd "$ROOT"
  .venv/bin/python -m triviaqa_rag.cli download-data
  .venv/bin/python -m triviaqa_rag.cli prepare --evidence-limit 100
  .venv/bin/python -m triviaqa_rag.cli final-evaluation-prepare-test-evidence
)
```

`prepare` creates validation 7,900, training 53,988, and test 318 splits. The
final command extracts evidence for all 318 verified-Wikipedia-dev questions.

## Download and prepare models

Qwen is obtained with the existing pinned download command:

```bash
(
  cd "$ROOT"
  .venv/bin/python -m triviaqa_rag.cli download-model
)
```

The SmolLM2 publisher source is
`HuggingFaceTB/SmolLM2-1.7B-Instruct` at revision
`31b70e2e869a7173562077fd711b654946d38674`. The preparation command downloads
only the permitted README/config/safetensors/tokenizer files and converts the
model locally to MLX affine 4-bit with group size 64:

```bash
(
  cd "$ROOT"
  .venv/bin/python -m triviaqa_rag.cli final-evaluation-prepare-smol
)
```

## Original-machine frozen run

The public frozen protocol is:

```text
docs/protocols/final-evaluation.frozen.json
```

It is byte-identical to the root-owned original at
`docs/agent-work/final-evaluation/protocol.frozen.json`. Its file SHA-256 is
`ebe320e37ad3df3f67ff420bdda76e2d2d5c3ee7c6bef62e9486959142f507f1`;
its canonical fingerprint is
`4471a1ce5e52907a83fc59fcd21c075906f6b996651c0cf7628f594220bb0e89`.

The final run fingerprint is
`e7871a5af18383a05c1dd885ea2def86233db13162524f0f6a008fa9abd6e8ab`.

When the original run is present on the original machine and assets, audit it:

```bash
(
  cd "$ROOT"
  .venv/bin/python -m triviaqa_rag.cli final-evaluation-audit \
    --phase test \
    --frozen docs/protocols/final-evaluation.frozen.json \
    --run-dir outputs/runs/final-evaluation-test-318-two-models
)
```

Do not rerun inference merely to reproduce the report. The existing final run
is immutable. If an authorized run was interrupted, the same run command can
resume its original directory and skips completed keys:

```bash
(
  cd "$ROOT"
  .venv/bin/python -m triviaqa_rag.cli final-evaluation-run \
    --phase test \
    --frozen docs/protocols/final-evaluation.frozen.json \
    --run-name final-evaluation-test-318-two-models
)
```

The frozen protocol includes environment-sensitive inputs such as Python,
platform, implementation, model artifact, and evidence hashes. On a different
machine, the original freeze may correctly fail validation even when the
scientific protocol is unchanged. Do not modify or overwrite the original
freeze. The original file is evidence for the recorded machine. A later machine
must create its own legitimate freeze, run name, environment hashes, and audit.

## New-machine freeze and run

After rebuilding data and models on a new machine, create a verified local
draft:

```bash
(
  cd "$ROOT"
  .venv/bin/python -m triviaqa_rag.cli final-evaluation-write-draft \
    --output docs/protocols/reproduction.protocol.draft.json
)
```

Review the generated protocol, then run the first-20 validation smoke:

```bash
(
  cd "$ROOT"
  .venv/bin/python -m triviaqa_rag.cli final-evaluation-run \
    --phase smoke \
    --draft docs/protocols/reproduction.protocol.draft.json \
    --run-name final-evaluation-smoke-validation-0-20-reproduction
)
```

Freeze the exact local assets into a separate artifact:

```bash
(
  cd "$ROOT"
  .venv/bin/python -m triviaqa_rag.cli final-evaluation-freeze \
    --draft docs/protocols/reproduction.protocol.draft.json \
    --output docs/protocols/reproduction.protocol.frozen.json
)
```

Run the full evaluation under a new name:

```bash
(
  cd "$ROOT"
  .venv/bin/python -m triviaqa_rag.cli final-evaluation-run \
    --phase test \
    --frozen docs/protocols/reproduction.protocol.frozen.json \
    --run-name final-evaluation-test-318-two-models-reproduction
)
```

Audit the new run:

```bash
(
  cd "$ROOT"
  .venv/bin/python -m triviaqa_rag.cli final-evaluation-audit \
    --phase test \
    --frozen docs/protocols/reproduction.protocol.frozen.json \
    --run-dir outputs/runs/final-evaluation-test-318-two-models-reproduction
)
```

This is a legitimate new run with new environment hashes. It is separate from
the original machine's frozen artifact and must not overwrite it.

## Rebuild analysis and figures

For the accepted archived run:

```bash
(
  cd "$ROOT"
  .venv/bin/python scripts/analyze_final_evaluation.py
  .venv/bin/python scripts/build_deliverable_figures.py
)

install -d "$ROOT/docs/report/figures" "$ROOT/docs/poster/figures"
cp "$ROOT/docs/figures/final-evaluation/final-test-scores.pdf" \
  "$ROOT/docs/report/figures/final-test-scores.pdf"
cp "$ROOT/docs/figures/final-evaluation/final-test-scores.pdf" \
  "$ROOT/docs/poster/figures/final-test-scores.pdf"
cp "$ROOT/docs/figures/final-evaluation/retrieval-coverage.pdf" \
  "$ROOT/docs/poster/figures/retrieval-coverage.pdf"
```

For a new machine run, direct the analyzer and figure generator to the new
artifacts:

```bash
(
  cd "$ROOT"
  .venv/bin/python scripts/analyze_final_evaluation.py \
    --run-dir outputs/runs/final-evaluation-test-318-two-models-reproduction \
    --protocol docs/protocols/reproduction.protocol.frozen.json \
    --analysis-dir docs/analysis/final-test-318-reproduction \
    --report docs/analysis/final-test-318-reproduction.md

  .venv/bin/python scripts/build_deliverable_figures.py \
    --analysis-dir docs/analysis/final-test-318-reproduction \
    --output-dir docs/figures/final-evaluation-reproduction
)

install -d "$ROOT/docs/report/figures" "$ROOT/docs/poster/figures"
cp "$ROOT/docs/figures/final-evaluation-reproduction/final-test-scores.pdf" \
  "$ROOT/docs/report/figures/final-test-scores.pdf"
cp "$ROOT/docs/figures/final-evaluation-reproduction/final-test-scores.pdf" \
  "$ROOT/docs/poster/figures/final-test-scores.pdf"
cp "$ROOT/docs/figures/final-evaluation-reproduction/retrieval-coverage.pdf" \
  "$ROOT/docs/poster/figures/retrieval-coverage.pdf"
```

The analyzer checks stored prompt hashes/counts and independently replays BM25
ranks and supplied-context coverage. Actual prompt rendering was checked
during runtime inference, before generation.

## Build report and poster

The supplied document prose and tables describe the original accepted run. If you use figures from a new run, work in a separate copy of the report/poster and update every table, claim and numerical value to match that run before building; replacing figures alone does not reproduce a consistent new report.

From the repository root:

```bash
install -d "$ROOT/output/pdf" "$ROOT/output/pdf/previews"
(
  cd "$ROOT/docs/report"
  latexmk -g -pdf -interaction=nonstopmode -halt-on-error main.tex
)
cp "$ROOT/docs/report/main.pdf" \
  "$ROOT/output/pdf/triviaqa-two-model-final-report.pdf"
cmp "$ROOT/docs/report/main.pdf" \
  "$ROOT/output/pdf/triviaqa-two-model-final-report.pdf"

(
  cd "$ROOT/docs/poster"
  latexmk -g -pdf -interaction=nonstopmode -halt-on-error main.tex
)
cp "$ROOT/docs/poster/main.pdf" \
  "$ROOT/output/pdf/triviaqa-two-model-final-poster-A1.pdf"
cmp "$ROOT/docs/poster/main.pdf" \
  "$ROOT/output/pdf/triviaqa-two-model-final-poster-A1.pdf"
```

The ACL report must remain between four and six pages including references.
The selected poster draft is A1 portrait, 594 by 841 millimeters; the
assignment did not prescribe poster dimensions.

This TinyTeX installation required the standard `caption`, `grfext`, and
`courier` packages:

```bash
tlmgr install caption grfext courier
```

## Render from the copied PDFs

Always render the final copied files rather than an older project-local PDF:

```bash
mkdir -p "$ROOT/output/pdf/previews"
find "$ROOT/output/pdf/previews" -maxdepth 1 -type f \
  \( -name 'report-page-*.png' -o -name 'poster-page-*.png' \) -delete

pdftoppm -png -r 120 \
  "$ROOT/output/pdf/triviaqa-two-model-final-report.pdf" \
  "$ROOT/output/pdf/previews/report-page"
pdftoppm -png -r 60 \
  "$ROOT/output/pdf/triviaqa-two-model-final-poster-A1.pdf" \
  "$ROOT/output/pdf/previews/poster-page"
```

## Final checks

```bash
pdfinfo "$ROOT/output/pdf/triviaqa-two-model-final-report.pdf" |
  rg '^(Pages|Page size):'
pdfinfo "$ROOT/output/pdf/triviaqa-two-model-final-poster-A1.pdf" |
  rg '^(Pages|Page size):'
.venv/bin/python scripts/verify_final_deliverables.py
```

Expected results are five report pages, one A1 poster page, six numeric score
groups matching the CSV, and six rendered preview files. Inspect every page at
readable zoom for clipping, overlap, missing plots, unreadable axes, and stale
captions.
