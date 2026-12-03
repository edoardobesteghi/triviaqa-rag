# Reproduce the ATNLP project

## Read the results

Start with the [six-page report](report/project-report.pdf), the [A1 poster](poster/project-poster.pdf) and the [two-speaker notes](presentation/project-talk.md). The following checks operate on data published in this repository. None requires new model inference.

## Check the scores on CPU

From the repository root with Python 3.12:

```bash
python3 scripts/audit_colab_main_results.py \
  --archive results/colab-main-2026-11-08/exports/triviaqa-main-compact-results.zip \
  --bundle-zip output/colab-main-5000/triviaqa_colab_main_5000_bundle.zip \
  --output-dir output/triviaqa-main-audit-replay \
  --migration-mode
python3 scripts/audit_course_alias_recall.py
python3 scripts/audit_alias_oracle.py --audit-saved --output results/alias-only-oracle
python3 docs/experiments/04-kev-development/audit_public_scores.py
```

Choose a fresh output directory for the first command. It recomputes 2,862 Qwen3 scores, the nine aggregate rows and their paired comparisons. The second check reports strict alias Recall@1/5/10 and groups RAG scores by whether an alias appears in the supplied passages. The third checks the alias-only local oracle sensitivity analysis. The last checks the 420 Kev score rows from the same 30 development questions.

See the [Qwen3 training recipe](experiments/03-main-5000/COLAB_MAIN_5K.md), [main result tables](experiments/03-main-5000/COLAB_MAIN_RESULTS.md), [local baseline](experiments/01-local-baseline.md) and [Kev protocol](experiments/04-kev-development/README.md) for the corresponding methods.

## Fresh checkout

The local MLX readers require Apple Silicon. In a clone of this repository, install Python 3.12 and use the pinned project environment:

```bash
uv sync --frozen --extra dev
.venv/bin/python -m pytest -q
```

The test suite extracts the public bundles into temporary directories. To repeat baseline inference on your own machine, run the following from the repository root and keep the same shell for the commands below.

```bash
ROOT="$PWD"
.venv/bin/python -m triviaqa_rag.cli download-data
.venv/bin/python -m triviaqa_rag.cli prepare --evidence-limit 100
.venv/bin/python -m triviaqa_rag.cli final-evaluation-prepare-test-evidence
.venv/bin/python -m triviaqa_rag.cli download-model
.venv/bin/python -m triviaqa_rag.cli final-evaluation-prepare-smol
```

The official split uses 7,900 validation questions, 53,988 training questions and 318 course-test questions.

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


## Build the current report and poster

From the repository root, a LaTeX installation with `latexmk` and BibTeX can
rebuild the integrated PDF deliverables with the included sources and tables:

```bash
(
  cd docs/report
  latexmk -pdf -interaction=nonstopmode -halt-on-error project-report.tex
)
(
  cd docs/poster
  latexmk -pdf -interaction=nonstopmode -halt-on-error project-poster.tex
)
```

Check the current `docs/report/project-report.pdf` (six ACL-format pages) and
`docs/poster/project-poster.pdf` (one A1 page) using `pdfinfo`. Render every page
with `pdftoppm` into a fresh preview directory and inspect it for clipping,
overlap, readability, accurate captions and agreement with the measured results.

Run `python3 scripts/verify_project_materials.py` with Poppler's `pdfinfo` to check the source tables against the published metrics and confirm the PDF page counts. The historical baseline report and poster can be built separately using `main.tex` in the corresponding source directories.
