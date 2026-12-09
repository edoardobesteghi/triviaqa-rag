# Reproduce the ATNLP project

## Read the results

Start with the [report](report/project-report.pdf), the [A2 screen poster](poster/poster.pdf) and the [two-speaker notes](presentation/project-talk.md). The checks below use predictions and data published in this repository.

## Check the scores on CPU

From the repository root with Python 3.12:

```bash
python3 scripts/audit_colab_main_results.py \
  --archive results/colab-main-2026-11-08/exports/triviaqa-main-compact-results.zip \
  --bundle-zip output/colab-main-5000/triviaqa_colab_main_5000_bundle.zip \
  --output-dir outputs/runs/triviaqa-main-audit-replay \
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
    --output outputs/runs/protocols/reproduction.protocol.draft.json
)
```

Review the generated protocol, then run the first-20 validation smoke:

```bash
(
  cd "$ROOT"
  .venv/bin/python -m triviaqa_rag.cli final-evaluation-run \
    --phase smoke \
    --draft outputs/runs/protocols/reproduction.protocol.draft.json \
    --run-name final-evaluation-smoke-validation-0-20-reproduction
)
```

Freeze the exact local assets into a separate artifact:

```bash
(
  cd "$ROOT"
  .venv/bin/python -m triviaqa_rag.cli final-evaluation-freeze \
    --draft outputs/runs/protocols/reproduction.protocol.draft.json \
    --output outputs/runs/protocols/reproduction.protocol.frozen.json
)
```

Run the full evaluation under a new name:

```bash
(
  cd "$ROOT"
  .venv/bin/python -m triviaqa_rag.cli final-evaluation-run \
    --phase test \
    --frozen outputs/runs/protocols/reproduction.protocol.frozen.json \
    --run-name final-evaluation-test-318-two-models-reproduction
)
```

Audit the new run:

```bash
(
  cd "$ROOT"
  .venv/bin/python -m triviaqa_rag.cli final-evaluation-audit \
    --phase test \
    --frozen outputs/runs/protocols/reproduction.protocol.frozen.json \
    --run-dir outputs/runs/final-evaluation-test-318-two-models-reproduction
)
```

The local freeze records the current code, models, data and environment. Use the same
freeze and run name to resume an interrupted evaluation. The published baseline
freeze remains available in [the original protocol](protocols/final-evaluation.frozen.json).


## Report and poster

The A2 poster, *Closed book, open book, cheat sheet.*, has a [selectable-text PDF](poster/poster.pdf) and an [outlined PDF for printing](poster/poster-print.pdf). The [poster build instructions](poster/README.md) cover the HTML template, charts and local fonts. The [archived A2 copy](poster/project-poster.pdf) and the A1 LaTeX companion are also available.

From the repository root, use `latexmk` and BibTeX to build the report and, optionally, the A1 technical companion:

```bash
(
  cd docs/report
  latexmk -pdf -interaction=nonstopmode -halt-on-error project-report.tex
)
(
  cd docs/poster
  latexmk -pdf -interaction=nonstopmode -halt-on-error technical-companion.tex
)
```

Check `docs/report/project-report.pdf` (the course specifies four to six ACL-format pages) and
`docs/poster/project-poster.pdf` (one portrait A2 page) using `pdfinfo`. Render every page
with `pdftoppm` into a fresh preview directory and inspect it for clipping,
overlap, readability, accurate captions and agreement with the measured results.

Run `python3 scripts/verify_project_materials.py` with Poppler's `pdfinfo` to check the report, talk and technical companion tables against the published metrics, and verify the identity and page format of the authors’ poster. Install Poppler and put its executable directory on your shell’s `PATH`, or pass `--pdfinfo /path/to/pdfinfo`.

## Verify the archived baseline materials

The full archival verifier uses the original prepared splits, prediction traces and LaTeX build copies. For the public score tables and PDFs, use the CPU checks above. If you have the full archive, set `ARCHIVE_ROOT` to its root. Render the six-page baseline report and one-page poster from the published PDFs, then check them against the original build copies and source hashes.

```bash
PREVIEWS=outputs/runs/final-deliverables-check/previews
mkdir -p "$PREVIEWS"
pdftoppm -r 120 -png output/pdf/triviaqa-two-model-final-report.pdf "$PREVIEWS/report-page"
pdftoppm -r 120 -png output/pdf/triviaqa-two-model-final-poster-A1.pdf "$PREVIEWS/poster-page"
python3 scripts/verify_final_deliverables.py --archive-root "${ARCHIVE_ROOT:?Set ARCHIVE_ROOT to the original archive directory}"
```

The script records the checks in `outputs/runs/final-deliverables-check/verification.json`. Inspect the PNGs for page layout.
