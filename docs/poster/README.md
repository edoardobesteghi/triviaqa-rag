# Poster: "Closed book, open book, cheat sheet"

A2 portrait (420 × 594 mm) poster for the 10 December 2026 poster session at UPV/EHU.

| File | What it is |
|---|---|
| `poster-print.pdf` | **The file to print.** One A2 page with every glyph converted to vector outlines, so the print shop's printer has no fonts to process. |
| `poster.pdf` | The same page with real, selectable text, for screens and for sharing. |
| `poster-preview.png` | Preview image. |
| `poster.html` | The built poster. Open it in Chrome to look at it. |
| `source/poster.template.html` | Copy and layout. Edit the text here. |
| `source/fonts/` | Fraunces and IBM Plex, both under the SIL Open Font License (licences included). |
| `source/repo-qr.svg` | QR code for `https://github.com/edoardobesteghi/triviaqa-rag`. |

The [archived A2 poster](project-poster.pdf) is the copy the authors supplied. The A1 technical companion has its own [LaTeX source](technical-companion.tex) and [PDF](technical-companion.pdf). `scripts/verify_project_materials.py` checks the archived A2 file and the A1 companion.

## Printing

- Send `poster-print.pdf` and ask for A2 (420 × 594 mm) at 100 % scale, with no "fit to page".
- The background is the white paper itself and nothing runs to the edge, so the shop needs no bleed or crop marks.
- Every element sits at least 44 px (about 12 mm) inside the sheet, so trimming does not cut into the content.
- Colours are RGB, which every large-format printer accepts and converts.
- Plain matte paper prints the yellow highlighter and the blue truest.
- The smallest text is 13.5 pt and the answers are 18 pt, readable from about a metre.

## Rebuild

```bash
.venv/bin/python scripts/build_poster.py
```

The script reads only committed result files: the analysis CSVs under `docs/analysis/` and the audited Qwen3 and Kev results under `results/`. It fills in every number and draws every chart from those files. Before writing, it stops with an error if a number in the copy disagrees with them.

What the script needs:

- **Chrome or Chromium** to print `poster.pdf`. It looks on `PATH`, in `/Applications`, in `$CHROME` and in the Puppeteer cache, or you can pass `--chrome /path/to/chrome`. It also renders the page once and stops if anything runs past the sheet margins.
- **Ghostscript** (`gs`) to write `poster-print.pdf`. Without it, that step is skipped.

Without Chrome, use `--html-only`. Then open `poster.html` in Chrome and print to PDF with margins set to none and background graphics on. The page size is already set to A2.

## What changed in the answers

The poster and the [report](../report/project-report.pdf) use two counts from the saved RAG predictions to interpret the change in exact match.

- 19 of the 35 RAG questions that the 5k adapter gained over the base model already had a gold alias inside the base model's longer answer.
- RAG answers of five or more normalized words fell from 35 (base) to 6 (5k adapter).

Both are descriptive counts over the saved predictions. They are computed in `scripts/build_poster.py` with the official answer normalization.

The poster rounds to one decimal. For example, it shows +6.0 EM with a 95% CI of +1.6 to +10.4, where the result note gives +5.97 [+1.57, +10.39].
