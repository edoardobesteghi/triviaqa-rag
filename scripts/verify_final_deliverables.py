"""Verify the historical two-model report using the original run archive and page renders."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
ANALYSIS = ROOT / "docs/analysis/final-test-318"
ANALYSIS_COMPLETION = ROOT / "docs/analysis/report-analysis-completion"
REPORT_GENERATED = ROOT / "docs/report/generated"
CHECK_DIR = ROOT / "outputs/runs/final-deliverables-check"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def pdf_info(pdfinfo: Path, path: Path) -> dict:
    output = subprocess.check_output(
        [pdfinfo, path], text=True, env={**os.environ, "LC_ALL": "C"}
    )
    pages = re.search(r"^Pages:\s+(\d+)$", output, re.MULTILINE)
    size = re.search(
        r"^Page size:\s+([0-9.]+) x ([0-9.]+) pts",
        output,
        re.MULTILINE,
    )
    if not pages or not size:
        raise ValueError(f"could not parse pdfinfo output for {path}")
    return {
        "pages": int(pages.group(1)),
        "width_points": float(size.group(1)),
        "height_points": float(size.group(2)),
        "width_mm": float(size.group(1)) / 72.0 * 25.4,
        "height_mm": float(size.group(2)) / 72.0 * 25.4,
    }


EXPECTED_GROUPS = {
    ("qwen2.5_1.5b_instruct_4bit", "closed_book"): (22.96, 34.82),
    ("qwen2.5_1.5b_instruct_4bit", "rag"): (57.23, 68.13),
    ("qwen2.5_1.5b_instruct_4bit", "oracle"): (65.72, 75.74),
    ("smollm2_1.7b_instruct_mlx_4bit", "closed_book"): (28.30, 35.20),
    ("smollm2_1.7b_instruct_mlx_4bit", "rag"): (51.26, 59.56),
    ("smollm2_1.7b_instruct_mlx_4bit", "oracle"): (27.67, 44.55),
}

EXPECTED_PROTOCOL_SHA256 = (
    "ebe320e37ad3df3f67ff420bdda76e2d2d5c3ee7c6bef62e9486959142f507f1"
)


def require_text(source: str, required: tuple[str, ...], label: str) -> None:
    missing = [value for value in required if value not in source]
    if missing:
        raise ValueError(f"{label} omits required text: {missing}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive-root",
        type=Path,
        default=ROOT,
        help="checkout with the original prepared splits, run traces and built docs/{report,poster}/main.pdf",
    )
    parser.add_argument(
        "--original-protocol",
        type=Path,
        help="also compare an archived freeze with the published, hash-verified protocol",
    )
    parser.add_argument(
        "--pdfinfo",
        type=Path,
        default=Path("pdfinfo"),
        help="Poppler pdfinfo executable (default: search PATH)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "output/pdf/triviaqa-two-model-final-report.pdf",
    )
    parser.add_argument(
        "--poster",
        type=Path,
        default=ROOT / "output/pdf/triviaqa-two-model-final-poster-A1.pdf",
    )
    parser.add_argument(
        "--report-preview-dir",
        type=Path,
        default=CHECK_DIR / "previews",
    )
    parser.add_argument(
        "--poster-preview-dir",
        type=Path,
        default=CHECK_DIR / "previews",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=CHECK_DIR / "verification.json",
    )
    args = parser.parse_args()

    with (ANALYSIS / "six-group-summary.csv").open(
        newline="",
        encoding="utf-8",
    ) as handle:
        summary_rows = list(csv.DictReader(handle))
    if len(summary_rows) != 6:
        raise ValueError("six-group CSV does not contain six rows")
    seen = set()
    for row in summary_rows:
        key = (row["model_id"], row["condition"])
        if key not in EXPECTED_GROUPS:
            raise ValueError(f"unexpected score group: {key}")
        expected_em, expected_f1 = EXPECTED_GROUPS[key]
        if abs(float(row["exact_match_percent"]) - expected_em) > 0.005:
            raise ValueError(f"EM mismatch for {key}")
        if abs(float(row["f1_percent"]) - expected_f1) > 0.005:
            raise ValueError(f"F1 mismatch for {key}")
        if int(row["questions"]) != 318 or int(row["errors"]) != 0:
            raise ValueError(f"count/error mismatch for {key}")
        seen.add(key)
    if seen != set(EXPECTED_GROUPS):
        raise ValueError("score groups are incomplete")

    public_protocol = ROOT / "docs/protocols/final-evaluation.frozen.json"
    if sha256(public_protocol) != EXPECTED_PROTOCOL_SHA256:
        raise ValueError("public frozen protocol differs from the accepted file")
    if args.original_protocol is not None and sha256(args.original_protocol) != EXPECTED_PROTOCOL_SHA256:
        raise ValueError("public protocol is not byte-identical to original freeze")

    report_source = (ROOT / "docs/report/main.tex").read_text(encoding="utf-8")
    retrieval_table = (REPORT_GENERATED / "validation-analysis.tex").read_text(
        encoding="utf-8"
    )
    alias_table = (REPORT_GENERATED / "qa-alias-conditional.tex").read_text(
        encoding="utf-8"
    )
    poster_source = (ROOT / "docs/poster/main.tex").read_text(encoding="utf-8")
    for em, f1 in EXPECTED_GROUPS.values():
        for source in (report_source, poster_source):
            if f"{em:.2f}" not in source or f"{f1:.2f}" not in source:
                raise ValueError(f"PDF source omits expected score {em:.2f}/{f1:.2f}")
    require_text(
        report_source,
        (
            "67.92",
            "91.19",
            "94.03",
            "99.69",
            "mean question-level F1",
            "GiB",
            "Validation-only design choices",
            "development [0:100]",
            "holdout [100:200]",
            "53,988",
            "ATNLP Course Project",
            "5,000 bootstrap resamples of the 318 paired questions",
            "oracle-condition difference",
            "figures/final-test-scores.pdf",
            "tab:retrieval-complete",
            "tab:alias-conditional",
            "290 alias-present and 28 alias-absent",
            "post-hoc lexical conditionals",
            "Alias presence does not verify semantic sufficiency",
            "different cleaned predictions",
            "five slice-method combinations across the two stored validation slices",
            "does not load tokenizers or recompute rendered prompt token counts",
        ),
        "report source",
    )
    require_text(
        retrieval_table,
        (
            "Development [0:200] & BM25",
            "Development [0:200] & Title BM25",
            "Development [0:200] & TF-IDF cosine",
            "Holdout [200:400] & BM25",
            "Holdout [200:400] & TF-IDF cosine",
            "51.9215",
            "51.7314",
        ),
        "validation analysis table",
    )
    require_text(
        alias_table,
        (
            "Qwen2.5 1.5B & Present & 290",
            "Qwen2.5 1.5B & Absent & 28",
            "SmolLM2 1.7B & Present & 290",
            "SmolLM2 1.7B & Absent & 28",
            "Mean official",
            "F1 (\\%)",
        ),
        "alias-conditional table",
    )
    require_text(
        poster_source,
        (
            "figures/final-test-scores.pdf",
            "figures/retrieval-coverage.pdf",
            "\\end{tabular}}\\par",
            "oracle-condition difference",
        ),
        "poster source",
    )
    for stale in ("5,000-question", "long-context pattern", "2.16 GB"):
        if stale in report_source or stale in poster_source:
            raise ValueError(f"document source retains stale wording: {stale}")

    completion_summary = json.loads(
        (ANALYSIS_COMPLETION / "summary.json").read_text(encoding="utf-8")
    )
    if completion_summary.get("status") != "passed":
        raise ValueError("completed report analysis did not pass its own replay")
    for source, expected_hash in completion_summary["source_hashes"].items():
        # Local inputs contain original TriviaQA passages and are kept in the archive.
        source_root = args.archive_root if Path(source).parts[0] in {"data", "outputs"} else ROOT
        source_path = source_root / source
        if not source_path.is_file() and source_root == args.archive_root:
            parser.exit(1, f"Missing original analysis input: {source_path}. Supply a complete --archive-root.\n")
        if not source_path.exists() or sha256(source_path) != expected_hash:
            raise ValueError(f"completed report analysis source hash mismatch: {source}")
    retrieval_rows = completion_summary["retrieval"]["metrics"]
    development_rows = [
        row for row in retrieval_rows if row["slice"].startswith("development")
    ]
    holdout_rows = [
        row for row in retrieval_rows if row["slice"].startswith("holdout")
    ]
    if {row["method"] for row in development_rows} != {
        "baseline_bm25",
        "title_bm25",
        "tfidf_cosine",
    }:
        raise ValueError("completed report analysis omits a development method")
    if {row["method"] for row in holdout_rows} != {
        "baseline_bm25",
        "tfidf_cosine",
    }:
        raise ValueError("completed report analysis has an unexpected holdout method")
    if any(int(row["questions"]) != 200 for row in retrieval_rows):
        raise ValueError("completed report analysis retrieval slice size mismatch")
    alias_groups = completion_summary["qa"]["alias_groups"]
    if (
        int(completion_summary["qa"]["checks"]["result_plan_alignment_checks"])
        != int(completion_summary["qa"]["checks"]["logical_outputs"])
    ):
        raise ValueError("not every result was aligned to its model-specific plan")
    if (
        int(completion_summary["qa"]["checks"]["run_fingerprint_checks"])
        != int(completion_summary["qa"]["checks"]["logical_outputs"])
    ):
        raise ValueError("not every result run fingerprint was checked")
    for model_id in completion_summary["qa"]["checks"]["models"]:
        groups = {
            bool(row["alias_in_supplied_context"]): row
            for row in alias_groups
            if row["model_id"] == model_id
        }
        if set(groups) != {True, False}:
            raise ValueError(f"completed report analysis lacks alias groups: {model_id}")
        if (
            int(groups[True]["questions"]) != 290
            or int(groups[False]["questions"]) != 28
        ):
            raise ValueError(f"alias group denominator mismatch: {model_id}")
        if (
            int(groups[True]["questions"]) + int(groups[False]["questions"])
            != 318
        ):
            raise ValueError(f"alias groups do not partition test data: {model_id}")

    figure_manifest = json.loads(
        (ROOT / "docs/figures/final-evaluation/manifest.json").read_text(
            encoding="utf-8"
        )
    )
    expected_inputs = {
        "six_group_summary_sha256": sha256(
            ANALYSIS / "six-group-summary.csv"
        ),
        "retrieval_replay_sha256": sha256(
            ANALYSIS / "retrieval-replay.csv"
        ),
    }
    if figure_manifest["inputs"] != expected_inputs:
        raise ValueError("figure manifest does not match accepted analysis CSVs")
    for name, expected_hash in figure_manifest["outputs"].items():
        if sha256(ROOT / "docs/figures/final-evaluation" / name) != expected_hash:
            raise ValueError(f"figure output hash mismatch: {name}")
    local_figures = {
        ROOT / "docs/report/figures/final-test-scores.pdf": (
            ROOT / "docs/figures/final-evaluation/final-test-scores.pdf"
        ),
        ROOT / "docs/poster/figures/final-test-scores.pdf": (
            ROOT / "docs/figures/final-evaluation/final-test-scores.pdf"
        ),
        ROOT / "docs/poster/figures/retrieval-coverage.pdf": (
            ROOT / "docs/figures/final-evaluation/retrieval-coverage.pdf"
        ),
    }
    for local_path, source_path in local_figures.items():
        if not local_path.exists() or sha256(local_path) != sha256(source_path):
            raise ValueError(f"LaTeX project has a stale figure: {local_path}")

    report_pdf = args.report
    poster_pdf = args.poster
    for project_pdf, copied_pdf in (
        (args.archive_root / "docs/report/main.pdf", report_pdf),
        (args.archive_root / "docs/poster/main.pdf", poster_pdf),
    ):
        if not project_pdf.exists() or sha256(project_pdf) != sha256(copied_pdf):
            raise ValueError(f"stale copied PDF: {copied_pdf}")
    report_info = pdf_info(args.pdfinfo, report_pdf)
    poster_info = pdf_info(args.pdfinfo, poster_pdf)
    if not 4 <= report_info["pages"] <= 6:
        raise ValueError(
            f"report must have 4-6 pages, got {report_info['pages']}"
        )
    if poster_info["pages"] != 1:
        raise ValueError(f"poster must have 1 page, got {poster_info['pages']}")
    if not (
        593 <= poster_info["width_mm"] <= 595
        and 840 <= poster_info["height_mm"] <= 842
    ):
        raise ValueError(f"poster is not A1 portrait: {poster_info}")

    report_previews = sorted(args.report_preview_dir.glob("report-page-*.png"))
    poster_previews = sorted(args.poster_preview_dir.glob("poster-page-*.png"))
    if len(report_previews) != report_info["pages"] or len(poster_previews) != 1:
        raise ValueError("preview page count mismatch")
    if any(path.stat().st_size < 10_000 for path in report_previews + poster_previews):
        raise ValueError("a rendered preview is unexpectedly small")

    acl_source = json.loads(
        (ROOT / "docs/references/acl2023/SOURCE.json").read_text(encoding="utf-8")
    )
    for name, expected_hash in acl_source["files"].items():
        if sha256(ROOT / "docs/report" / name) != expected_hash:
            raise ValueError(f"ACL style asset changed: {name}")

    result = {
        "status": "passed",
        "numeric_rows_checked": 15,
        "report": {
            **report_info,
            "sha256": sha256(report_pdf),
            "previews": [path.name for path in report_previews],
            "completed_analysis_sha256": sha256(
                ANALYSIS_COMPLETION / "summary.json"
            ),
        },
        "poster": {
            **poster_info,
            "sha256": sha256(poster_pdf),
            "previews": [path.name for path in poster_previews],
        },
        "sources": {
            "report_sha256": sha256(ROOT / "docs/report/main.tex"),
            "poster_sha256": sha256(ROOT / "docs/poster/main.tex"),
            "presentation_notes_sha256": sha256(
                ROOT / "docs/presentation-notes.md"
            ),
            "reproduction_guide_sha256": sha256(
                ROOT / "docs/reproduction-guide.md"
            ),
        },
        "preview_check": "Checked page counts and minimum PNG file sizes.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
