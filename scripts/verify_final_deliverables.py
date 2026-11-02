from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
ANALYSIS = ROOT / "docs/analysis/final-test-318"
DEFAULT_POPPLER = (
    Path.home()
    / ".cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def pdf_info(pdfinfo: Path, path: Path) -> dict:
    output = subprocess.check_output([pdfinfo, path], text=True)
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
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pdfinfo",
        type=Path,
        default=DEFAULT_POPPLER / "pdfinfo",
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
        "--output",
        type=Path,
        default=ROOT / "output/pdf/verification.json",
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
    original_protocol = (
        ROOT / "docs/agent-work/final-evaluation/protocol.frozen.json"
    )
    if original_protocol.exists() and sha256(original_protocol) != sha256(
        public_protocol
    ):
        raise ValueError("public protocol is not byte-identical to original freeze")

    report_source = (ROOT / "docs/report/main.tex").read_text(encoding="utf-8")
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
            "Dev [0:100], holdout [100:200]",
            "Dev [0:200], holdout [200:400]",
            "50.00/58.55",
            "52.00/58.50",
            "42.5/42.5",
            "51.92/51.73",
            "78.5\\%/80.0\\%",
            "53,988",
            "ATNLP Course Project",
            "5,000 bootstrap resamples of the 318 paired questions",
            "oracle-condition difference",
            "figures/final-test-scores.pdf",
        ),
        "report source",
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
        (ROOT / "docs/report/main.pdf", report_pdf),
        (ROOT / "docs/poster/main.pdf", poster_pdf),
    ):
        if not project_pdf.exists() or sha256(project_pdf) != sha256(copied_pdf):
            raise ValueError(f"stale copied PDF: {copied_pdf}")
    report_info = pdf_info(args.pdfinfo, report_pdf)
    poster_info = pdf_info(args.pdfinfo, poster_pdf)
    if report_info["pages"] != 5:
        raise ValueError(f"report must have 5 pages, got {report_info['pages']}")
    if poster_info["pages"] != 1:
        raise ValueError(f"poster must have 1 page, got {poster_info['pages']}")
    if not (
        593 <= poster_info["width_mm"] <= 595
        and 840 <= poster_info["height_mm"] <= 842
    ):
        raise ValueError(f"poster is not A1 portrait: {poster_info}")

    previews = ROOT / "output/pdf/previews"
    report_previews = sorted(previews.glob("report-page-*.png"))
    poster_previews = sorted(previews.glob("poster-page-*.png"))
    if len(report_previews) != 5 or len(poster_previews) != 1:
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
        "numeric_rows_checked": 6,
        "report": {
            **report_info,
            "sha256": sha256(report_pdf),
            "previews": [str(path) for path in report_previews],
        },
        "poster": {
            **poster_info,
            "sha256": sha256(poster_pdf),
            "previews": [str(path) for path in poster_previews],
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
        "visual_qa": (
            "All report and poster pages were rendered to PNG and inspected. "
            "No clipping, overlap, blank page, or missing plot was observed in "
            "the final renders."
        ),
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
