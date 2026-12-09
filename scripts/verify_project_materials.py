"""Verify the submitted A2 poster and check score tables in the report, A1 companion and talk."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MAIN_METRICS = Path("results/colab-main-2026-11-08/main-audit/metrics.csv")
BASELINE_METRICS = Path("docs/analysis/final-test-318/six-group-summary.csv")
KEV_METRICS = Path("results/kev-evidence-tests-2026-11-11/metrics.csv")
CONDITIONS = ("closed_book", "rag", "oracle")
VERSIONS = ("base", "pilot_1k", "main_5k")
BASELINE_MODELS = ("qwen2.5_1.5b_instruct_4bit", "smollm2_1.7b_instruct_mlx_4bit")
SCORE = re.compile(r"(?<![\d.])\d+\.\d{2}(?![\d.])")
OFFICIAL_POSTER_SHA256 = "fc8627a3a8530d9d3e8a213830a92ce148214695095e5620bcad9f8ce883a35a"
PAPER_MM = {"A1": (594, 841), "A2": (420, 594)}


def read_metrics(path: Path, model_column: str, em_column: str, f1_column: str):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    metrics = {}
    for row in rows:
        key = (row[model_column], row["condition"])
        if key in metrics:
            raise ValueError(f"{path}: duplicate score group {key}")
        values = tuple(float(row[column]) for column in (em_column, f1_column))
        if not all(0 <= value <= 100 for value in values):
            raise ValueError(f"{path}: invalid scores for {key}")
        metrics[key] = tuple(f"{value:.2f}" for value in values)
    return metrics


def table_rows(source: str):
    """Yield cells of LaTeX and Markdown tables, ignoring formatting commands."""
    for line in source.splitlines():
        line = line.strip()
        if "&" in line and line.endswith(r"\\"):
            cells = line[:-2].split("&")
        elif line.startswith("|") and line.endswith("|"):
            cells = line.strip("|").split("|")
        else:
            continue
        yield [re.sub(r"\\[A-Za-z]+", "", cell).replace("{", "").replace("}", "")
               .replace("*", "").strip() for cell in cells]


def version_label(label: str):
    label = label.lower().replace(",", "").replace("_", " ")
    if re.search(r"\b(?:1k|1000)\b", label):
        return "pilot_1k"
    if re.search(r"\b(?:5k|5000)\b", label):
        return "main_5k"
    if re.search(r"\bbase\b", label):
        return "base"
    return None


def has_score_sequence(cells, expected):
    actual = SCORE.findall(" ".join(cells))
    n = len(expected)
    return any(actual[index:index + n] == list(expected)
               for index in range(len(actual) - n + 1))


def check_main_table(path: Path, metrics: dict, conditions: tuple[str, ...]):
    rows = list(table_rows(path.read_text(encoding="utf-8")))
    for version in VERSIONS:
        labelled = [row for row in rows if version_label(row[0]) == version]
        # The report puts all three conditions on one row per version. The
        # technical companion labels each condition on a separate row. The talk can use
        # either format, or a smaller RAG-only table.
        expected = tuple(score for condition in CONDITIONS for score in metrics[version, condition])
        if any(has_score_sequence(row[1:], expected) for row in labelled):
            continue
        for condition in conditions:
            pair = metrics[version, condition]
            if not any((condition.replace("_", " ") in row[0].lower()
                        or (conditions == ("rag",) and
                            not any(c.replace("_", " ") in row[0].lower() for c in CONDITIONS)))
                       and has_score_sequence(row[1:], pair) for row in labelled):
                raise ValueError(f"{path}: missing or inconsistent {version} {condition} scores "
                                 f"(expected {' / '.join(pair)})")


def check_baseline_table(path: Path, metrics: dict):
    rows = list(table_rows(path.read_text(encoding="utf-8")))
    for (model, condition), expected in metrics.items():
        model_family = {"qwen2.5_1.5b_instruct_4bit": "qwen2.5",
                        "smollm2_1.7b_instruct_mlx_4bit": "smollm2"}[model]
        condition_label = condition.replace("_", " ")
        if not any(len(row) >= 4 and model_family in row[0].lower()
                   and condition_label in row[1].lower()
                   and has_score_sequence(row[2:4], expected) for row in rows):
            raise ValueError(f"{path}: missing or inconsistent baseline scores for {model}, {condition}")


def check_conditional_baseline(path: Path, metrics: dict):
    rows = list(table_rows(path.read_text(encoding="utf-8")))
    for condition in CONDITIONS:
        expected = tuple(score for model in BASELINE_MODELS for score in metrics[model, condition])
        if not any(row[0].lower() == condition.replace("_", " ")
                   and has_score_sequence(row[1:], expected) for row in rows):
            raise ValueError(f"{path}: missing or inconsistent baseline {condition} scores")


def check_kev_table(path: Path, metrics_path: Path, include_em: bool):
    labels = {
        "fixed_top2": {"fixed top-2"},
        "fixed_top5": {"fixed top-5"},
        "binary_sufficiency": {"sufficiency gate", "binary sufficiency"},
        "candidate_verifier": {"candidate verifier", "candidate verification"},
        "passage_rerank_top2": {"kev-ranked top-2"},
    }
    rows = list(table_rows(path.read_text(encoding="utf-8")))
    with metrics_path.open(newline="", encoding="utf-8") as handle:
        metrics = {row["arm"]: row for row in csv.DictReader(handle)}
    if set(metrics) != set(labels):
        raise ValueError("Published Kev semantic metrics contain unexpected groups")
    for arm, row_labels in labels.items():
        metric = metrics[arm]
        expected = [str(round(int(metric["questions"]) * float(metric["exact_match"]) / 100))]
        if include_em:
            expected.append(f"{float(metric['exact_match']):.2f}")
        expected.extend((f"{float(metric['f1']):.2f}", f"{float(metric['mean_seconds']):.3f}"))
        if not any(row[0].lower() in row_labels and row[1:] == expected for row in rows):
            raise ValueError(f"{path}: missing or inconsistent {arm} accuracy or timing")


def pdf_geometry(path: Path, pdfinfo: str):
    result = subprocess.run([pdfinfo, str(path)], check=True, capture_output=True, text=True,
                            env={**os.environ, "LC_ALL": "C"})
    count = re.search(r"^Pages:\s+(\d+)\s*$", result.stdout, re.MULTILINE)
    size = re.search(r"^Page size:\s+([\d.]+) x ([\d.]+) pts", result.stdout, re.MULTILINE)
    if not count or not size:
        raise ValueError(f"{path}: pdfinfo did not report the page count and dimensions")
    return int(count.group(1)), tuple(float(value) * 25.4 / 72 for value in size.groups())


def check_poster_pdf(path: Path, pdfinfo: str, paper_size: str, expected_digest: str | None = None):
    pages, dimensions = pdf_geometry(path, pdfinfo)
    if pages != 1:
        raise ValueError(f"{path}: expected one page, found {pages}")
    if any(abs(actual - expected) > 1 for actual, expected in zip(sorted(dimensions), PAPER_MM[paper_size])):
        raise ValueError(f"{path}: expected {paper_size}, found {dimensions[0]:.1f} × {dimensions[1]:.1f} mm")
    metadata = {"pages": pages, "paper_size": paper_size, "dimensions_mm": [round(x, 1) for x in dimensions]}
    if expected_digest is not None:
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != expected_digest:
            raise ValueError(f"{path}: SHA-256 differs from the submitted poster")
        metadata["sha256"] = digest
    return metadata


def find_pdfinfo() -> str:
    path = shutil.which("pdfinfo")
    if path:
        return path
    raise ValueError("pdfinfo was not found. Install Poppler or supply --pdfinfo /path/to/pdfinfo.")


def verify(root: Path, pdfinfo: str):
    report = root / "docs/report/project-report"
    official = root / "docs/poster/project-poster.pdf"
    companion = root / "docs/poster/technical-companion"
    talk = root / "docs/presentation/project-talk.md"
    baseline = read_metrics(root / BASELINE_METRICS, "model_id", "exact_match_percent", "f1_percent")
    main_metrics = read_metrics(root / MAIN_METRICS, "version", "exact_match", "f1")
    if set(main_metrics) != {(version, condition) for version in VERSIONS for condition in CONDITIONS}:
        raise ValueError("Published Qwen3 metrics are missing or contain unexpected groups")
    if set(baseline) != {(model, condition) for model in BASELINE_MODELS for condition in CONDITIONS}:
        raise ValueError("Published baseline metrics are missing or contain unexpected groups")

    check_baseline_table(report.with_suffix(".tex"), baseline)
    check_main_table(report.with_suffix(".tex"), main_metrics, CONDITIONS)
    for source in (companion.with_suffix(".tex"), talk):
        check_conditional_baseline(source, baseline)
        check_main_table(source, main_metrics, CONDITIONS)
        check_kev_table(source, root / KEV_METRICS, include_em=source == talk)

    report_pages, _ = pdf_geometry(report.with_suffix(".pdf"), pdfinfo)
    if not 4 <= report_pages <= 6:
        raise ValueError(f"Project report must have 4–6 pages, found {report_pages}")
    return {
        "status": "passed",
        "baseline_groups_each_in_report_companion_and_talk_sources": len(baseline),
        "qwen3_groups_each_in_report_companion_and_talk_sources": len(main_metrics),
        "kev_groups_each_in_companion_and_talk_sources": 5,
        "report_pages": report_pages,
        "submitted_poster": check_poster_pdf(official, pdfinfo, "A2", OFFICIAL_POSTER_SHA256),
        "technical_companion": check_poster_pdf(companion.with_suffix(".pdf"), pdfinfo, "A1"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="project checkout (default: this repository)")
    parser.add_argument("--pdfinfo", help="Poppler pdfinfo executable (default: search PATH)")
    args = parser.parse_args()
    try:
        result = verify(args.root.resolve(), args.pdfinfo or find_pdfinfo())
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
