from types import SimpleNamespace

import pytest

from scripts.verify_project_materials import (
    CONDITIONS,
    MAIN_METRICS,
    OFFICIAL_POSTER_SHA256,
    ROOT,
    check_main_table,
    check_poster_pdf,
    read_metrics,
)


@pytest.fixture
def metrics():
    return read_metrics(ROOT / MAIN_METRICS, "version", "exact_match", "f1")


def test_report_requires_pairs_in_condition_order(tmp_path, metrics):
    report = tmp_path / "report.tex"
    content = (
        "Base & 41.51/47.86 & 78.93/84.92 & 83.96/89.58 \\\\\n"
        "1k & 44.34/49.43 & 84.91/88.27 & 88.68/91.73 \\\\\n"
        "5k & 39.31/44.22 & 84.91/88.00 & 87.11/91.00 \\\\\n"
    )
    report.write_text(content)
    check_main_table(report, metrics, CONDITIONS)
    report.write_text(content.replace("84.91/88.00 & 87.11/91.00",
                                      "87.11/91.00 & 84.91/88.00"))
    with pytest.raises(ValueError, match="main_5k"):
        check_main_table(report, metrics, CONDITIONS)


def test_talk_rejects_copying_pilot_f1_to_main(tmp_path, metrics):
    talk = tmp_path / "talk.md"
    content = (
        "| Base | 78.93 | 84.92 |\n"
        "| 1k | **84.91** | 88.27 |\n"
        "| 5k | **84.91** | 88.00 |\n"
    )
    talk.write_text(content)
    check_main_table(talk, metrics, ("rag",))
    talk.write_text(content.replace("88.00", "88.27"))
    with pytest.raises(ValueError, match="main_5k rag"):
        check_main_table(talk, metrics, ("rag",))


def test_companion_condition_rows_and_bold_scores(tmp_path, metrics):
    poster = tmp_path / "poster.tex"
    versions = {"base": "Base", "pilot_1k": "1k", "main_5k": "5k"}
    rows = [
        f"{versions[version]} / {condition.replace('_', ' ')} & "
        f"\\bfseries{em} & {f1}" + r"\\"
        for (version, condition), (em, f1) in metrics.items()
    ]
    poster.write_text("\n".join(rows))
    check_main_table(poster, metrics, CONDITIONS)
    poster.write_text("\n".join(row for row in rows if not row.startswith("Base / oracle")))
    with pytest.raises(ValueError, match="base oracle"):
        check_main_table(poster, metrics, CONDITIONS)


@pytest.mark.parametrize(
    ("page_count", "size", "expected_error"),
    [(1, "1683.78 x 2383.94", "expected A2"), (2, "1190.55 x 1683.78", "expected one page")],
)
def test_submitted_poster_checks_page_count_and_dimensions(monkeypatch, page_count, size, expected_error):
    poster = ROOT / "docs/poster/project-poster.pdf"
    monkeypatch.setattr("subprocess.run", lambda *a, **kw: SimpleNamespace(
        stdout=f"Pages: {page_count}\nPage size: {size} pts\n"
    ))
    with pytest.raises(ValueError, match=expected_error):
        check_poster_pdf(poster, "pdfinfo", "A2", OFFICIAL_POSTER_SHA256)


def test_single_a2_page_with_wrong_digest_is_rejected(monkeypatch, tmp_path):
    poster = tmp_path / "project-poster.pdf"
    poster.write_bytes(b"substituted file")
    monkeypatch.setattr("subprocess.run", lambda *a, **kw: SimpleNamespace(
        stdout="Pages: 1\nPage size: 1190.55 x 1683.78 pts (A2)\n"
    ))
    with pytest.raises(ValueError, match="SHA-256"):
        check_poster_pdf(poster, "pdfinfo", "A2", OFFICIAL_POSTER_SHA256)
