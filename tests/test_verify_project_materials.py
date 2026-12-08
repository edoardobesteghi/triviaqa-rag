import pytest

from scripts.verify_project_materials import (
    CONDITIONS,
    MAIN_METRICS,
    ROOT,
    check_main_table,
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


def test_poster_condition_rows_and_bold_scores(tmp_path, metrics):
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
