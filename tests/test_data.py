from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest

from triviaqa_rag.config import SPLIT_SIZE
from triviaqa_rag.data import DataPreparationError, make_splits
from triviaqa_rag.provenance import append_jsonl, read_jsonl


def question(qid: str) -> dict:
    return {
        "QuestionId": qid,
        "QuestionText": "Question?",
        "Answer": {
            "Value": "answer",
            "Aliases": ["answer"],
            "NormalizedAliases": ["answer"],
            "HumanAnswers": [],
        },
        "EntityPages": [],
        "SearchResults": [],
    }


def payload(questions: list[dict]) -> dict:
    return {
        "Version": "1.0",
        "Domain": "Wikipedia",
        "Data": questions,
    }


def test_split_preserves_order_and_disjointness() -> None:
    train = [question(f"train-{index}") for index in range(SPLIT_SIZE + 3)]
    test = [question("test-1"), question("test-2")]

    splits = make_splits(payload(train), payload(test))

    assert len(splits["validation"]) == SPLIT_SIZE
    assert len(splits["train"]) == 3
    assert [item["QuestionId"] for item in splits["validation"][:2]] == [
        "train-0",
        "train-1",
    ]
    assert splits["train"][0]["QuestionId"] == f"train-{SPLIT_SIZE}"
    assert [item["QuestionId"] for item in splits["test"]] == ["test-1", "test-2"]


def test_split_rejects_cross_split_duplicate() -> None:
    train = [question(f"train-{index}") for index in range(SPLIT_SIZE)]
    test = [question("train-0")]
    with pytest.raises(DataPreparationError, match="across splits"):
        make_splits(payload(train), payload(test))


def test_split_rejects_empty_training_source() -> None:
    with pytest.raises(DataPreparationError, match="no questions"):
        make_splits(payload([]), payload([]))


def test_original_question_field_and_optional_human_answers_are_normalized() -> None:
    train = [question(f"train-{index}") for index in range(SPLIT_SIZE)]
    original = dict(train[0])
    original["Question"] = original.pop("QuestionText")
    original["Answer"] = {
        key: value
        for key, value in original["Answer"].items()
        if key != "HumanAnswers"
    }
    train[0] = original

    splits = make_splits(payload(train), payload([]))

    assert splits["validation"][0]["QuestionText"] == "Question?"
    assert "HumanAnswers" not in splits["validation"][0]["Answer"]


def test_git_style_patch_copy_does_not_use_unsafe_archive_member(
    tmp_path: Path,
) -> None:
    archive_path = tmp_path / "bad.tar"
    with tarfile.open(archive_path, "w") as archive:
        info = tarfile.TarInfo("../outside.txt")
        content = b"no"
        info.size = len(content)
        archive.addfile(info, io.BytesIO(content))

    from triviaqa_rag.data import _safe_member_name

    with pytest.raises(DataPreparationError, match="unsafe"):
        _safe_member_name("../outside.txt")


def test_resume_reader_repairs_only_an_unfinished_tail(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    path.write_text('{"ok": 1}\n{"partial":', encoding="utf-8")
    assert read_jsonl(path, repair_tail=True) == [{"ok": 1}]
    assert path.read_text(encoding="utf-8") == '{"ok": 1}\n'
    append_jsonl(path, {"ok": 2})
    assert read_jsonl(path) == [{"ok": 1}, {"ok": 2}]

    path.write_text('{"broken":\n{"ok": 2}\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        read_jsonl(path, repair_tail=True)


def test_valid_final_record_without_newline_is_preserved(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    path.write_text('{"ok": 1}', encoding="utf-8")
    assert read_jsonl(path, repair_tail=True) == [{"ok": 1}]
    assert path.read_bytes().endswith(b"\n")
    append_jsonl(path, {"ok": 2})
    assert read_jsonl(path) == [{"ok": 1}, {"ok": 2}]


def test_truncated_utf8_tail_is_removed_without_losing_prefix(
    tmp_path: Path,
) -> None:
    path = tmp_path / "results.jsonl"
    path.write_bytes(b'{"ok": 1}\n{"partial":"' + b"\xe2")
    assert read_jsonl(path, repair_tail=True) == [{"ok": 1}]
    assert path.read_bytes() == b'{"ok": 1}\n'


def test_jsonl_reader_keeps_unicode_line_separator_inside_string(
    tmp_path: Path,
) -> None:
    path = tmp_path / "results.jsonl"
    row = {"text": "first\u2028second"}
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    assert read_jsonl(path) == [row]

