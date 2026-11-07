from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from scripts.analyze_report_completion import (
    build_unique_index,
    build_holdout_index,
    context_alias_presence,
    read_jsonl_lines,
    safe_rate,
    validate_result_plan_alignment,
)
from triviaqa_rag.evidence import Chunk
from triviaqa_rag.metrics import retrieval_hits


def chunk(text: str, index: int = 0) -> Chunk:
    return Chunk(
        filename="evidence.txt",
        title="Evidence",
        doc_source="fixture",
        doc_index=0,
        chunk_index=index,
        start_char=0,
        end_char=len(text),
        start_word=0,
        end_word=len(text.split()),
        text=text,
    )


def test_jsonl_reader_keeps_unicode_line_separator_inside_one_record(
    tmp_path: Path,
) -> None:
    path = tmp_path / "rows.jsonl"
    rows = [
        {"question_id": "q1", "prediction": "left\u2028right"},
        {"question_id": "q2", "prediction": "second"},
    ]
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )

    assert read_jsonl_lines(path) == rows


def test_composite_index_rejects_duplicate_and_missing_rows() -> None:
    rows = [
        {"model_id": "m", "condition": "rag", "question_id": "q1"},
        {"model_id": "m", "condition": "rag", "question_id": "q1"},
    ]
    with pytest.raises(ValueError, match="duplicate"):
        build_unique_index(
            rows,
            ("model_id", "condition", "question_id"),
            "joined result",
        )

    index = build_unique_index(
        [{"model_id": "m", "condition": "rag", "question_id": "q1"}],
        ("model_id", "condition", "question_id"),
        "joined result",
    )
    with pytest.raises(ValueError, match="missing"):
        build_unique_index(
            index.values(),
            ("model_id", "condition", "question_id"),
            "joined result",
            expected_keys={
                ("m", "rag", "q1"),
                ("m", "rag", "q2"),
            },
        )


def test_alias_presence_uses_supplied_chunks_only() -> None:
    aliases = ["ada lovelace"]
    supplied = [chunk("Ada Lovelace wrote the notes.")]
    retrieved_but_dropped = chunk("No accepted answer here.", index=1)

    assert context_alias_presence(supplied, aliases) is True
    assert retrieval_hits(
        {"Answer": {"NormalizedAliases": aliases}},
        [retrieved_but_dropped],
    ) == (False, False, False, [])
    assert context_alias_presence([retrieved_but_dropped], aliases) is False


def test_conditional_rates_remain_undefined_for_empty_denominators() -> None:
    assert safe_rate(0, 0) is None
    assert safe_rate(2, 4) == 0.5


def test_holdout_index_rejects_cross_file_mislabeled_duplicate() -> None:
    policy_rows = {
        "baseline_bm25": [
            {"question_id": "q1", "policy": "baseline_bm25"},
            {"question_id": "q1", "policy": "tfidf_cosine"},
        ],
        "tfidf_cosine": [
            {"question_id": "q1", "policy": "tfidf_cosine"},
        ],
    }

    with pytest.raises(ValueError, match="baseline_bm25"):
        build_holdout_index(
            policy_rows,
            ["q1"],
            policies=("baseline_bm25", "tfidf_cosine"),
        )


def _alignment_fixture() -> tuple[dict, dict, dict, str]:
    supplied = chunk("Ada Lovelace wrote the notes.").provenance()
    plan = {
        "condition": "rag",
        "question_id": "q1",
        "question": "Who wrote the notes?",
        "phase": "test",
        "condition_uses_gold_for_context": False,
        "context_chunks": [supplied],
        "context_chunk_ids": ["evidence.txt#0"],
        "alias_recall_in_supplied_context": True,
        "evidence_context_sha256": "shared-context",
        "context_messages_sha256": "messages",
        "user_context_sha256": "user-context",
        "model_prompts": {
            "m": {
                "prompt_sha256": "prompt",
                "token_count": 12,
            }
        },
    }
    row = {
        "question_id": "q1",
        "question": "Who wrote the notes?",
        "model_id": "m",
        "condition": "rag",
        "phase": "test",
        "condition_uses_gold_for_context": False,
        "context_chunk_ids": ["evidence.txt#0"],
        "alias_recall_in_supplied_context": True,
        "shared_context_sha256": "shared-context",
        "context_messages_sha256": "messages",
        "user_context_sha256": "user-context",
        "prompt_sha256": "prompt",
        "context_tokens": 12,
        "run_fingerprint": "run",
    }
    question = {
        "QuestionId": "q1",
        "QuestionText": "Who wrote the notes?",
    }
    return plan, row, question, "run"


def test_result_plan_alignment_rejects_wrong_context_with_same_alias_flag() -> None:
    plan, row, question, fingerprint = _alignment_fixture()
    row["context_chunk_ids"] = ["other.txt#9"]

    with pytest.raises(ValueError, match="context chunk ids"):
        validate_result_plan_alignment(
            plan,
            row,
            question,
            model_id="m",
            expected_run_fingerprint=fingerprint,
        )


def test_declared_plan_context_ids_must_match_ordered_context_chunks() -> None:
    plan, row, question, fingerprint = _alignment_fixture()
    damaged_plan = deepcopy(plan)
    damaged_plan["context_chunk_ids"] = ["other.txt#9"]
    row["context_chunk_ids"] = ["other.txt#9"]

    with pytest.raises(ValueError, match="ordered context chunks"):
        validate_result_plan_alignment(
            damaged_plan,
            row,
            question,
            model_id="m",
            expected_run_fingerprint=fingerprint,
        )
