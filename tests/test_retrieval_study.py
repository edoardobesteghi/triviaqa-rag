from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from triviaqa_rag.config import GenerationConfig
from triviaqa_rag.evidence import Chunk
from triviaqa_rag.provenance import append_jsonl, read_jsonl, write_jsonl
from triviaqa_rag.retrieval_study import (
    BASELINE_POLICY,
    CANDIDATE_POLICIES,
    TFIDF_POLICY,
    TITLE_POLICY,
    RetrievalStudyConfig,
    TFIDFCosineIndex,
    TitleBM25Index,
    _retrieval_row,
    build_frozen_selection,
    create_retrieval_study_context,
    load_policy_rows,
    rank_chunks,
    run_development,
    run_holdout,
    select_candidate_policy,
    select_validation_slices,
    title_scoring_text,
    validate_frozen_selection,
    write_frozen_selection,
)
from triviaqa_rag.runner import DataPaths


def make_chunk(
    index: int,
    text: str,
    *,
    title: str = "",
    filename: str | None = None,
) -> Chunk:
    return Chunk(
        filename=filename or f"{index}.txt",
        title=title,
        doc_source="fixture",
        doc_index=index,
        chunk_index=0,
        start_char=0,
        end_char=len(text),
        start_word=0,
        end_word=len(text.split()),
        text=text,
    )


def test_tfidf_cosine_uses_the_declared_weighting_and_numeric_values() -> None:
    apple_idf = math.log(3 / 2) + 1
    chunks = [
        make_chunk(0, "apple apple banana"),
        make_chunk(1, "banana cherry"),
    ]
    index = TFIDFCosineIndex(chunks)

    scored = index.score("apple banana")
    apple_twice_weight = (1 + math.log(2)) * apple_idf
    query_norm = math.sqrt(apple_idf**2 + 1)
    first_norm = math.sqrt(apple_twice_weight**2 + 1)
    first_cosine = ((apple_twice_weight * apple_idf) + 1) / (
        query_norm * first_norm
    )

    assert scored[0].chunk == chunks[0]
    assert scored[0].score == pytest.approx(first_cosine)
    assert scored[1].score == pytest.approx(1 / (query_norm * math.sqrt(1 + apple_idf**2)))


def test_tfidf_restricts_query_terms_to_the_corpus_vocabulary() -> None:
    chunks = [
        make_chunk(0, "alpha beta"),
        make_chunk(1, "alpha gamma"),
    ]
    index = TFIDFCosineIndex(chunks)

    assert index.score("alpha unseen") == index.score("alpha")


def test_title_bm25_adds_the_title_once_for_scoring_only() -> None:
    chunks = [
        make_chunk(0, "neutral evidence", title="Boston"),
        make_chunk(1, "neutral evidence", title="Chicago"),
    ]
    original = [chunk.provenance(include_text=True) for chunk in chunks]

    scored = TitleBM25Index(chunks).search("Chicago", 2)

    assert scored[0].chunk == chunks[1]
    assert scored[0].chunk.text == "neutral evidence"
    assert title_scoring_text(scored[0].chunk) == "Chicago neutral evidence"
    assert [chunk.provenance(include_text=True) for chunk in chunks] == original


@pytest.mark.parametrize("policy", [BASELINE_POLICY, TITLE_POLICY, TFIDF_POLICY])
def test_zero_vocabulary_and_score_ties_use_stable_chunk_order(policy: str) -> None:
    chunks = [
        make_chunk(0, "same words", filename="z.txt"),
        make_chunk(1, "same words", filename="a.txt"),
        make_chunk(0, "same words", filename="b.txt"),
    ]

    empty = rank_chunks(policy, "not-in-the-corpus", chunks, 3)
    tied = rank_chunks(policy, "same", chunks, 3)

    expected = sorted(
        chunks,
        key=lambda chunk: (
            chunk.doc_index,
            chunk.chunk_index,
            chunk.filename,
        ),
    )
    assert [item.chunk for item in empty] == expected
    assert [item.chunk for item in tied] == expected
    assert all(item.score == 0 for item in empty)


class FakeStudyGenerator:
    load_seconds = 0.0

    def __init__(self) -> None:
        self.generate_calls = 0

    def render_messages(self, messages: list[dict]) -> str:
        return "\n\n".join(message["content"] for message in messages)

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def generate(self, prompt: str) -> str:
        self.generate_calls += 1
        return "neutral"

    def provenance(self) -> dict:
        return {"fake": True}


def test_retrieval_rows_never_use_gold_answer_for_ranking(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    (evidence_dir / "subject.txt").write_text(
        "Alpha subject evidence. Alpha has one neutral item.",
        encoding="utf-8",
    )
    (evidence_dir / "other.txt").write_text(
        "Another neutral subject.",
        encoding="utf-8",
    )
    paths = DataPaths(
        split_dir=tmp_path / "splits",
        evidence_dir=evidence_dir,
        evidence_manifest=tmp_path / "evidence_manifest.json",
        archive_path=tmp_path / "archive",
    )
    config = RetrievalStudyConfig()
    common_question = {
        "QuestionId": "gold-boundary",
        "QuestionText": "What is the Alpha neutral item?",
        "EntityPages": [
            {"Filename": "subject.txt", "Title": "Alpha", "DocSource": "fixture"}
        ],
        "SearchResults": [
            {"Filename": "other.txt", "Title": "Other", "DocSource": "fixture"}
        ],
    }
    first_question = {
        **common_question,
        "Answer": {
            "Value": "one",
            "Aliases": ["one"],
            "NormalizedAliases": ["one"],
        },
    }
    changed_question = {
        **common_question,
        "Answer": {
            "Value": "unseen-secret-gold",
            "Aliases": ["unseen-secret-gold"],
            "NormalizedAliases": ["unseen-secret-gold"],
        },
    }

    for policy in (BASELINE_POLICY, TITLE_POLICY, TFIDF_POLICY):
        first, _ = _retrieval_row(
            first_question,
            policy,
            paths,
            config,
            "run",
            "development",
            0,
        )
        changed, _ = _retrieval_row(
            changed_question,
            policy,
            paths,
            config,
            "run",
            "development",
            0,
        )
        assert first["retrieved_chunks"] == changed["retrieved_chunks"]
        assert first["recall_at_1"] != changed["recall_at_1"]
        assert "unseen-secret-gold" not in str(first["retrieved_chunks"])


def test_selection_rule_is_lexicographic_and_uses_declared_tie_order() -> None:
    summaries = {
        BASELINE_POLICY: {
            "recall_at_1": 0.8,
            "recall_at_5": 0.9,
            "recall_at_10": 1.0,
        },
        TITLE_POLICY: {
            "recall_at_1": 0.7,
            "recall_at_5": 0.92,
            "recall_at_10": 0.95,
        },
        TFIDF_POLICY: {
            "recall_at_1": 0.9,
            "recall_at_5": 0.91,
            "recall_at_10": 0.99,
        },
    }
    assert select_candidate_policy(summaries) == TITLE_POLICY

    tied = {
        policy: {
            "recall_at_1": 0.7,
            "recall_at_5": 0.8,
            "recall_at_10": 0.9,
        }
        for policy in CANDIDATE_POLICIES
    }
    tied[BASELINE_POLICY] = {
        "recall_at_1": 1.0,
        "recall_at_5": 1.0,
        "recall_at_10": 1.0,
    }
    assert select_candidate_policy(tied) == TITLE_POLICY


def test_frozen_selection_rejects_tampering_and_foreign_run_fingerprint(
    tmp_path: Path,
) -> None:
    config = RetrievalStudyConfig()
    summaries = {
        BASELINE_POLICY: {
            "recall_at_1": 0.6,
            "recall_at_5": 0.8,
            "recall_at_10": 0.9,
        },
        TITLE_POLICY: {
            "recall_at_1": 0.7,
            "recall_at_5": 0.85,
            "recall_at_10": 0.92,
        },
        TFIDF_POLICY: {
            "recall_at_1": 0.65,
            "recall_at_5": 0.84,
            "recall_at_10": 0.93,
        },
    }
    frozen = build_frozen_selection(
        config=config,
        run_fingerprint="run-a",
        development_question_ids=[f"q{index}" for index in range(200)],
        summaries=summaries,
        development_rows_sha256="rows",
        evidence_manifest_sha256="evidence",
        split_sha256="split",
    )
    path = tmp_path / "selection_frozen.json"
    write_frozen_selection(path, frozen)

    loaded = validate_frozen_selection(
        path,
        run_fingerprint="run-a",
        config=config,
    )
    assert loaded["selected_policy"] == TITLE_POLICY

    with pytest.raises(ValueError, match="run fingerprint"):
        validate_frozen_selection(
            path,
            run_fingerprint="run-b",
            config=config,
        )

    tampered = dict(loaded)
    tampered["selected_policy"] = TFIDF_POLICY
    with pytest.raises(ValueError, match="hash"):
        validate_frozen_selection(
            tampered,
            run_fingerprint="run-a",
            config=config,
        )


def test_validation_slices_are_exact_bounded_and_disjoint(tmp_path: Path) -> None:
    split_dir = tmp_path / "splits"
    questions = [
        {
            "QuestionId": f"q{index}",
            "QuestionText": f"question {index}",
            "Answer": {"Value": f"answer {index}"},
        }
        for index in range(400)
    ]
    write_jsonl(split_dir / "validation.jsonl", questions)

    development, holdout = select_validation_slices(
        split_dir,
        RetrievalStudyConfig(),
    )

    assert len(development) == len(holdout) == 200
    assert {item["QuestionId"] for item in development}.isdisjoint(
        {item["QuestionId"] for item in holdout}
    )
    assert development[0]["QuestionId"] == "q0"
    assert holdout[-1]["QuestionId"] == "q399"

    with pytest.raises(ValueError, match="400"):
        select_validation_slices(
            split_dir,
            RetrievalStudyConfig(holdout_limit=201),
        )


def test_holdout_runner_records_absolute_validation_indices_without_inference(
    tmp_path: Path,
) -> None:
    split_dir = tmp_path / "processed/splits"
    evidence_dir = tmp_path / "processed/retrieval-study/evidence/wikipedia"
    evidence_dir.mkdir(parents=True)
    questions = [
        {
            "QuestionId": f"q{index}",
            "QuestionText": f"question {index}",
            "Answer": {
                "Value": f"answer {index}",
                "Aliases": [f"answer {index}"],
                "NormalizedAliases": [f"answer {index}"],
                "HumanAnswers": [],
            },
            "EntityPages": [],
            "SearchResults": [],
        }
        for index in range(400)
    ]
    write_jsonl(split_dir / "validation.jsonl", questions)
    (split_dir.parent / "split_manifest.json").write_text(
        json.dumps(
            {
                "archive": {"sha256": "archive"},
                "split_rule": {"validation": "fixture"},
            }
        ),
        encoding="utf-8",
    )
    evidence_manifest = (
        tmp_path / "processed/retrieval-study/evidence_manifest.json"
    )
    evidence_manifest.write_text(
        json.dumps(
            {
                "question_count": 400,
                "question_ids": [question["QuestionId"] for question in questions],
            }
        ),
        encoding="utf-8",
    )
    archive = tmp_path / "archive"
    archive.write_bytes(b"fixture")
    paths = DataPaths(
        split_dir=split_dir,
        evidence_dir=evidence_dir,
        evidence_manifest=evidence_manifest,
        archive_path=archive,
    )
    config = RetrievalStudyConfig()
    context = create_retrieval_study_context(
        config,
        paths,
        tmp_path / "model",
        tmp_path / "runs",
        "index-regression",
        model_tree_sha256="model",
    )
    run_development(context, config, paths)
    generator = FakeStudyGenerator()
    summary = run_holdout(
        context,
        config,
        paths,
        lambda: generator,
    )

    assert summary["successful"]
    assert generator.generate_calls == 200
    selection = json.loads(
        (context.run_dir / "selection_frozen.json").read_text(encoding="utf-8")
    )
    policies = (BASELINE_POLICY, selection["selected_policy"])
    for policy in policies:
        rows = read_jsonl(context.run_dir / "results" / f"{policy}.jsonl")
        assert [row["validation_index"] for row in rows] == list(range(200, 400))
        assert [row["question_id"] for row in rows] == [
            f"q{index}" for index in range(200, 400)
        ]


def test_resume_keeps_failure_history_and_rejects_stale_fingerprint(
    tmp_path: Path,
) -> None:
    path = tmp_path / "baseline.jsonl"
    allowed = {"q0"}
    common = {
        "run_fingerprint": "run-a",
        "policy": BASELINE_POLICY,
        "question_id": "q0",
    }
    append_jsonl(path, {**common, "error": "RuntimeError: transient", "prediction": ""})
    append_jsonl(path, {**common, "error": None, "prediction": "Ada Lovelace"})

    rows, failures = load_policy_rows(
        path,
        run_fingerprint="run-a",
        policy=BASELINE_POLICY,
        allowed_question_ids=allowed,
    )
    assert rows["q0"]["prediction"] == "Ada Lovelace"
    assert failures == 1

    append_jsonl(
        path,
        {
            **common,
            "run_fingerprint": "run-b",
            "error": None,
            "prediction": "Wrong run",
        },
    )
    with pytest.raises(ValueError, match="fingerprint"):
        load_policy_rows(
            path,
            run_fingerprint="run-a",
            policy=BASELINE_POLICY,
            allowed_question_ids=allowed,
        )
