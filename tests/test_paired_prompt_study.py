from __future__ import annotations

import json
from pathlib import Path

import pytest

from triviaqa_rag.config import GenerationConfig, PROMPT_SYSTEM
from triviaqa_rag.evidence import Chunk
from triviaqa_rag.paired_study import (
    CONCISE_PROMPT_VERSION,
    LEGACY_PROMPT_VERSION,
    PromptStudyConfig,
    create_study_context,
    fit_paired_prompts,
    run_prompt_study,
    select_validation_slice,
)
from triviaqa_rag.prompts import build_messages, get_prompt_spec
from triviaqa_rag.provenance import write_jsonl
from triviaqa_rag.runner import DataPaths


class WordGenerator:
    load_seconds = 0.01

    def render_messages(self, messages: list[dict]) -> str:
        return "\n\n".join(message["content"] for message in messages)

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def generate(self, prompt: str) -> str:
        return "Ada Lovelace"

    def provenance(self) -> dict:
        return {"fake": True}


def chunk(index: int, text: str = "evidence") -> Chunk:
    return Chunk(
        filename=f"{index}.txt",
        title=f"Title {index}",
        doc_source="fixture",
        doc_index=index,
        chunk_index=0,
        start_char=0,
        end_char=len(text),
        start_word=0,
        end_word=len(text.split()),
        text=text,
    )


def test_legacy_prompt_default_is_byte_for_byte_unchanged() -> None:
    default = build_messages("Question?", "closed_book", [])
    explicit = build_messages(
        "Question?",
        "closed_book",
        [],
        prompt_version=LEGACY_PROMPT_VERSION,
    )

    assert default == explicit
    assert default[0]["content"] == PROMPT_SYSTEM
    assert get_prompt_spec().version == LEGACY_PROMPT_VERSION


def test_candidate_prompt_is_explicit_and_changes_only_the_system_message() -> None:
    legacy = build_messages(
        "Question?",
        "rag",
        [chunk(0)],
        prompt_version=LEGACY_PROMPT_VERSION,
    )
    candidate = build_messages(
        "Question?",
        "rag",
        [chunk(0)],
        prompt_version=CONCISE_PROMPT_VERSION,
    )

    assert legacy[1] == candidate[1]
    assert legacy[0] != candidate[0]
    assert get_prompt_spec(CONCISE_PROMPT_VERSION).status == "locked"


def test_validation_slice_is_bounded_and_disjoint(tmp_path: Path) -> None:
    split_dir = tmp_path / "splits"
    write_jsonl(
        split_dir / "validation.jsonl",
        [{"QuestionId": f"q{index}"} for index in range(5)],
    )

    first = select_validation_slice(split_dir, offset=0, limit=2)
    second = select_validation_slice(split_dir, offset=2, limit=2)

    assert [item["QuestionId"] for item in first] == ["q0", "q1"]
    assert [item["QuestionId"] for item in second] == ["q2", "q3"]

    with pytest.raises(ValueError, match="offset"):
        select_validation_slice(split_dir, offset=-1, limit=1)
    with pytest.raises(ValueError, match="exceeds"):
        select_validation_slice(split_dir, offset=4, limit=2)
    with pytest.raises(ValueError, match="validation"):
        PromptStudyConfig(split="test").validate()


def test_paired_fitting_uses_one_context_prefix_for_both_prompts() -> None:
    generator = WordGenerator()
    chunks = [chunk(index, " ".join(["evidence"] * 18)) for index in range(4)]

    paired = fit_paired_prompts(
        "Question?",
        "oracle",
        chunks,
        renderer=generator.render_messages,
        token_counter=generator.count_tokens,
        generation=GenerationConfig(max_input_tokens=110),
    )

    assert paired["included_chunks"]
    assert len(paired["included_chunks"]) < len(chunks)
    assert (
        paired["chunk_ids_by_version"][LEGACY_PROMPT_VERSION]
        == paired["chunk_ids_by_version"][CONCISE_PROMPT_VERSION]
    )
    assert (
        paired["user_context_sha256_by_version"][LEGACY_PROMPT_VERSION]
        == paired["user_context_sha256_by_version"][CONCISE_PROMPT_VERSION]
    )
    assert all(
        tokens <= 110 for tokens in paired["token_counts_by_version"].values()
    )


def test_gold_answer_is_not_available_to_paired_generation_inputs() -> None:
    generator = WordGenerator()
    question = {
        "QuestionText": "What is the neutral item?",
        "Answer": {
            "Value": "unique-secret-gold",
            "Aliases": ["unique-secret-gold"],
            "NormalizedAliases": ["unique-secret-gold"],
        },
    }
    for condition in ("closed_book", "rag"):
        paired = fit_paired_prompts(
            question["QuestionText"],
            condition,
            [chunk(0, "neutral evidence")],
            renderer=generator.render_messages,
            token_counter=generator.count_tokens,
            generation=GenerationConfig(),
        )
        assert all(
            "unique-secret-gold" not in prompt
            for prompt in paired["prompts_by_version"].values()
        )


def test_study_context_manifest_records_variants_and_offset(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "processed"
    split_dir = data_dir / "splits"
    evidence_dir = tmp_path / "study-evidence/wikipedia"
    split_dir.mkdir(parents=True)
    evidence_dir.mkdir(parents=True)
    question = {
        "QuestionId": "q0",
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
    write_jsonl(split_dir / "validation.jsonl", [question, {**question, "QuestionId": "q1"}])
    (split_dir.parent / "split_manifest.json").write_text(
        json.dumps(
            {
                "archive": {"sha256": "archive"},
                "split_rule": {"validation": "fixture"},
            }
        ),
        encoding="utf-8",
    )
    evidence_manifest = tmp_path / "study-evidence/evidence_manifest.json"
    evidence_manifest.write_text("{}", encoding="utf-8")
    archive = tmp_path / "archive"
    archive.write_bytes(b"fixture")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")

    from triviaqa_rag.provenance import FingerprintMismatch

    paths = DataPaths(
        split_dir=split_dir,
        evidence_dir=evidence_dir,
        evidence_manifest=evidence_manifest,
        archive_path=archive,
    )
    settings = PromptStudyConfig(offset=1, limit=1)
    first = create_study_context(
        settings,
        paths,
        model_dir,
        tmp_path / "runs",
        "slice-1",
        model_tree_sha256="model",
    )

    assert first.manifest["validation_slice"]["offset"] == 1
    assert first.manifest["validation_slice"]["question_ids"] == ["q1"]
    assert {
        item["version"] for item in first.manifest["prompt_variants"]
    } == {LEGACY_PROMPT_VERSION, CONCISE_PROMPT_VERSION}

    with pytest.raises(FingerprintMismatch):
        create_study_context(
            PromptStudyConfig(offset=0, limit=1),
            paths,
            model_dir,
            tmp_path / "runs",
            "slice-1",
            model_tree_sha256="model",
        )


def test_study_run_writes_all_paired_rows_and_resumes(
    tmp_path: Path,
    fixtures_dir: Path,
) -> None:
    data_dir = tmp_path / "processed"
    split_dir = data_dir / "splits"
    evidence_dir = tmp_path / "study-evidence/wikipedia"
    split_dir.mkdir(parents=True)
    evidence_dir.mkdir(parents=True)
    question = json.loads(
        (fixtures_dir / "tiny_train.json").read_text(encoding="utf-8")
    )["Data"][0]
    write_jsonl(split_dir / "validation.jsonl", [question])
    (split_dir.parent / "split_manifest.json").write_text(
        json.dumps(
            {
                "archive": {"sha256": "archive"},
                "split_rule": {"validation": "fixture"},
            }
        ),
        encoding="utf-8",
    )
    evidence_manifest = tmp_path / "study-evidence/evidence_manifest.json"
    evidence_manifest.write_text("{}", encoding="utf-8")
    archive = tmp_path / "archive"
    archive.write_bytes(b"fixture")
    (evidence_dir / "Ada_Lovelace.txt").write_text(
        "Ada Lovelace wrote the Analytical Engine notes.",
        encoding="utf-8",
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    paths = DataPaths(
        split_dir=split_dir,
        evidence_dir=evidence_dir,
        evidence_manifest=evidence_manifest,
        archive_path=archive,
    )
    settings = PromptStudyConfig(limit=1)
    context = create_study_context(
        settings,
        paths,
        model_dir,
        tmp_path / "runs",
        "study",
        model_tree_sha256="model",
    )

    summary = run_prompt_study(
        context,
        settings,
        paths,
        WordGenerator,
    )

    assert summary["complete"]
    assert summary["successful"]
    assert summary["actual_output_count"] == 6
    assert (
        summary["paired_transitions"]["all_conditions"][
            "context_parity_mismatches"
        ]
        == 0
    )
    assert len((context.run_dir / "question_pairs.csv").read_text().splitlines()) == 4

    def must_not_load():
        raise AssertionError("completed study should not reload the model")

    resumed = run_prompt_study(
        context,
        settings,
        paths,
        must_not_load,
    )
    assert resumed["complete"]
    assert resumed["actual_output_count"] == 6
