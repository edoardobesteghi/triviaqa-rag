from __future__ import annotations

import json
from pathlib import Path

import pytest

from triviaqa_rag.config import (
    BenchmarkConfig,
    GenerationConfig,
    PROMPT_EVIDENCE_HEADER,
)
from triviaqa_rag.evidence import Chunk
from triviaqa_rag.provenance import FingerprintMismatch, write_jsonl
from triviaqa_rag.prompts import build_messages, fit_prompt
from triviaqa_rag.runner import DataPaths, create_run_context, run_benchmark


class FakeGenerator:
    load_seconds = 0.01

    def render_messages(self, messages: list[dict]) -> str:
        return "\n\n".join(message["content"] for message in messages)

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def generate(self, prompt: str) -> str:
        return "Ada Lovelace"

    def provenance(self) -> dict:
        return {"fake": True}


class InterruptingGenerator(FakeGenerator):
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, prompt: str) -> str:
        self.calls += 1
        if self.calls == 2:
            raise KeyboardInterrupt("simulated interruption")
        return super().generate(prompt)


def fixture_question(path: Path) -> dict:
    return json.loads(path.read_text())["Data"][0]


def test_closed_book_and_evidence_prompts_are_isolated(fixtures_dir: Path) -> None:
    question = fixture_question(fixtures_dir / "tiny_train.json")
    closed = build_messages(question["QuestionText"], "closed_book", [])
    rag = build_messages(question["QuestionText"], "rag", [])
    assert "Evidence:" not in closed[1]["content"]
    assert PROMPT_EVIDENCE_HEADER.strip() in rag[1]["content"]
    assert closed[0] == rag[0]


def test_prompt_fitting_drops_evidence_to_respect_budget() -> None:
    chunks = [
        Chunk(
            filename=f"{index}.txt",
            title="",
            doc_source="",
            doc_index=index,
            chunk_index=0,
            start_char=0,
            end_char=50,
            start_word=0,
            end_word=10,
            text=" ".join(["evidence"] * 20),
        )
        for index in range(3)
    ]
    prompt, included, token_count = fit_prompt(
        "Question?",
        "rag",
        chunks,
        token_counter=lambda text: len(text.split()),
        generation=GenerationConfig(max_input_tokens=75),
    )
    assert included
    assert len(included) < len(chunks)
    assert token_count <= 75
    assert included[0] == chunks[0]
    assert "Evidence" in prompt


def test_run_context_rejects_changed_configuration(
    tmp_path: Path,
    fixtures_dir: Path,
) -> None:
    data_dir = tmp_path / "processed"
    split_dir = data_dir / "splits"
    evidence_dir = data_dir / "evidence/wikipedia"
    split_dir.mkdir(parents=True)
    evidence_dir.mkdir(parents=True)
    question = fixture_question(fixtures_dir / "tiny_train.json")
    write_jsonl(split_dir / "validation.jsonl", [question])
    (split_dir.parent / "split_manifest.json").write_text(
        json.dumps(
            {
                "archive": {"sha256": "archive"},
                "split_rule": {"validation": "fixture"},
            }
        )
    )
    (data_dir / "evidence_manifest.json").write_text("{}")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    paths = DataPaths(
        split_dir=split_dir,
        evidence_dir=evidence_dir,
        evidence_manifest=data_dir / "evidence_manifest.json",
        archive_path=tmp_path / "archive",
    )
    paths.archive_path.write_bytes(b"fixture")

    first = create_run_context(
        BenchmarkConfig(limit=1),
        paths,
        model_dir,
        tmp_path / "runs",
        "fixture",
        model_tree_sha256="model",
    )
    with pytest.raises(FingerprintMismatch):
        create_run_context(
            BenchmarkConfig(limit=1, rag_k=4),
            paths,
            model_dir,
            tmp_path / "runs",
            "fixture",
            model_tree_sha256="model",
        )
    assert first.manifest["corpus_assumption"].startswith(
        "Retrieval uses only each question"
    )


def test_missing_evidence_keeps_all_conditions_and_resumes(
    tmp_path: Path,
    fixtures_dir: Path,
) -> None:
    data_dir = tmp_path / "processed"
    split_dir = data_dir / "splits"
    evidence_dir = data_dir / "evidence/wikipedia"
    split_dir.mkdir(parents=True)
    evidence_dir.mkdir(parents=True)
    question = fixture_question(fixtures_dir / "tiny_train.json")
    write_jsonl(split_dir / "validation.jsonl", [question])
    (split_dir.parent / "split_manifest.json").write_text(
        json.dumps(
            {
                "archive": {"sha256": "archive"},
                "split_rule": {"validation": "fixture"},
            }
        )
    )
    (data_dir / "evidence_manifest.json").write_text("{}")
    (tmp_path / "archive").write_bytes(b"fixture")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    paths = DataPaths(
        split_dir=split_dir,
        evidence_dir=evidence_dir,
        evidence_manifest=data_dir / "evidence_manifest.json",
        archive_path=tmp_path / "archive",
    )
    settings = BenchmarkConfig(
        limit=1,
        generation=GenerationConfig(max_input_tokens=500),
    )
    context = create_run_context(
        settings,
        paths,
        model_dir,
        tmp_path / "runs",
        "fixture",
        model_tree_sha256="model",
    )

    first = run_benchmark(
        context,
        settings,
        paths,
        lambda: FakeGenerator(),
        resume=True,
    )
    assert first["complete"]
    assert len(first["conditions"]) == 3
    assert all(item["questions"] == 1 for item in first["conditions"])
    summary_before = (context.run_dir / "summary.json").read_bytes()

    def must_not_load():
        raise AssertionError("completed run should not reload the model")

    second = run_benchmark(
        context,
        settings,
        paths,
        must_not_load,
        resume=True,
    )
    assert second["complete"]
    assert (context.run_dir / "summary.json").read_bytes() == summary_before
    history = [
        json.loads(line)
        for line in (context.run_dir / "execution_history.jsonl").read_text().splitlines()
    ]
    assert [item["generated_rows"] for item in history] == [3, 0]
    oracle = [
        item for item in second["conditions"] if item["condition"] == "oracle"
    ][0]
    assert oracle["oracle_context_coverage"] == 0.0
    assert oracle["questions_with_missing_evidence"] == 1


def test_interrupted_partial_tail_resumes_without_corruption(
    tmp_path: Path,
    fixtures_dir: Path,
) -> None:
    data_dir = tmp_path / "processed"
    split_dir = data_dir / "splits"
    evidence_dir = data_dir / "evidence/wikipedia"
    split_dir.mkdir(parents=True)
    evidence_dir.mkdir(parents=True)
    first_question = fixture_question(fixtures_dir / "tiny_train.json")
    second_question = dict(first_question)
    second_question["QuestionId"] = "q2-resume"
    write_jsonl(
        split_dir / "validation.jsonl",
        [first_question, second_question],
    )
    (split_dir.parent / "split_manifest.json").write_text(
        json.dumps(
            {
                "archive": {"sha256": "archive"},
                "split_rule": {"validation": "fixture"},
            }
        )
    )
    (data_dir / "evidence_manifest.json").write_text("{}")
    (tmp_path / "archive").write_bytes(b"fixture")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    paths = DataPaths(
        split_dir=split_dir,
        evidence_dir=evidence_dir,
        evidence_manifest=data_dir / "evidence_manifest.json",
        archive_path=tmp_path / "archive",
    )
    settings = BenchmarkConfig(limit=2, conditions=("closed_book",))
    context = create_run_context(
        settings,
        paths,
        model_dir,
        tmp_path / "runs",
        "interrupted",
        model_tree_sha256="model",
    )

    with pytest.raises(KeyboardInterrupt, match="simulated"):
        run_benchmark(
            context,
            settings,
            paths,
            lambda: InterruptingGenerator(),
            resume=True,
        )

    result_path = context.run_dir / "results/closed_book.jsonl"
    with result_path.open("ab") as handle:
        handle.write(b'{"partial":')

    resumed = run_benchmark(
        context,
        settings,
        paths,
        lambda: FakeGenerator(),
        resume=True,
    )

    assert resumed["complete"]
    assert resumed["successful"]
    rows = [
        json.loads(line)
        for line in result_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["question_id"] for row in rows] == [
        first_question["QuestionId"],
        second_question["QuestionId"],
    ]
    assert all(not row["error"] for row in rows)
    assert result_path.read_bytes().endswith(b"\n")


def test_oracle_coverage_uses_actually_included_context(
    tmp_path: Path,
    fixtures_dir: Path,
) -> None:
    data_dir = tmp_path / "processed"
    split_dir = data_dir / "splits"
    evidence_dir = data_dir / "evidence/wikipedia"
    split_dir.mkdir(parents=True)
    evidence_dir.mkdir(parents=True)
    question = fixture_question(fixtures_dir / "tiny_train.json")
    write_jsonl(split_dir / "validation.jsonl", [question])
    (split_dir.parent / "split_manifest.json").write_text(
        json.dumps(
            {
                "archive": {"sha256": "archive"},
                "split_rule": {"validation": "fixture"},
            }
        )
    )
    (data_dir / "evidence_manifest.json").write_text("{}")
    (tmp_path / "archive").write_bytes(b"fixture")
    (evidence_dir / "Ada_Lovelace.txt").write_text(
        " ".join(["Ada Lovelace wrote engine notes."] * 20),
        encoding="utf-8",
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    paths = DataPaths(
        split_dir=split_dir,
        evidence_dir=evidence_dir,
        evidence_manifest=data_dir / "evidence_manifest.json",
        archive_path=tmp_path / "archive",
    )
    fake = FakeGenerator()
    _, _, base_tokens = fit_prompt(
        question["QuestionText"],
        "oracle",
        [],
        renderer=fake.render_messages,
        token_counter=fake.count_tokens,
    )
    settings = BenchmarkConfig(
        limit=1,
        conditions=("oracle",),
        generation=GenerationConfig(max_input_tokens=base_tokens),
    )
    context = create_run_context(
        settings,
        paths,
        model_dir,
        tmp_path / "runs",
        "oracle-truncation",
        model_tree_sha256="model",
    )

    summary = run_benchmark(
        context,
        settings,
        paths,
        lambda: fake,
        resume=True,
    )
    row = json.loads(
        (context.run_dir / "results/oracle.jsonl").read_text(encoding="utf-8")
    )

    assert row["oracle_context_candidate_available"] is True
    assert row["oracle_context_available"] is False
    assert summary["conditions"][0]["oracle_candidate_coverage"] == 1.0
    assert summary["conditions"][0]["oracle_context_coverage"] == 0.0

