from __future__ import annotations

import json
from pathlib import Path

import pytest

import triviaqa_rag.final_evaluation as final_evaluation
from triviaqa_rag.config import GenerationConfig
from triviaqa_rag.evidence import Chunk
from triviaqa_rag.final_evaluation import (
    AuditError,
    FinalEvaluationProtocol,
    FreezeConflictError,
    LocalTokenizerAdapter,
    ModelSpec,
    audit_final_evaluation,
    build_shared_context_plan,
    fit_shared_messages,
    freeze_protocol,
    run_final_evaluation,
)
from triviaqa_rag.generator import MLXGenerator
from triviaqa_rag.cli import build_parser
from triviaqa_rag.provenance import FingerprintMismatch, text_hash, write_jsonl
from triviaqa_rag.runner import DataPaths


class FakeTokenizer:
    def __init__(self, multiplier: int = 1):
        self.multiplier = multiplier
        self.chat_template = f"template={multiplier}"
        self.chat_template_sha256 = text_hash(self.chat_template)

    def render(self, messages: list[dict]) -> str:
        return f"template={self.multiplier}\n" + json.dumps(messages, sort_keys=True)

    def count(self, text: str) -> int:
        return len(text.split()) * self.multiplier


class FakeGenerator:
    load_seconds = 0.01

    def __init__(self, spec: ModelSpec):
        self.spec = spec

    def render_messages(self, messages: list[dict]) -> str:
        multiplier = 1 if self.spec.model_id == "qwen" else 2
        return f"template={multiplier}\n" + json.dumps(messages, sort_keys=True)

    def count_tokens(self, text: str) -> int:
        multiplier = 1 if self.spec.model_id == "qwen" else 2
        return len(text.split()) * multiplier

    def generate_raw(self, prompt: str) -> str:
        return "Answer: Ada Lovelace\nignored"

    def generate(self, prompt: str) -> str:
        return "Ada Lovelace"

    def provenance(self) -> dict:
        return {
            "repo_id": self.spec.repo_id,
            "revision": self.spec.revision,
            "local_path": str(self.spec.local_path),
            "artifact_tree_sha256": self.spec.artifact_tree_sha256,
        }


class TrackingGenerator(FakeGenerator):
    def __init__(self, spec: ModelSpec, events: list[tuple[str, str]]):
        super().__init__(spec)
        self.events = events

    def close(self) -> None:
        self.events.append(("release", self.spec.model_id))


class FailingTrackingGenerator(TrackingGenerator):
    def render_messages(self, messages: list[dict]) -> str:
        raise RuntimeError("simulated model failure")


def question(qid: str = "q1") -> dict:
    return {
        "QuestionId": qid,
        "QuestionText": "Who wrote the notes?",
        "Answer": {
            "Value": "Ada Lovelace",
            "Aliases": ["Ada Lovelace"],
            "NormalizedAliases": ["ada lovelace"],
        },
        "EntityPages": [{"Filename": "Ada.txt", "Title": "Ada"}],
        "SearchResults": [],
    }


def chunk(index: int, text: str) -> Chunk:
    return Chunk(
        filename="Ada.txt",
        title="Ada",
        doc_source="Wikipedia",
        doc_index=0,
        chunk_index=index,
        start_char=0,
        end_char=len(text),
        start_word=0,
        end_word=len(text.split()),
        text=text,
    )


def protocol(tmp_path: Path) -> FinalEvaluationProtocol:
    return FinalEvaluationProtocol(
        models=(
            ModelSpec(
                model_id="qwen",
                repo_id="example/qwen",
                revision="qwen-revision",
                local_path=tmp_path / "qwen",
                license="Apache-2.0",
                artifact_tree_sha256="qwen-tree",
            ),
            ModelSpec(
                model_id="smol",
                repo_id="example/smol",
                revision="smol-revision",
                local_path=tmp_path / "smol",
                license="Apache-2.0",
                artifact_tree_sha256="smol-tree",
            ),
        ),
        smoke_limit=1,
        test_limit=1,
    )


def data_paths(tmp_path: Path, questions: list[dict]) -> DataPaths:
    data_dir = tmp_path / "data"
    split_dir = data_dir / "splits"
    evidence_dir = data_dir / "evidence/wikipedia"
    split_dir.mkdir(parents=True)
    evidence_dir.mkdir(parents=True)
    write_jsonl(split_dir / "validation.jsonl", questions)
    write_jsonl(split_dir / "test.jsonl", questions)
    (split_dir.parent / "split_manifest.json").write_text(
        json.dumps(
            {
                "archive": {"sha256": "archive"},
                "split_rule": {"validation": "fixture", "test": "fixture"},
            }
        )
    )
    (data_dir / "evidence_manifest.json").write_text("{}")
    (tmp_path / "archive").write_bytes(b"fixture")
    (evidence_dir / "Ada.txt").write_text(
        "Ada Lovelace wrote the notes. " * 20,
        encoding="utf-8",
    )
    return DataPaths(
        split_dir=split_dir,
        evidence_dir=evidence_dir,
        evidence_manifest=data_dir / "evidence_manifest.json",
        archive_path=tmp_path / "archive",
    )


def test_generator_raw_output_is_cleaned_only_by_generate() -> None:
    generator = MLXGenerator.__new__(MLXGenerator)
    generator._generate_fn = lambda *args, **kwargs: "Answer: Ada Lovelace\nignored"
    generator.model = object()
    generator.tokenizer = object()
    generator.generation = GenerationConfig()
    generator._sampler = object()

    assert generator.generate_raw("prompt") == "Answer: Ada Lovelace\nignored"
    assert generator.generate("prompt") == "Ada Lovelace"


def test_shared_context_uses_one_message_prefix_for_both_tokenizers() -> None:
    chunks = [
        chunk(0, " ".join(["first"] * 20)),
        chunk(1, " ".join(["second"] * 20)),
        chunk(2, " ".join(["third"] * 20)),
    ]
    fitted = fit_shared_messages(
        "Who wrote the notes?",
        "rag",
        chunks,
        [FakeTokenizer(), FakeTokenizer(multiplier=2)],
        GenerationConfig(max_input_tokens=180),
    )

    assert fitted.included == chunks[:2]
    assert fitted.dropped_count == 1
    assert fitted.context_messages_sha256 == fitted.context_messages_sha256
    assert all(count <= 180 for count in fitted.token_counts)
    assert len(set(fitted.prompt_hashes)) == 2
    assert fitted.messages[1]["content"].count("[") == 2


def test_local_tokenizer_adapter_rejects_missing_native_template() -> None:
    with pytest.raises(ValueError, match="chat template"):
        LocalTokenizerAdapter(object(), "")


def test_run_is_resumable_and_auditable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = data_paths(tmp_path, [question()])
    config = protocol(tmp_path)
    tokenizers = {
        "qwen": FakeTokenizer(),
        "smol": FakeTokenizer(multiplier=2),
    }
    plan = build_shared_context_plan(
        config,
        phase="smoke",
        questions=[question()],
        paths=paths,
        tokenizers=tokenizers,
    )
    assert len(plan) == 3
    assert {row["condition"] for row in plan} == {
        "closed_book",
        "rag",
        "oracle",
    }

    output_root = tmp_path / "runs"
    first = run_final_evaluation(
        config,
        phase="smoke",
        questions=[question()],
        paths=paths,
        output_root=output_root,
        run_name="smoke",
        tokenizers=tokenizers,
        generator_factory=lambda spec: FakeGenerator(spec),
    )
    assert first["complete"]
    assert first["successful"]
    assert first["actual_output_count"] == 6

    def must_not_load(spec: ModelSpec):
        raise AssertionError(f"completed model unexpectedly loaded: {spec.model_id}")

    second = run_final_evaluation(
        config,
        phase="smoke",
        questions=[question()],
        paths=paths,
        output_root=output_root,
        run_name="smoke",
        tokenizers=tokenizers,
        generator_factory=must_not_load,
    )
    assert second["actual_output_count"] == 6
    audit = audit_final_evaluation(
        config,
        phase="smoke",
        questions=[question()],
        paths=paths,
        run_dir=output_root / "smoke",
    )
    assert audit["passed"]
    assert audit["logical_outputs"] == 6


def test_resume_rejects_changed_protocol_context_and_model(
    tmp_path: Path,
) -> None:
    paths = data_paths(tmp_path, [question()])
    config = protocol(tmp_path)
    tokenizers = {
        "qwen": FakeTokenizer(),
        "smol": FakeTokenizer(multiplier=2),
    }
    output_root = tmp_path / "runs"
    run_final_evaluation(
        config,
        phase="smoke",
        questions=[question()],
        paths=paths,
        output_root=output_root,
        run_name="resume",
        tokenizers=tokenizers,
        generator_factory=lambda spec: FakeGenerator(spec),
    )

    changed_model = ModelSpec(
        model_id="qwen",
        repo_id="example/other-qwen",
        revision="other-revision",
        local_path=tmp_path / "qwen",
        license="Apache-2.0",
        artifact_tree_sha256="qwen-tree",
    )
    with pytest.raises(FingerprintMismatch, match="fingerprint"):
        run_final_evaluation(
                FinalEvaluationProtocol(
                    models=(changed_model, config.models[1]),
                    smoke_limit=1,
                    test_limit=1,
                ),
            phase="smoke",
            questions=[question()],
            paths=paths,
            output_root=output_root,
            run_name="resume",
            tokenizers=tokenizers,
            generator_factory=lambda spec: FakeGenerator(spec),
        )

    plan_path = output_root / "resume" / "context_plan.jsonl"
    rows = [
        json.loads(line)
        for line in plan_path.read_text(encoding="utf-8").splitlines()
    ]
    rows[0]["evidence_context_sha256"] = "tampered"
    write_jsonl(plan_path, rows)
    with pytest.raises((FingerprintMismatch, ValueError), match="plan|context|fingerprint"):
        audit_final_evaluation(
            config,
            phase="smoke",
            questions=[question()],
            paths=paths,
            run_dir=output_root / "resume",
        )


def test_phase_slice_and_duplicates_are_rejected(tmp_path: Path) -> None:
    second = question("q2")
    paths = data_paths(tmp_path, [question(), second])
    config = protocol(tmp_path)
    tokenizers = {
        "qwen": FakeTokenizer(),
        "smol": FakeTokenizer(multiplier=2),
    }

    with pytest.raises(ValueError, match="phase"):
        build_shared_context_plan(
            config,
            phase="not-a-phase",
            questions=[question()],
            paths=paths,
            tokenizers=tokenizers,
        )
    with pytest.raises(ValueError, match="duplicate"):
        build_shared_context_plan(
            config,
            phase="smoke",
            questions=[question(), question()],
            paths=paths,
            tokenizers=tokenizers,
        )
    with pytest.raises(ValueError, match="limit|slice|20"):
        build_shared_context_plan(
            FinalEvaluationProtocol(
                models=config.models,
                smoke_limit=2,
                test_limit=1,
            ),
            phase="smoke",
            questions=[question()],
            paths=paths,
            tokenizers=tokenizers,
        )


def test_audit_rejects_duplicate_result_keys(
    tmp_path: Path,
) -> None:
    paths = data_paths(tmp_path, [question()])
    config = protocol(tmp_path)
    tokenizers = {
        "qwen": FakeTokenizer(),
        "smol": FakeTokenizer(multiplier=2),
    }
    output_root = tmp_path / "runs"
    run_final_evaluation(
        config,
        phase="smoke",
        questions=[question()],
        paths=paths,
        output_root=output_root,
        run_name="duplicate",
        tokenizers=tokenizers,
        generator_factory=lambda spec: FakeGenerator(spec),
    )
    row_path = output_root / "duplicate/results/qwen/closed_book.jsonl"
    row = json.loads(row_path.read_text(encoding="utf-8").splitlines()[0])
    with row_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    with pytest.raises(AuditError, match="duplicate"):
        audit_final_evaluation(
            config,
            phase="smoke",
            questions=[question()],
            paths=paths,
            run_dir=output_root / "duplicate",
        )


def _completed_run(
    tmp_path: Path,
    run_name: str,
) -> tuple[FinalEvaluationProtocol, DataPaths, Path]:
    paths = data_paths(tmp_path, [question()])
    config = protocol(tmp_path)
    output_root = tmp_path / "runs"
    run_final_evaluation(
        config,
        phase="smoke",
        questions=[question()],
        paths=paths,
        output_root=output_root,
        run_name=run_name,
        tokenizers={
            "qwen": FakeTokenizer(),
            "smol": FakeTokenizer(multiplier=2),
        },
        generator_factory=lambda spec: FakeGenerator(spec),
    )
    return config, paths, output_root / run_name


@pytest.mark.parametrize("tamper", ["delete", "duplicate"])
def test_audit_requires_exact_six_summary_groups(
    tmp_path: Path,
    tamper: str,
) -> None:
    config, paths, run_dir = _completed_run(tmp_path, tamper)
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if tamper == "delete":
        summary["conditions"].pop()
    else:
        summary["conditions"].append(dict(summary["conditions"][0]))
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(AuditError, match="exactly six|six unique"):
        audit_final_evaluation(
            config,
            phase="smoke",
            questions=[question()],
            paths=paths,
            run_dir=run_dir,
        )


def test_audit_recomputes_each_row_official_score(tmp_path: Path) -> None:
    config, paths, run_dir = _completed_run(tmp_path, "row-score")
    row_path = run_dir / "results/qwen/closed_book.jsonl"
    rows = [
        json.loads(line)
        for line in row_path.read_text(encoding="utf-8").splitlines()
    ]
    rows[0]["official"]["exact_match"] = 0.0
    write_jsonl(row_path, rows)

    with pytest.raises(AuditError, match="per-row official score"):
        audit_final_evaluation(
            config,
            phase="smoke",
            questions=[question()],
            paths=paths,
            run_dir=run_dir,
        )


def test_model_is_released_before_next_factory_and_after_completion(
    tmp_path: Path,
) -> None:
    paths = data_paths(tmp_path, [question()])
    config = protocol(tmp_path)
    events: list[tuple[str, str]] = []

    def factory(spec: ModelSpec):
        if spec.model_id == "smol":
            assert ("release", "qwen") in events
        events.append(("factory", spec.model_id))
        return TrackingGenerator(spec, events)

    run_final_evaluation(
        config,
        phase="smoke",
        questions=[question()],
        paths=paths,
        output_root=tmp_path / "runs",
        run_name="lifetime",
        tokenizers={
            "qwen": FakeTokenizer(),
            "smol": FakeTokenizer(multiplier=2),
        },
        generator_factory=factory,
    )

    assert events[:2] == [("factory", "qwen"), ("release", "qwen")]
    assert events[-1] == ("release", "smol")


def test_failed_model_is_released(tmp_path: Path) -> None:
    paths = data_paths(tmp_path, [question()])
    config = protocol(tmp_path)
    events: list[tuple[str, str]] = []

    with pytest.raises(RuntimeError, match="simulated model failure"):
        run_final_evaluation(
            config,
            phase="smoke",
            questions=[question()],
            paths=paths,
            output_root=tmp_path / "runs",
            run_name="failed-release",
            tokenizers={
                "qwen": FakeTokenizer(),
                "smol": FakeTokenizer(multiplier=2),
            },
            generator_factory=lambda spec: FailingTrackingGenerator(spec, events),
        )

    assert ("release", "qwen") in events


def test_freeze_refuses_different_contract_and_preserves_identical_timestamp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = protocol(tmp_path)
    draft_path = tmp_path / "draft.json"
    frozen_path = tmp_path / "frozen.json"
    draft_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "freeze_status": "draft",
                "protocol": config.to_dict(),
            }
        ),
        encoding="utf-8",
    )
    paths = data_paths(tmp_path, [question()])
    assets = {"fixed": True}
    monkeypatch.setattr(final_evaluation, "_canonical_contract_check", lambda _: None)
    monkeypatch.setattr(final_evaluation, "_freeze_assets", lambda *_: assets)

    first = freeze_protocol(draft_path, frozen_path, paths)
    first["frozen_at"] = "2026-10-31T00:00:00+00:00"
    frozen_path.write_text(json.dumps(first), encoding="utf-8")
    first_bytes = frozen_path.read_bytes()

    second = freeze_protocol(draft_path, frozen_path, paths)
    assert second["frozen_at"] == "2026-10-31T00:00:00+00:00"
    assert frozen_path.read_bytes() == first_bytes

    monkeypatch.setattr(
        final_evaluation,
        "_freeze_assets",
        lambda *_: {"fixed": False},
    )
    with pytest.raises(FreezeConflictError, match="different"):
        freeze_protocol(draft_path, frozen_path, paths)
    assert frozen_path.read_bytes() == first_bytes


def test_final_evaluation_cli_exposes_fixed_commands() -> None:
    parser = build_parser()
    smoke = parser.parse_args(
        [
            "final-evaluation-run",
            "--phase",
            "smoke",
            "--draft",
            "/tmp/draft.json",
        ]
    )
    frozen = parser.parse_args(
        [
            "final-evaluation-run",
            "--phase",
            "test",
            "--frozen",
            "/tmp/frozen.json",
        ]
    )
    audit = parser.parse_args(
        [
            "final-evaluation-audit",
            "--phase",
            "test",
            "--frozen",
            "/tmp/frozen.json",
            "--run-dir",
            "/tmp/run",
        ]
    )
    freeze = parser.parse_args(
        [
            "final-evaluation-freeze",
            "--draft",
            "/tmp/draft.json",
            "--output",
            "/tmp/frozen.json",
        ]
    )

    assert smoke.phase == "smoke"
    assert smoke.draft == "/tmp/draft.json"
    assert frozen.phase == "test"
    assert frozen.frozen == "/tmp/frozen.json"
    assert audit.phase == "test"
    assert freeze.output == "/tmp/frozen.json"
