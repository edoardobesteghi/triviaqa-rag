from __future__ import annotations

import csv
import gc
import json
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from .bm25 import BM25Index
from .config import (
    DATASET_URL,
    FINAL_TEST_EVIDENCE_DIR,
    MODEL_DIR,
    OUTPUT_DIR,
    PROCESSED_DIR,
    PROMPT_VERSION,
    SCORER_FILE,
    SCORER_REPO,
    SCORER_REVISION,
    SMOL_MODEL_DIR,
    SMOL_MODEL_REPO,
    SMOL_MODEL_REVISION,
    ChunkConfig,
    GenerationConfig,
)
from .data import (
    extract_evidence_for_questions,
    load_evidence,
    load_split,
    read_json,
)
from .evidence import Chunk, chunk_documents
from .generator import clean_prediction, memory_snapshot
from .metrics import (
    aggregate_official,
    chunk_has_answer,
    oracle_chunks,
    retrieval_aliases,
    retrieval_hits,
    score_prediction,
)
from .model_preparation import (
    ModelSpec,
    artifact_tree_sha256,
    qwen_model_spec,
    smol_model_spec,
)
from .prompts import build_messages, get_prompt_spec
from .provenance import (
    FingerprintMismatch,
    append_jsonl,
    atomic_write_json,
    ensure_run_identity,
    read_jsonl,
    sha256_file,
    stable_hash,
    text_hash,
    tree_hash,
    write_jsonl,
)
from .runner import DataPaths


FINAL_CONDITIONS = ("closed_book", "rag", "oracle")


class AuditError(ValueError):
    """Raised when a final-evaluation artifact violates its contract."""


class FreezeConflictError(FileExistsError):
    """Raised when an existing frozen protocol has a different contract."""


class TokenizerLike(Protocol):
    chat_template: str
    chat_template_sha256: str

    def render_messages(self, messages: list[dict]) -> str: ...

    def count_tokens(self, text: str) -> int: ...


class GeneratorLike(Protocol):
    load_seconds: float

    def render_messages(self, messages: list[dict]) -> str: ...

    def count_tokens(self, text: str) -> int: ...

    def generate_raw(self, prompt: str) -> str: ...

    def provenance(self) -> dict: ...


class LocalTokenizerAdapter:
    """A local-only tokenizer used only for context planning."""

    def __init__(self, tokenizer, chat_template: str):
        if not isinstance(chat_template, str) or not chat_template.strip():
            raise ValueError("tokenizer has no native chat template")
        self.tokenizer = tokenizer
        self.chat_template = chat_template
        self.chat_template_sha256 = text_hash(chat_template)

    @classmethod
    def from_directory(cls, path: Path) -> LocalTokenizerAdapter:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            path,
            local_files_only=True,
            trust_remote_code=False,
        )
        template = getattr(tokenizer, "chat_template", None)
        if not isinstance(template, str) or not template.strip():
            raise ValueError(f"tokenizer has no native chat template: {path}")
        return cls(tokenizer, template)

    def render_messages(self, messages: list[dict]) -> str:
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))


@dataclass(frozen=True)
class FinalEvaluationProtocol:
    name: str = "triviaqa-two-model-final-v1"
    models: tuple[ModelSpec, ModelSpec] = (
        qwen_model_spec(MODEL_DIR),
        smol_model_spec(SMOL_MODEL_DIR),
    )
    conditions: tuple[str, ...] = FINAL_CONDITIONS
    retrieval_k: int = 10
    rag_k: int = 5
    chunk: ChunkConfig = ChunkConfig(words=140, overlap=40)
    generation: GenerationConfig = GenerationConfig(
        max_new_tokens=24,
        max_input_tokens=3_072,
    )
    prompt_version: str = PROMPT_VERSION
    smoke_split: str = "validation"
    smoke_offset: int = 0
    smoke_limit: int = 20
    test_split: str = "test"
    test_offset: int = 0
    test_limit: int = 318

    def validate(self) -> None:
        if self.name != "triviaqa-two-model-final-v1":
            raise ValueError("final evaluation protocol name is fixed")
        if self.conditions != FINAL_CONDITIONS:
            raise ValueError("conditions must be closed_book, rag, oracle in order")
        if self.retrieval_k != 10 or self.rag_k != 5:
            raise ValueError("final evaluation requires top-10 retrieval and top-5 RAG")
        if self.chunk != ChunkConfig(words=140, overlap=40):
            raise ValueError("final evaluation requires 140-word chunks with 40 overlap")
        if self.generation != GenerationConfig(
            max_new_tokens=24,
            max_input_tokens=3_072,
        ):
            raise ValueError(
                "final evaluation requires greedy-compatible 24-token generation "
                "and a 3,072-token input budget"
            )
        if self.prompt_version != PROMPT_VERSION:
            raise ValueError("final evaluation requires the unchanged legacy prompt")
        get_prompt_spec(self.prompt_version)
        if (
            self.smoke_split != "validation"
            or self.smoke_offset != 0
            or self.smoke_limit <= 0
        ):
            raise ValueError("smoke phase must start at validation offset 0")
        if (
            self.test_split != "test"
            or self.test_offset != 0
            or self.test_limit <= 0
        ):
            raise ValueError("test phase must start at test offset 0")
        if len(self.models) != 2:
            raise ValueError("final evaluation requires exactly two models")
        if len({model.model_id for model in self.models}) != 2:
            raise ValueError("final evaluation model ids must be unique")
        for model in self.models:
            model.validate()
        self.chunk.validate()
        self.generation.validate()

    def to_dict(self) -> dict:
        value = asdict(self)
        value["models"] = [model.to_dict() for model in self.models]
        value["conditions"] = list(self.conditions)
        return value

    @classmethod
    def from_dict(cls, value: dict) -> FinalEvaluationProtocol:
        data = dict(value)
        data["models"] = tuple(
            ModelSpec.from_dict(model) for model in data["models"]
        )
        data["conditions"] = tuple(data["conditions"])
        data["chunk"] = ChunkConfig(**data["chunk"])
        data["generation"] = GenerationConfig(**data["generation"])
        return cls(**data)


def canonical_final_evaluation_protocol() -> FinalEvaluationProtocol:
    return FinalEvaluationProtocol(
        models=(
            qwen_model_spec(MODEL_DIR),
            smol_model_spec(SMOL_MODEL_DIR),
        )
    )


def phase_spec(protocol: FinalEvaluationProtocol, phase: str) -> tuple[str, int, int]:
    protocol.validate()
    if phase == "smoke":
        return protocol.smoke_split, protocol.smoke_offset, protocol.smoke_limit
    if phase == "test":
        return protocol.test_split, protocol.test_offset, protocol.test_limit
    raise ValueError(f"unknown final-evaluation phase: {phase}")


def expected_questions(
    protocol: FinalEvaluationProtocol,
    phase: str,
    paths: DataPaths,
) -> list[dict]:
    split, offset, limit = phase_spec(protocol, phase)
    questions = load_split(paths.split_dir, split)
    end = offset + limit
    if end > len(questions):
        raise ValueError(
            f"{phase} slice {split}[{offset}:{end}] exceeds {len(questions)} questions"
        )
    selected = questions[offset:end]
    ids = [question["QuestionId"] for question in selected]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate question id in {phase} slice")
    return selected


def _validate_supplied_questions(
    protocol: FinalEvaluationProtocol,
    phase: str,
    questions: list[dict],
    paths: DataPaths,
) -> None:
    expected = expected_questions(protocol, phase, paths)
    supplied_ids = [question["QuestionId"] for question in questions]
    expected_ids = [question["QuestionId"] for question in expected]
    if len(set(supplied_ids)) != len(supplied_ids):
        raise ValueError(f"duplicate question id in supplied {phase} questions")
    if supplied_ids != expected_ids:
        raise ValueError(
            f"supplied questions do not match the fixed {phase} slice "
            f"limit={protocol.smoke_limit if phase == 'smoke' else protocol.test_limit}"
        )


def _render(adapter, messages: list[dict]) -> str:
    render = getattr(adapter, "render_messages", None)
    if render is None:
        render = adapter.render
    return render(messages)


def _count(adapter, text: str) -> int:
    counter = getattr(adapter, "count_tokens", None)
    if counter is None:
        counter = adapter.count
    return int(counter(text))


@dataclass(frozen=True)
class SharedContextFit:
    messages: list[dict]
    included: list[Chunk]
    prompts: list[str]
    token_counts: list[int]
    prompt_hashes: list[str]
    context_messages_sha256: str
    user_context_sha256: str
    dropped_count: int


def fit_shared_messages(
    question: str,
    condition: str,
    chunks: list[Chunk],
    tokenizers: list,
    generation: GenerationConfig,
) -> SharedContextFit:
    if not tokenizers:
        raise ValueError("at least one tokenizer is required")
    fitted = list(chunks)
    while True:
        messages = build_messages(
            question,
            condition,
            fitted,
            prompt_version=PROMPT_VERSION,
        )
        prompts = [_render(tokenizer, messages) for tokenizer in tokenizers]
        counts = [
            _count(tokenizer, prompt)
            for tokenizer, prompt in zip(tokenizers, prompts, strict=True)
        ]
        if all(count <= generation.max_input_tokens for count in counts):
            return SharedContextFit(
                messages=messages,
                included=fitted,
                prompts=prompts,
                token_counts=counts,
                prompt_hashes=[text_hash(prompt) for prompt in prompts],
                context_messages_sha256=stable_hash(messages),
                user_context_sha256=text_hash(messages[1]["content"]),
                dropped_count=len(chunks) - len(fitted),
            )
        if not fitted:
            raise ValueError(
                f"question prompt cannot fit both tokenizers within "
                f"{generation.max_input_tokens} tokens"
            )
        fitted.pop()


def _implementation_hash() -> str:
    package_root = Path(__file__).resolve().parent
    paths = [
        path
        for path in package_root.rglob("*.py")
        if "__pycache__" not in path.parts
    ]
    return tree_hash(paths, root=package_root)


def _evidence_tree_hash(paths: DataPaths) -> str:
    files = [path for path in paths.evidence_dir.rglob("*") if path.is_file()]
    return tree_hash(files, root=paths.evidence_dir)


def _base_fingerprint_inputs(
    protocol: FinalEvaluationProtocol,
    phase: str,
    questions: list[dict],
    paths: DataPaths,
) -> dict:
    split, offset, limit = phase_spec(protocol, phase)
    split_path = paths.split_dir / f"{split}.jsonl"
    split_manifest_path = paths.split_dir.parent / "split_manifest.json"
    scorer_path = (
        Path(__file__).resolve().parent
        / "vendor/triviaqa/evaluation/triviaqa_evaluation.py"
    )
    return {
        "protocol": protocol.to_dict(),
        "phase": phase,
        "dataset_url": DATASET_URL,
        "question_slice": {
            "split": split,
            "offset": offset,
            "limit": limit,
            "question_ids": [question["QuestionId"] for question in questions],
        },
        "split_sha256": sha256_file(split_path),
        "split_manifest_sha256": sha256_file(split_manifest_path),
        "evidence_manifest_sha256": sha256_file(paths.evidence_manifest),
        "evidence_tree_sha256": _evidence_tree_hash(paths),
        "models": [model.to_dict() for model in protocol.models],
        "prompt": get_prompt_spec(protocol.prompt_version).to_dict(),
        "scorer_sha256": sha256_file(scorer_path),
        "implementation_sha256": _implementation_hash(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "pyproject_sha256": sha256_file(
                Path(__file__).resolve().parent.parent / "pyproject.toml"
            ),
            "lock_sha256": sha256_file(
                Path(__file__).resolve().parent.parent / "uv.lock"
            ),
        },
    }


def _base_fingerprint(
    protocol: FinalEvaluationProtocol,
    phase: str,
    questions: list[dict],
    paths: DataPaths,
) -> tuple[str, dict]:
    inputs = _base_fingerprint_inputs(protocol, phase, questions, paths)
    return stable_hash(inputs), inputs


def _plan_row(
    protocol: FinalEvaluationProtocol,
    phase: str,
    question: dict,
    question_index: int,
    condition: str,
    documents: list[dict],
    missing: list[str],
    chunks: list[Chunk],
    ranked,
    relevant_oracle: list[Chunk],
    tokenizers: dict[str, TokenizerLike],
    base_fingerprint: str | None,
) -> dict:
    ranked_chunks = [item.chunk for item in ranked]
    hit_1, hit_5, hit_10, hit_positions = retrieval_hits(
        question,
        ranked_chunks,
    )
    if condition == "closed_book":
        candidates: list[Chunk] = []
    elif condition == "rag":
        candidates = ranked_chunks[: protocol.rag_k]
    else:
        candidates = relevant_oracle
    ordered_tokenizers = [tokenizers[model.model_id] for model in protocol.models]
    fitted = fit_shared_messages(
        question["QuestionText"],
        condition,
        candidates,
        ordered_tokenizers,
        protocol.generation,
    )
    model_prompts = {}
    for model, prompt, count, prompt_hash in zip(
        protocol.models,
        fitted.prompts,
        fitted.token_counts,
        fitted.prompt_hashes,
        strict=True,
    ):
        model_prompts[model.model_id] = {
            "prompt": prompt,
            "prompt_sha256": prompt_hash,
            "token_count": count,
            "chat_template_sha256": tokenizers[
                model.model_id
            ].chat_template_sha256,
            "chat_template": tokenizers[model.model_id].chat_template,
        }
    evidence_context_sha256 = stable_hash(
        {
            "question": question["QuestionText"],
            "condition": condition,
            "chunks": [
                item.provenance(include_text=True)
                for item in fitted.included
            ],
        }
    )
    alias_recall_in_supplied_context = any(
        chunk_has_answer(item, retrieval_aliases(question))
        for item in fitted.included
    )
    return {
        "schema_version": 1,
        "base_fingerprint": base_fingerprint or "",
        "phase": phase,
        "split": protocol.smoke_split if phase == "smoke" else protocol.test_split,
        "question_index": question_index,
        "question_id": question["QuestionId"],
        "question": question["QuestionText"],
        "condition": condition,
        "messages": fitted.messages,
        "context_messages_sha256": fitted.context_messages_sha256,
        "user_context_sha256": fitted.user_context_sha256,
        "evidence_context_sha256": evidence_context_sha256,
        "model_prompts": model_prompts,
        "retrieved_chunks": [
            {
                **item.chunk.provenance(include_text=True),
                "bm25_score": item.score,
                "rank": rank,
            }
            for rank, item in enumerate(ranked, start=1)
        ],
        "context_chunks": [
            item.provenance(include_text=True) for item in fitted.included
        ],
        "context_chunk_ids": [item.chunk_id for item in fitted.included],
        "candidate_chunk_count": len(candidates),
        "included_chunk_count": len(fitted.included),
        "dropped_chunk_count": fitted.dropped_count,
        "context_truncated": len(fitted.included) < len(candidates),
        "retrieval_coverage": {
            "referenced_files": len(question.get("EntityPages", []))
            + len(question.get("SearchResults", [])),
            "found_files": len(documents),
            "missing_files": missing,
            "has_evidence": bool(documents),
            "candidate_chunks": len(chunks),
        },
        "retrieval": {
            "recall": {"1": hit_1, "5": hit_5, "10": hit_10},
            "first_hit_positions": hit_positions,
        },
        "oracle_context_candidate_available": bool(relevant_oracle),
        "oracle_context_available": condition == "oracle" and bool(fitted.included),
        "alias_recall_in_supplied_context": alias_recall_in_supplied_context,
        "condition_uses_gold_for_context": condition == "oracle",
        "prediction_gold_independent": True,
    }


def build_shared_context_plan(
    protocol: FinalEvaluationProtocol,
    phase: str,
    questions: list[dict],
    paths: DataPaths,
    tokenizers: dict[str, TokenizerLike],
    base_fingerprint: str | None = None,
) -> list[dict]:
    protocol.validate()
    _validate_supplied_questions(protocol, phase, questions, paths)
    expected_models = {model.model_id for model in protocol.models}
    if set(tokenizers) != expected_models:
        raise ValueError("tokenizer ids do not match the protocol model ids")
    rows = []
    for question_index, question in enumerate(questions):
        documents, missing = load_evidence(paths.evidence_dir, question)
        chunks = chunk_documents(documents, protocol.chunk)
        ranked = BM25Index(
            chunks,
            k1=1.5,
            b=0.75,
        ).search(question["QuestionText"], protocol.retrieval_k)
        relevant = oracle_chunks(question, chunks)
        for condition in protocol.conditions:
            rows.append(
                _plan_row(
                    protocol,
                    phase,
                    question,
                    question_index,
                    condition,
                    documents,
                    missing,
                    chunks,
                    ranked,
                    relevant,
                    tokenizers,
                    base_fingerprint,
                )
            )
    return rows


def _validate_plan_rows(
    protocol: FinalEvaluationProtocol,
    phase: str,
    questions: list[dict],
    rows: list[dict],
    base_fingerprint: str | None = None,
) -> None:
    expected_ids = [question["QuestionId"] for question in questions]
    expected_keys = [
        (qid, condition)
        for qid in expected_ids
        for condition in protocol.conditions
    ]
    actual_keys = [
        (row.get("question_id"), row.get("condition")) for row in rows
    ]
    if len(actual_keys) != len(set(actual_keys)):
        raise AuditError("duplicate context plan key")
    if actual_keys != expected_keys:
        raise AuditError("context plan keys do not match the fixed phase slice")
    model_ids = [model.model_id for model in protocol.models]
    for row in rows:
        if row.get("phase") != phase:
            raise AuditError("context plan phase mismatch")
        if base_fingerprint is not None and row.get("base_fingerprint") != base_fingerprint:
            raise FingerprintMismatch("context plan base fingerprint mismatch")
        prompts = row.get("model_prompts", {})
        if set(prompts) != set(model_ids):
            raise AuditError("context plan model provenance mismatch")
        if row.get("user_context_sha256") != text_hash(row["messages"][1]["content"]):
            raise AuditError("context plan changed the shared user context")
        if stable_hash(row["messages"]) != row.get("context_messages_sha256"):
            raise AuditError("context plan message hash mismatch")
        for model_id in model_ids:
            item = prompts[model_id]
            if text_hash(item["prompt"]) != item["prompt_sha256"]:
                raise AuditError("context plan prompt hash mismatch")
            if text_hash(item.get("chat_template", "")) != item[
                "chat_template_sha256"
            ]:
                raise AuditError("context plan chat template hash mismatch")
            if int(item["token_count"]) > protocol.generation.max_input_tokens:
                raise AuditError("context plan exceeds the input token budget")


def _load_or_build_plan(
    protocol: FinalEvaluationProtocol,
    phase: str,
    questions: list[dict],
    paths: DataPaths,
    run_dir: Path,
    tokenizers: dict[str, TokenizerLike] | None,
    base_fingerprint: str,
) -> tuple[list[dict], str]:
    path = run_dir / "context_plan.jsonl"
    if path.exists():
        rows = read_jsonl(path, repair_tail=True)
        _validate_plan_rows(
            protocol,
            phase,
            questions,
            rows,
            base_fingerprint,
        )
    else:
        if tokenizers is None:
            tokenizers = {
                model.model_id: LocalTokenizerAdapter.from_directory(model.local_path)
                for model in protocol.models
            }
        rows = build_shared_context_plan(
            protocol,
            phase,
            questions,
            paths,
            tokenizers,
            base_fingerprint,
        )
        _validate_plan_rows(
            protocol,
            phase,
            questions,
            rows,
            base_fingerprint,
        )
        write_jsonl(path, rows)
    return rows, stable_hash(rows)


def _result_path(run_dir: Path, model_id: str, condition: str) -> Path:
    return run_dir / "results" / model_id / f"{condition}.jsonl"


def _load_results(
    run_dir: Path,
    protocol: FinalEvaluationProtocol,
    phase: str,
    questions: list[dict],
    run_fingerprint: str,
    plan_by_key: dict[tuple[str, str], dict],
) -> dict[tuple[str, str, str], dict]:
    rows = {}
    allowed_qids = {question["QuestionId"] for question in questions}
    for model in protocol.models:
        for condition in protocol.conditions:
            path = _result_path(run_dir, model.model_id, condition)
            for row in read_jsonl(path, repair_tail=True):
                if row.get("run_fingerprint") != run_fingerprint:
                    raise AuditError(f"stale result fingerprint in {path}")
                if row.get("phase") != phase:
                    raise AuditError(f"result phase mismatch in {path}")
                if row.get("model_id") != model.model_id:
                    raise AuditError(f"result model mismatch in {path}")
                if row.get("condition") != condition:
                    raise AuditError(f"result condition mismatch in {path}")
                qid = row.get("question_id")
                if qid not in allowed_qids:
                    raise AuditError(f"unexpected question id in {path}: {qid}")
                key = (model.model_id, condition, qid)
                if key in rows:
                    raise AuditError(f"duplicate completed result {key} in {path}")
                plan = plan_by_key[(qid, condition)]
                if row.get("shared_context_sha256") != plan["evidence_context_sha256"]:
                    raise AuditError(f"result context mismatch for {key}")
                prompt_item = plan["model_prompts"][model.model_id]
                if row.get("prompt_sha256") != prompt_item["prompt_sha256"]:
                    raise AuditError(f"result prompt mismatch for {key}")
                raw = row.get("raw_generated_text", "")
                if row.get("prediction") != clean_prediction(raw):
                    raise AuditError(f"raw/clean prediction mismatch for {key}")
                provenance = row.get("actual_model_provenance", {})
                if provenance.get("repo_id") != model.repo_id:
                    raise AuditError(f"result model repo mismatch for {key}")
                if provenance.get("revision") != model.revision:
                    raise AuditError(f"result model revision mismatch for {key}")
                tree = provenance.get(
                    "artifact_tree_sha256",
                    provenance.get("model_tree_sha256"),
                )
                if tree != model.artifact_tree_sha256:
                    raise AuditError(f"result model tree mismatch for {key}")
                rows[key] = row
    return rows


def _runtime_provenance(generator: GeneratorLike, spec: ModelSpec) -> dict:
    runtime = dict(generator.provenance())
    actual_tree = runtime.get(
        "artifact_tree_sha256",
        runtime.get("model_tree_sha256"),
    )
    if runtime.get("repo_id") != spec.repo_id:
        raise FingerprintMismatch("loaded generator repo_id does not match protocol")
    if runtime.get("revision") != spec.revision:
        raise FingerprintMismatch("loaded generator revision does not match protocol")
    if actual_tree != spec.artifact_tree_sha256:
        raise FingerprintMismatch("loaded generator tree hash does not match protocol")
    return {
        **spec.to_dict(),
        "runtime_repo_id": runtime.get("repo_id"),
        "runtime_revision": runtime.get("revision"),
        "artifact_tree_sha256": actual_tree,
        "model_tree_sha256": runtime.get("model_tree_sha256"),
        "load_seconds": generator.load_seconds,
        "decoding": "greedy",
    }


def _make_result_row(
    plan: dict,
    model: ModelSpec,
    generator: GeneratorLike,
    raw: str,
    prediction: str,
    error: str | None,
    generation_ms: float,
) -> dict:
    question = {
        "QuestionId": plan["question_id"],
        "Answer": plan["_gold_answer"],
    }
    exact_match, f1 = score_prediction(question, prediction)
    prompt_item = plan["model_prompts"][model.model_id]
    return {
        "schema_version": 1,
        "phase": plan["phase"],
        "run_fingerprint": plan["_run_fingerprint"],
        "question_index": plan["question_index"],
        "question_id": plan["question_id"],
        "question": plan["question"],
        "model_id": model.model_id,
        "condition": plan["condition"],
        "raw_generated_text": raw,
        "prediction": prediction,
        "error": error,
        "official": {"exact_match": exact_match, "f1": f1},
        "shared_context_sha256": plan["evidence_context_sha256"],
        "context_messages_sha256": plan["context_messages_sha256"],
        "user_context_sha256": plan["user_context_sha256"],
        "prompt_sha256": prompt_item["prompt_sha256"],
        "context_tokens": prompt_item["token_count"],
        "chat_template_sha256": prompt_item["chat_template_sha256"],
        "context_chunk_ids": plan["context_chunk_ids"],
        "retrieval": plan["retrieval"],
        "retrieval_coverage": plan["retrieval_coverage"],
        "oracle_context_available": plan["oracle_context_available"],
        "oracle_context_candidate_available": plan[
            "oracle_context_candidate_available"
        ],
        "alias_recall_in_supplied_context": plan[
            "alias_recall_in_supplied_context"
        ],
        "condition_uses_gold_for_context": plan[
            "condition_uses_gold_for_context"
        ],
        "prediction_gold_independent": plan["prediction_gold_independent"],
        "prediction_cleanup": "existing_answer_independent_clean_prediction",
        "actual_model_provenance": _runtime_provenance(generator, model),
        "generation": {
            "decoding": "greedy",
            "max_new_tokens": 24,
            "max_input_tokens": 3072,
        },
        "timing": {"generation_ms": generation_ms},
    }


def _write_predictions(
    run_dir: Path,
    protocol: FinalEvaluationProtocol,
    rows: dict[tuple[str, str, str], dict],
    questions: list[dict],
) -> None:
    for model in protocol.models:
        for condition in protocol.conditions:
            values = {
                question["QuestionId"]: rows[
                    (model.model_id, condition, question["QuestionId"])
                ]["prediction"]
                for question in questions
                if (model.model_id, condition, question["QuestionId"]) in rows
            }
            atomic_write_json(
                run_dir
                / "predictions"
                / model.model_id
                / f"{condition}.json",
                values,
            )


def _mean(values: list[float | int | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return sum(present) / len(present) if present else None


def _condition_summary(
    model: ModelSpec,
    condition: str,
    rows: list[dict],
    question_by_id: dict[str, dict],
) -> dict:
    predictions = {row["question_id"]: row["prediction"] for row in rows}
    return {
        "model_id": model.model_id,
        "repo_id": model.repo_id,
        "revision": model.revision,
        "artifact_tree_sha256": model.artifact_tree_sha256,
        "condition": condition,
        "questions": len(rows),
        "prediction_count": len(predictions),
        "error_count": sum(bool(row["error"]) for row in rows),
        "empty_prediction_count": sum(not row["prediction"] for row in rows),
        "official_scorer": aggregate_official(
            [question_by_id[row["question_id"]] for row in rows],
            predictions,
        ),
        "recall_at_1": _mean(
            [row["retrieval"]["recall"]["1"] for row in rows]
        ),
        "recall_at_5": _mean(
            [row["retrieval"]["recall"]["5"] for row in rows]
        ),
        "recall_at_10": _mean(
            [row["retrieval"]["recall"]["10"] for row in rows]
        ),
        "oracle_context_coverage": (
            _mean([row["oracle_context_available"] for row in rows])
            if condition == "oracle"
            else None
        ),
        "oracle_candidate_coverage": (
            _mean([row["oracle_context_candidate_available"] for row in rows])
            if condition == "oracle"
            else None
        ),
        "alias_recall_in_supplied_context": _mean(
            [row["alias_recall_in_supplied_context"] for row in rows]
        ),
        "mean_context_tokens": _mean([row["context_tokens"] for row in rows]),
        "mean_generation_ms": _mean(
            [row["timing"]["generation_ms"] for row in rows]
        ),
    }


def _summary(
    run_dir: Path,
    protocol: FinalEvaluationProtocol,
    phase: str,
    questions: list[dict],
    results: dict[tuple[str, str, str], dict],
    execution_seconds: float,
) -> dict:
    groups = []
    question_by_id = {question["QuestionId"]: question for question in questions}
    for model in protocol.models:
        for condition in protocol.conditions:
            rows = [
                results[(model.model_id, condition, question["QuestionId"])]
                for question in questions
                if (model.model_id, condition, question["QuestionId"]) in results
            ]
            groups.append(
                _condition_summary(model, condition, rows, question_by_id)
            )
    expected_outputs = (
        len(questions) * len(protocol.conditions) * len(protocol.models)
    )
    complete = len(results) == expected_outputs
    summary = {
        "schema_version": 1,
        "phase": phase,
        "warning": (
            "Readiness smoke only: inspected validation[0:20], not test data."
            if phase == "smoke"
            else "Full frozen final test run."
        ),
        "complete": complete,
        "successful": complete
        and not any(row["error"] for row in results.values()),
        "question_count": len(questions),
        "question_ids": [question["QuestionId"] for question in questions],
        "expected_output_count": expected_outputs,
        "actual_output_count": len(results),
        "conditions": groups,
        "elapsed_seconds_current_execution": execution_seconds,
        "memory": memory_snapshot(),
        "models": [model.to_dict() for model in protocol.models],
        "protocol": protocol.to_dict(),
    }
    atomic_write_json(run_dir / "summary.json", summary)
    temporary = run_dir / "summary.csv.tmp"
    fields = [
        "model_id",
        "repo_id",
        "revision",
        "condition",
        "questions",
        "prediction_count",
        "error_count",
        "empty_prediction_count",
        "exact_match",
        "f1",
        "recall_at_1",
        "recall_at_5",
        "recall_at_10",
        "oracle_context_coverage",
        "oracle_candidate_coverage",
        "alias_recall_in_supplied_context",
        "mean_context_tokens",
        "mean_generation_ms",
    ]
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for group in groups:
            writer.writerow(
                {
                    **{
                        field: group[field]
                        for field in fields
                        if field in group
                    },
                    "exact_match": group["official_scorer"].get("exact_match"),
                    "f1": group["official_scorer"].get("f1"),
                }
            )
    os.replace(temporary, run_dir / "summary.csv")
    return summary


def _release_generator(generator: GeneratorLike | None) -> dict:
    errors = []
    close = getattr(generator, "close", None)
    if callable(close):
        try:
            close()
        except Exception as exc:
            errors.append(f"generator.close: {type(exc).__name__}: {exc}")
    if generator is not None:
        for attribute in ("model", "tokenizer", "_generate_fn", "_sampler"):
            try:
                setattr(generator, attribute, None)
            except Exception as exc:
                errors.append(
                    f"generator.{attribute}: {type(exc).__name__}: {exc}"
                )
    gc.collect()
    mx = sys.modules.get("mlx.core")
    cache_before = None
    cache_after = None
    if mx is not None:
        try:
            cache_before = int(mx.get_cache_memory())
            mx.clear_cache()
            cache_after = int(mx.get_cache_memory())
        except Exception as exc:
            errors.append(f"mlx cache cleanup: {type(exc).__name__}: {exc}")
    gc.collect()
    return {
        "cache_before_bytes": cache_before,
        "cache_after_bytes": cache_after,
        "errors": errors,
    }


def run_final_evaluation(
    protocol: FinalEvaluationProtocol,
    phase: str,
    questions: list[dict],
    paths: DataPaths,
    output_root: Path,
    run_name: str,
    tokenizers: dict[str, TokenizerLike] | None,
    generator_factory,
) -> dict:
    protocol.validate()
    _validate_supplied_questions(protocol, phase, questions, paths)
    run_dir = output_root / run_name
    base_fingerprint, fingerprint_inputs = _base_fingerprint(
        protocol,
        phase,
        questions,
        paths,
    )
    plan_rows, plan_sha256 = _load_or_build_plan(
        protocol,
        phase,
        questions,
        paths,
        run_dir,
        tokenizers,
        base_fingerprint,
    )
    run_fingerprint = stable_hash(
        {"base_fingerprint": base_fingerprint, "context_plan_sha256": plan_sha256}
    )
    manifest = {
        "schema_version": 1,
        "phase": phase,
        "run_name": run_name,
        "run_fingerprint": run_fingerprint,
        "fingerprint_inputs": fingerprint_inputs,
        "context_plan_sha256": plan_sha256,
        "expected_output_count": (
            len(questions) * len(protocol.conditions) * len(protocol.models)
        ),
        "context_policy": (
            "Longest candidate-chunk prefix whose unchanged legacy system/user "
            "messages fit both native chat templates within 3072 input tokens."
        ),
    }
    ensure_run_identity(run_dir, run_fingerprint, manifest)
    question_by_id = {question["QuestionId"]: question for question in questions}
    plan_by_key = {
        (row["question_id"], row["condition"]): {
            **row,
            "_gold_answer": question_by_id[row["question_id"]]["Answer"],
            "_run_fingerprint": run_fingerprint,
        }
        for row in plan_rows
    }
    results = _load_results(
        run_dir,
        protocol,
        phase,
        questions,
        run_fingerprint,
        plan_by_key,
    )
    started = time.perf_counter()
    for model in protocol.models:
        pending = [
            plan_by_key[(question["QuestionId"], condition)]
            for question in questions
            for condition in protocol.conditions
            if (model.model_id, condition, question["QuestionId"]) not in results
        ]
        if not pending:
            continue
        generator = None
        model_error = None
        generated = 0
        model_started = time.perf_counter()
        try:
            generator = generator_factory(model)
            _runtime_provenance(generator, model)
            for plan in pending:
                prompt = plan["model_prompts"][model.model_id]
                rendered = generator.render_messages(plan["messages"])
                count = generator.count_tokens(rendered)
                if rendered != prompt["prompt"] or count != prompt["token_count"]:
                    raise FingerprintMismatch(
                        f"{model.model_id} runtime chat template/tokenizer does "
                        "not reproduce the planned prompt"
                    )
            for plan in pending:
                prompt = plan["model_prompts"][model.model_id]["prompt"]
                raw = ""
                prediction = ""
                error = None
                generation_started = time.perf_counter()
                try:
                    raw = generator.generate_raw(prompt)
                    prediction = clean_prediction(raw)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                generation_ms = (time.perf_counter() - generation_started) * 1000
                row = _make_result_row(
                    plan,
                    model,
                    generator,
                    raw,
                    prediction,
                    error,
                    generation_ms,
                )
                append_jsonl(
                    _result_path(run_dir, model.model_id, plan["condition"]),
                    row,
                )
                results[
                    (model.model_id, plan["condition"], plan["question_id"])
                ] = row
                generated += 1
            append_jsonl(
                run_dir / "execution_history.jsonl",
                {
                    "recorded_at": datetime.now(timezone.utc).isoformat(),
                    "phase": phase,
                    "model_id": model.model_id,
                    "generated_rows": generated,
                    "elapsed_seconds": time.perf_counter() - model_started,
                    "model_load_seconds": generator.load_seconds,
                    "memory": memory_snapshot(),
                },
            )
        except BaseException as exc:
            model_error = exc
            raise
        finally:
            cleanup = _release_generator(generator)
            generator = None
            if cleanup["errors"]:
                message = "; ".join(cleanup["errors"])
                if model_error is not None:
                    model_error.add_note(f"generator cleanup failed: {message}")
                else:
                    raise RuntimeError(
                        f"generator cleanup failed after {model.model_id}: {message}"
                    )
    execution_seconds = time.perf_counter() - started
    _write_predictions(run_dir, protocol, results, questions)
    summary = _summary(
        run_dir,
        protocol,
        phase,
        questions,
        results,
        execution_seconds,
    )
    report = audit_final_evaluation(
        protocol,
        phase,
        questions,
        paths,
        run_dir,
    )
    atomic_write_json(run_dir / "audit.json", report)
    return summary


def audit_final_evaluation(
    protocol: FinalEvaluationProtocol,
    phase: str,
    questions: list[dict],
    paths: DataPaths,
    run_dir: Path,
) -> dict:
    protocol.validate()
    _validate_supplied_questions(protocol, phase, questions, paths)
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.is_file():
        raise AuditError(f"run manifest is missing: {manifest_path}")
    manifest = read_json(manifest_path)
    base_fingerprint, _ = _base_fingerprint(
        protocol,
        phase,
        questions,
        paths,
    )
    plan_path = run_dir / "context_plan.jsonl"
    if not plan_path.is_file():
        raise AuditError("context plan is missing")
    plan_rows = read_jsonl(plan_path)
    _validate_plan_rows(
        protocol,
        phase,
        questions,
        plan_rows,
        base_fingerprint,
    )
    plan_sha256 = stable_hash(plan_rows)
    run_fingerprint = stable_hash(
        {"base_fingerprint": base_fingerprint, "context_plan_sha256": plan_sha256}
    )
    if manifest.get("run_fingerprint") != run_fingerprint:
        raise AuditError("run manifest fingerprint does not match protocol/context")
    if manifest.get("phase") != phase:
        raise AuditError("run manifest phase mismatch")
    if manifest.get("context_plan_sha256") != plan_sha256:
        raise AuditError("run manifest context plan mismatch")
    plan_by_key = {
        (row["question_id"], row["condition"]): row for row in plan_rows
    }
    results = _load_results(
        run_dir,
        protocol,
        phase,
        questions,
        run_fingerprint,
        plan_by_key,
    )
    expected_outputs = (
        len(questions) * len(protocol.conditions) * len(protocol.models)
    )
    if len(results) != expected_outputs:
        raise AuditError(
            f"run has {len(results)} logical outputs; expected {expected_outputs}"
        )
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        raise AuditError("summary is missing")
    summary = read_json(summary_path)
    if summary.get("actual_output_count") != expected_outputs:
        raise AuditError("summary output count mismatch")
    if summary.get("complete") is not True:
        raise AuditError("summary does not mark the run complete")
    question_by_id = {question["QuestionId"]: question for question in questions}
    for (model_id, condition, qid), row in results.items():
        exact_match, f1 = score_prediction(
            question_by_id[qid],
            row["prediction"],
        )
        expected_row_score = {"exact_match": exact_match, "f1": f1}
        if row.get("official") != expected_row_score:
            raise AuditError(
                f"per-row official score mismatch for "
                f"{model_id}/{condition}/{qid}"
            )
    groups = summary.get("conditions")
    expected_keys = [
        (model.model_id, condition)
        for model in protocol.models
        for condition in protocol.conditions
    ]
    actual_keys = (
        [
            (group.get("model_id"), group.get("condition"))
            for group in groups
        ]
        if isinstance(groups, list)
        else []
    )
    if (
        len(actual_keys) != 6
        or len(set(actual_keys)) != 6
        or actual_keys != expected_keys
    ):
        raise AuditError(
            "summary must contain exactly six unique model-condition groups "
            "in protocol order"
        )
    actual_groups = {key: group for key, group in zip(actual_keys, groups, strict=True)}
    for model in protocol.models:
        for condition in protocol.conditions:
            rows = [
                results[(model.model_id, condition, question["QuestionId"])]
                for question in questions
            ]
            expected_group = _condition_summary(
                model,
                condition,
                rows,
                question_by_id,
            )
            if actual_groups[(model.model_id, condition)] != expected_group:
                raise AuditError(
                    f"summary aggregate mismatch for "
                    f"{model.model_id}/{condition}"
                )
    return {
        "schema_version": 1,
        "passed": True,
        "phase": phase,
        "run_fingerprint": run_fingerprint,
        "context_plan_sha256": plan_sha256,
        "question_count": len(questions),
        "logical_outputs": expected_outputs,
        "raw_outputs": sum(
            bool(row.get("raw_generated_text")) for row in results.values()
        ),
        "cleaned_predictions": sum(
            bool(row.get("prediction")) for row in results.values()
        ),
        "errors": sum(bool(row.get("error")) for row in results.values()),
        "models": [model.to_dict() for model in protocol.models],
    }


def prepare_test_evidence(
    archive_path: Path,
    split_dir: Path,
    evidence_dir: Path = FINAL_TEST_EVIDENCE_DIR,
) -> dict:
    questions = load_split(split_dir, "test")
    if len(questions) != 318:
        raise ValueError(f"final test must contain 318 questions, got {len(questions)}")
    return extract_evidence_for_questions(
        archive_path,
        questions,
        evidence_dir,
    )


def _draft_document(protocol: FinalEvaluationProtocol) -> dict:
    return {
        "schema_version": 1,
        "freeze_status": "draft",
        "protocol": protocol.to_dict(),
    }


def write_draft_protocol(
    path: Path,
    protocol: FinalEvaluationProtocol | None = None,
) -> dict:
    protocol = protocol or canonical_final_evaluation_protocol()
    protocol.validate()
    for model in protocol.models:
        if not model.local_path.is_dir() or not model.artifact_tree_sha256:
            raise FileNotFoundError(f"prepared model is missing: {model.local_path}")
        if artifact_tree_sha256(model.local_path) != model.artifact_tree_sha256:
            raise FingerprintMismatch(
                f"prepared model hash changed: {model.local_path}"
            )
    document = _draft_document(protocol)
    atomic_write_json(path, document)
    return document


def _canonical_contract_check(protocol: FinalEvaluationProtocol) -> None:
    protocol.validate()
    canonical = canonical_final_evaluation_protocol()
    expected = canonical.to_dict()
    actual = protocol.to_dict()
    for value in (expected, actual):
        for model in value["models"]:
            model["artifact_tree_sha256"] = ""
            model["source_tree_sha256"] = ""
    if actual != expected:
        raise ValueError("draft protocol does not match the fixed canonical design")
    if protocol.smoke_limit != 20 or protocol.test_limit != 318:
        raise ValueError("canonical protocol requires 20 smoke and 318 test questions")
    for model in protocol.models:
        if not model.artifact_tree_sha256:
            raise ValueError(f"missing prepared model hash for {model.model_id}")
        actual_tree = artifact_tree_sha256(model.local_path)
        if actual_tree != model.artifact_tree_sha256:
            raise FingerprintMismatch(f"model hash changed for {model.model_id}")
    if protocol.models[0].repo_id != canonical.models[0].repo_id:
        raise ValueError("Qwen converted artifact revision changed")
    if (
        protocol.models[1].repo_id != SMOL_MODEL_REPO
        or protocol.models[1].revision != SMOL_MODEL_REVISION
    ):
        raise ValueError("SmolLM2 source revision changed")


def _freeze_assets(protocol: FinalEvaluationProtocol, paths: DataPaths) -> dict:
    scorer_path = (
        Path(__file__).resolve().parent
        / "vendor/triviaqa/evaluation/triviaqa_evaluation.py"
    )
    source_manifest = (
        protocol.models[1].local_path / "conversion_manifest.json"
    )
    return {
        "dataset": {
            "source_url": DATASET_URL,
            "archive_sha256": sha256_file(paths.archive_path),
            "test_split_sha256": sha256_file(paths.split_dir / "test.jsonl"),
            "evidence_manifest_sha256": sha256_file(paths.evidence_manifest),
            "evidence_tree_sha256": _evidence_tree_hash(paths),
        },
        "models": [model.to_dict() for model in protocol.models],
        "conversion_manifest_sha256": sha256_file(source_manifest),
        "scorer": {
            "repo": SCORER_REPO,
            "revision": SCORER_REVISION,
            "path": SCORER_FILE,
            "sha256": sha256_file(scorer_path),
        },
        "implementation_sha256": _implementation_hash(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "pyproject_sha256": sha256_file(
                Path(__file__).resolve().parent.parent / "pyproject.toml"
            ),
            "lock_sha256": sha256_file(
                Path(__file__).resolve().parent.parent / "uv.lock"
            ),
        },
    }


def freeze_protocol(
    draft_path: Path,
    frozen_path: Path,
    paths: DataPaths,
) -> dict:
    draft = read_json(draft_path)
    if draft.get("freeze_status") != "draft":
        raise ValueError("freeze input must be a draft protocol")
    protocol = FinalEvaluationProtocol.from_dict(draft["protocol"])
    _canonical_contract_check(protocol)
    assets = _freeze_assets(protocol, paths)
    fingerprint = stable_hash(
        {
            "protocol": protocol.to_dict(),
            "assets": assets,
        }
    )
    frozen = {
        "schema_version": 1,
        "freeze_status": "frozen",
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "fingerprint": fingerprint,
        "protocol": protocol.to_dict(),
        "assets": assets,
    }
    if frozen_path.exists():
        existing = read_json(frozen_path)
        existing_fingerprint = existing.get("fingerprint")
        try:
            existing_protocol = FinalEvaluationProtocol.from_dict(
                existing["protocol"]
            )
            existing_assets = existing["assets"]
            existing_contract = stable_hash(
                {
                    "protocol": existing_protocol.to_dict(),
                    "assets": existing_assets,
                }
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise FreezeConflictError(
                f"existing freeze is invalid and cannot be overwritten: {frozen_path}"
            ) from exc
        if (
            existing.get("freeze_status") != "frozen"
            or existing_fingerprint != existing_contract
            or existing_fingerprint != fingerprint
        ):
            raise FreezeConflictError(
                "refusing to overwrite an existing freeze with a different "
                f"contract: {frozen_path}"
            )
        return existing
    atomic_write_json(frozen_path, frozen)
    return frozen


def load_frozen_protocol(path: Path, paths: DataPaths) -> FinalEvaluationProtocol:
    frozen = read_json(path)
    if frozen.get("freeze_status") != "frozen":
        raise ValueError("final test run requires a frozen protocol")
    protocol = FinalEvaluationProtocol.from_dict(frozen["protocol"])
    _canonical_contract_check(protocol)
    assets = _freeze_assets(protocol, paths)
    expected = stable_hash({"protocol": protocol.to_dict(), "assets": assets})
    if frozen.get("fingerprint") != expected:
        raise FingerprintMismatch(
            "frozen protocol fingerprint does not match current assets/code"
        )
    return protocol


def default_output_name(phase: str) -> str:
    if phase == "smoke":
        return "final-evaluation-smoke-validation-0-20"
    if phase == "test":
        return "final-evaluation-test-318-two-models"
    raise ValueError(f"unknown final-evaluation phase: {phase}")
