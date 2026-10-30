from __future__ import annotations

import csv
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
    CONCISE_PROMPT_VERSION,
    DATASET_URL,
    MODEL_REPO,
    MODEL_REVISION,
    PROMPT_VERSION,
    SCORER_FILE,
    SCORER_REPO,
    SCORER_REVISION,
    BenchmarkConfig,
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
from .generator import memory_snapshot
from .metrics import (
    aggregate_official,
    oracle_chunks,
    retrieval_hits,
    score_prediction,
)
from .prompts import build_messages, fit_prompt, get_prompt_spec
from .provenance import (
    append_jsonl,
    atomic_write_json,
    ensure_run_identity,
    read_jsonl,
    sha256_file,
    stable_hash,
    text_hash,
    tree_hash,
)
from .runner import DataPaths, RunContext


LEGACY_PROMPT_VERSION = PROMPT_VERSION
STUDY_CONDITIONS = ("closed_book", "rag", "oracle")
STUDY_PROMPT_VERSIONS = (LEGACY_PROMPT_VERSION, CONCISE_PROMPT_VERSION)


class StudyGenerator(Protocol):
    load_seconds: float

    def render_messages(self, messages: list[dict]) -> str: ...

    def count_tokens(self, text: str) -> int: ...

    def generate(self, prompt: str) -> str: ...

    def provenance(self) -> dict: ...


@dataclass(frozen=True)
class PromptStudyConfig:
    split: str = "validation"
    offset: int = 0
    limit: int = 100
    retrieval_k: int = 10
    rag_k: int = 5
    conditions: tuple[str, ...] = STUDY_CONDITIONS
    prompt_versions: tuple[str, str] = STUDY_PROMPT_VERSIONS
    chunk: ChunkConfig = ChunkConfig()
    generation: GenerationConfig = GenerationConfig()

    def validate(self) -> None:
        if self.split != "validation":
            raise ValueError("the prompt study must use validation")
        if self.offset < 0:
            raise ValueError("validation offset must be non-negative")
        if self.limit <= 0:
            raise ValueError("limit must be positive")
        if self.retrieval_k < 10:
            raise ValueError("retrieval_k must cover Recall@10")
        if self.rag_k <= 0 or self.rag_k > self.retrieval_k:
            raise ValueError("rag_k must be in [1, retrieval_k]")
        if set(self.conditions) != set(STUDY_CONDITIONS):
            raise ValueError(
                "paired prompt study requires closed_book, rag, and oracle"
            )
        if len(self.prompt_versions) != 2 or set(self.prompt_versions) != set(
            STUDY_PROMPT_VERSIONS
        ):
            raise ValueError(
                "paired prompt study requires exactly the legacy and candidate prompts"
            )
        for version in self.prompt_versions:
            get_prompt_spec(version)
        self.chunk.validate()
        self.generation.validate()

    def to_dict(self) -> dict:
        value = asdict(self)
        value["conditions"] = list(self.conditions)
        value["prompt_versions"] = list(self.prompt_versions)
        return value

    @property
    def expected_output_count(self) -> int:
        return len(self.prompt_versions) * len(self.conditions) * self.limit


def select_validation_slice(
    split_dir: Path,
    offset: int,
    limit: int,
) -> list[dict]:
    if offset < 0:
        raise ValueError("validation offset must be non-negative")
    if limit <= 0:
        raise ValueError("benchmark limit must be positive")
    available = load_split(split_dir, "validation")
    if not available:
        raise ValueError("validation split is empty")
    end = offset + limit
    if end > len(available):
        raise ValueError(
            f"validation slice [{offset}:{end}] exceeds "
            f"{len(available)} available questions"
        )
    return available[offset:end]


def _paired_context_hash(question: str, condition: str, chunks: list[Chunk]) -> str:
    return stable_hash(
        {
            "question": question,
            "condition": condition,
            "chunks": [
                chunk.provenance(include_text=True)
                for chunk in chunks
            ],
        }
    )


def fit_paired_prompts(
    question: str,
    condition: str,
    chunks: list[Chunk],
    renderer,
    token_counter,
    generation: GenerationConfig,
    prompt_versions: tuple[str, ...] = STUDY_PROMPT_VERSIONS,
) -> dict:
    fitted = list(chunks)
    while True:
        outputs = {}
        budget_error = False
        for version in prompt_versions:
            try:
                prompt, included, token_count = fit_prompt(
                    question,
                    condition,
                    fitted,
                    renderer=renderer,
                    token_counter=token_counter,
                    generation=generation,
                    prompt_version=version,
                )
            except ValueError:
                if not fitted:
                    raise
                budget_error = True
                break
            outputs[version] = {
                "prompt": prompt,
                "included": included,
                "tokens": token_count,
            }

        if not budget_error and all(
            len(output["included"]) == len(fitted)
            for output in outputs.values()
        ):
            user_hashes = {
                version: text_hash(
                    build_messages(
                        question,
                        condition,
                        fitted,
                        prompt_version=version,
                    )[1]["content"]
                )
                for version in prompt_versions
            }
            if len(set(user_hashes.values())) != 1:
                raise AssertionError("paired prompts changed the user/evidence context")
            return {
                "prompts_by_version": {
                    version: output["prompt"]
                    for version, output in outputs.items()
                },
                "token_counts_by_version": {
                    version: output["tokens"]
                    for version, output in outputs.items()
                },
                "chunk_ids_by_version": {
                    version: [item.chunk_id for item in output["included"]]
                    for version, output in outputs.items()
                },
                "user_context_sha256_by_version": user_hashes,
                "included_chunks": fitted,
                "evidence_context_sha256": _paired_context_hash(
                    question,
                    condition,
                    fitted,
                ),
                "candidate_chunk_count": len(chunks),
                "included_chunk_count": len(fitted),
                "dropped_chunk_count": len(chunks) - len(fitted),
            }

        if not fitted:
            raise ValueError(
                f"question prompt cannot fit the input limit "
                f"{generation.max_input_tokens} with both prompt variants"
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


def _model_artifact_paths(model_path: Path) -> list[Path]:
    allowed_suffixes = {".json", ".safetensors", ".txt", ".md"}
    return [
        path
        for path in model_path.rglob("*")
        if path.is_file()
        and ".cache" not in path.parts
        and path.suffix.lower() in allowed_suffixes
    ]


def create_study_context(
    settings: PromptStudyConfig,
    paths: DataPaths,
    model_path: Path,
    output_root: Path,
    run_name: str,
    model_tree_sha256: str | None = None,
) -> RunContext:
    settings.validate()
    validation_path = paths.split_dir / f"{settings.split}.jsonl"
    if not validation_path.exists():
        raise FileNotFoundError(f"prepared split not found: {validation_path}")
    if not paths.evidence_manifest.exists():
        raise FileNotFoundError(f"evidence manifest not found: {paths.evidence_manifest}")
    if not paths.archive_path.exists():
        raise FileNotFoundError(f"source archive not found: {paths.archive_path}")
    questions = select_validation_slice(paths.split_dir, settings.offset, settings.limit)
    if model_tree_sha256 is None:
        if not model_path.is_dir():
            raise FileNotFoundError(f"local model directory not found: {model_path}")
        model_tree_sha256 = tree_hash(
            _model_artifact_paths(model_path),
            root=model_path,
        )

    split_manifest = read_json(paths.split_dir.parent / "split_manifest.json")
    evidence_manifest = read_json(paths.evidence_manifest)
    evidence_paths = [
        path for path in paths.evidence_dir.rglob("*") if path.is_file()
    ]
    evidence_tree_sha256 = tree_hash(evidence_paths, root=paths.evidence_dir)
    scorer_path = (
        Path(__file__).resolve().parent
        / "vendor/triviaqa/evaluation/triviaqa_evaluation.py"
    )
    scorer_sha256 = sha256_file(scorer_path)
    prompt_variants = [
        get_prompt_spec(version).to_dict()
        for version in settings.prompt_versions
    ]
    prompt_contract = {
        "variants": prompt_variants,
        "sha256": stable_hash(prompt_variants),
    }
    question_ids = [question["QuestionId"] for question in questions]
    slice_contract = {
        "offset": settings.offset,
        "limit": settings.limit,
        "end_exclusive": settings.offset + settings.limit,
        "question_ids": question_ids,
        "question_ids_sha256": stable_hash(question_ids),
    }
    fingerprint_inputs = {
        "study": settings.to_dict(),
        "dataset_url": DATASET_URL,
        "archive_sha256": split_manifest["archive"]["sha256"],
        "split_sha256": sha256_file(validation_path),
        "validation_slice": slice_contract,
        "split_manifest": split_manifest,
        "evidence_manifest": evidence_manifest,
        "evidence_manifest_sha256": sha256_file(paths.evidence_manifest),
        "evidence_tree_sha256": evidence_tree_sha256,
        "model": {
            "repo_id": MODEL_REPO,
            "revision": MODEL_REVISION,
            "tree_sha256": model_tree_sha256,
        },
        "prompt": prompt_contract,
        "scorer_sha256": scorer_sha256,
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
    fingerprint = stable_hash(fingerprint_inputs)
    manifest = {
        "schema_version": 1,
        "run_name": run_name,
        "benchmark_kind": "bounded paired prompt study",
        "fingerprint_inputs": fingerprint_inputs,
        "dataset": {
            "source_url": DATASET_URL,
            "archive_sha256": split_manifest["archive"]["sha256"],
            "split": settings.split,
            "split_sha256": fingerprint_inputs["split_sha256"],
            "split_rule": split_manifest["split_rule"],
        },
        "validation_slice": slice_contract,
        "model": {
            "repo_id": MODEL_REPO,
            "revision": MODEL_REVISION,
            "local_path": str(model_path),
            "tree_sha256": model_tree_sha256,
        },
        "prompt_variants": prompt_variants,
        "prompt": prompt_contract,
        "scorer": {
            "repo": SCORER_REPO,
            "revision": SCORER_REVISION,
            "path": SCORER_FILE,
            "upstream_blob_sha": "b67ffcda2fc1af0616a427dc3280aa4189aef7db",
            "sha256": scorer_sha256,
        },
        "environment": fingerprint_inputs["environment"],
        "settings": settings.to_dict(),
        "expected_output_count": settings.expected_output_count,
        "context_policy": (
            "Choose the longest candidate-chunk prefix that fits both prompt "
            "variants for a question and condition; use that identical prefix for "
            "both variants. Oracle candidates are constructed with the existing "
            "gold-alias rule before paired generation."
        ),
        "corpus_assumption": (
            "Retrieval uses only each validation question's supplied Wikipedia "
            "EntityPages/SearchResults evidence. This is not a global-corpus or "
            "final-test evaluation."
        ),
    }
    run_dir = output_root / run_name
    stored = ensure_run_identity(run_dir, fingerprint, manifest)
    return RunContext(run_dir=run_dir, fingerprint=fingerprint, manifest=stored)


def _result_path(
    run_dir: Path,
    prompt_version: str,
    condition: str,
) -> Path:
    return run_dir / "results" / prompt_version / f"{condition}.jsonl"


def _load_study_rows(
    path: Path,
    fingerprint: str,
    prompt_version: str,
    condition: str,
    allowed_qids: set[str],
) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for row in read_jsonl(path, repair_tail=True):
        if row.get("run_fingerprint") != fingerprint:
            raise ValueError(f"stale row fingerprint in {path}")
        if row.get("prompt_version") != prompt_version:
            raise ValueError(f"prompt version mismatch in {path}")
        if row.get("condition") != condition:
            raise ValueError(f"condition mismatch in {path}")
        qid = row.get("question_id")
        if qid not in allowed_qids:
            raise ValueError(f"unexpected question id in {path}: {qid}")
        if qid in rows:
            raise ValueError(f"duplicate completed question {qid} in {path}")
        rows[qid] = row
    return rows


def _write_predictions(
    run_dir: Path,
    prompt_version: str,
    condition: str,
    rows: list[dict],
) -> None:
    predictions = {
        row["question_id"]: row["prediction"]
        for row in rows
        if not row["error"]
    }
    atomic_write_json(
        run_dir / "predictions" / prompt_version / f"{condition}.json",
        predictions,
    )


def _mean(values: list[float | int | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return sum(present) / len(present) if present else None


def _question_pairs(rows: list[dict]) -> list[dict]:
    indexed = {
        (row["question_id"], row["condition"], row["prompt_version"]): row
        for row in rows
    }
    pairs = []
    question_conditions = {
        (row["question_id"], row["condition"])
        for row in rows
    }
    for qid, condition in sorted(question_conditions):
        legacy = indexed.get((qid, condition, LEGACY_PROMPT_VERSION))
        candidate = indexed.get((qid, condition, CONCISE_PROMPT_VERSION))
        if legacy is None or candidate is None:
            continue
        legacy_ids = [item["chunk_id"] for item in legacy["context_chunks"]]
        candidate_ids = [item["chunk_id"] for item in candidate["context_chunks"]]
        context_equal = (
            legacy_ids == candidate_ids
            and legacy["evidence_context_sha256"]
            == candidate["evidence_context_sha256"]
            and legacy["user_context_sha256"] == candidate["user_context_sha256"]
        )
        pairs.append(
            {
                "question_id": qid,
                "question": legacy["question"],
                "condition": condition,
                "legacy_prediction": legacy["prediction"],
                "candidate_prediction": candidate["prediction"],
                "legacy_em": legacy["official"]["exact_match"],
                "candidate_em": candidate["official"]["exact_match"],
                "em_delta": (
                    candidate["official"]["exact_match"]
                    - legacy["official"]["exact_match"]
                ),
                "legacy_f1": legacy["official"]["f1"],
                "candidate_f1": candidate["official"]["f1"],
                "f1_delta": (
                    candidate["official"]["f1"] - legacy["official"]["f1"]
                ),
                "context_equal": context_equal,
                "evidence_context_sha256": legacy["evidence_context_sha256"],
                "legacy_context_tokens": legacy["context_tokens"],
                "candidate_context_tokens": candidate["context_tokens"],
                "included_chunk_ids": "|".join(legacy_ids),
                "legacy_error": legacy["error"],
                "candidate_error": candidate["error"],
            }
        )
    return pairs


def _pair_transitions(pairs: list[dict]) -> dict:
    em_improved = sum(pair["em_delta"] > 0 for pair in pairs)
    em_worsened = sum(pair["em_delta"] < 0 for pair in pairs)
    f1_improved = sum(pair["f1_delta"] > 1e-12 for pair in pairs)
    f1_worsened = sum(pair["f1_delta"] < -1e-12 for pair in pairs)
    return {
        "pairs": len(pairs),
        "context_parity_mismatches": sum(not pair["context_equal"] for pair in pairs),
        "em": {
            "legacy_mean": _mean([pair["legacy_em"] for pair in pairs]),
            "candidate_mean": _mean([pair["candidate_em"] for pair in pairs]),
            "mean_delta": _mean([pair["em_delta"] for pair in pairs]),
            "both_correct": sum(
                pair["legacy_em"] == 1 and pair["candidate_em"] == 1
                for pair in pairs
            ),
            "legacy_only_correct": em_worsened,
            "candidate_only_correct": em_improved,
            "both_incorrect": sum(
                pair["legacy_em"] == 0 and pair["candidate_em"] == 0
                for pair in pairs
            ),
        },
        "f1": {
            "legacy_mean": _mean([pair["legacy_f1"] for pair in pairs]),
            "candidate_mean": _mean([pair["candidate_f1"] for pair in pairs]),
            "mean_delta": _mean([pair["f1_delta"] for pair in pairs]),
            "candidate_improved": f1_improved,
            "candidate_worsened": f1_worsened,
            "unchanged": len(pairs) - f1_improved - f1_worsened,
        },
    }


def write_question_pairs(path: Path, pairs: list[dict]) -> None:
    fields = [
        "question_id",
        "question",
        "condition",
        "legacy_prediction",
        "candidate_prediction",
        "legacy_em",
        "candidate_em",
        "em_delta",
        "legacy_f1",
        "candidate_f1",
        "f1_delta",
        "context_equal",
        "evidence_context_sha256",
        "legacy_context_tokens",
        "candidate_context_tokens",
        "included_chunk_ids",
        "legacy_error",
        "candidate_error",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(pairs)
    os.replace(temporary, path)


def write_combined_question_pairs(
    run_dirs: list[Path],
    destination: Path,
) -> int:
    combined: list[dict] = []
    for run_dir in run_dirs:
        path = run_dir / "question_pairs.csv"
        with path.open(encoding="utf-8", newline="") as handle:
            combined.extend(csv.DictReader(handle))
    if not combined:
        raise ValueError("no paired questions available")
    fields = list(combined[0])
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(combined)
    os.replace(temporary, destination)
    return len(combined)


def _summarize(
    context: RunContext,
    settings: PromptStudyConfig,
    questions: list[dict],
    rows: list[dict],
    execution_seconds: float,
    model_load_seconds: float | None,
) -> dict:
    by_key: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        by_key.setdefault((row["prompt_version"], row["condition"]), []).append(row)

    condition_summaries = []
    for version in settings.prompt_versions:
        spec = get_prompt_spec(version).to_dict()
        for condition in settings.conditions:
            condition_rows = by_key.get((version, condition), [])
            predictions = {
                row["question_id"]: row["prediction"] for row in condition_rows
            }
            official = aggregate_official(questions, predictions)
            retrieval_rows = [row for row in condition_rows if row["retrieval"]]
            condition_summaries.append(
                {
                    "prompt_version": version,
                    "prompt_sha256": stable_hash(spec),
                    "condition": condition,
                    "questions": len(condition_rows),
                    "prediction_count": len(predictions),
                    "error_count": sum(bool(row["error"]) for row in condition_rows),
                    "empty_prediction_count": sum(
                        not row["prediction"] for row in condition_rows
                    ),
                    "missing_evidence_count": sum(
                        len(row["retrieval_coverage"]["missing_files"])
                        for row in condition_rows
                    ),
                    "questions_with_missing_evidence": sum(
                        bool(row["retrieval_coverage"]["missing_files"])
                        for row in condition_rows
                    ),
                    "official_scorer": official,
                    "recall_at_1": _mean(
                        [row["recall_at_1"] for row in retrieval_rows]
                    ),
                    "recall_at_5": _mean(
                        [row["recall_at_5"] for row in retrieval_rows]
                    ),
                    "recall_at_10": _mean(
                        [row["recall_at_10"] for row in retrieval_rows]
                    ),
                    "oracle_context_coverage": (
                        _mean(
                            [
                                row["oracle_context_available"]
                                for row in condition_rows
                            ]
                        )
                        if condition == "oracle"
                        else None
                    ),
                    "oracle_candidate_coverage": (
                        _mean(
                            [
                                row["oracle_context_candidate_available"]
                                for row in condition_rows
                            ]
                        )
                        if condition == "oracle"
                        else None
                    ),
                    "mean_context_tokens": _mean(
                        [row["context_tokens"] for row in condition_rows]
                    ),
                    "mean_generation_ms": _mean(
                        [row["timing"]["generation_ms"] for row in condition_rows]
                    ),
                }
            )

    pairs = _question_pairs(rows)
    transitions = {
        "all_conditions": _pair_transitions(pairs),
        "by_condition": {
            condition: _pair_transitions(
                [pair for pair in pairs if pair["condition"] == condition]
            )
            for condition in settings.conditions
        },
    }
    complete = len(rows) == settings.expected_output_count
    successful = complete and not any(row["error"] for row in rows)
    summary = {
        "schema_version": 1,
        "benchmark_kind": "bounded paired prompt study",
        "run_fingerprint": context.fingerprint,
        "complete": complete,
        "successful": successful,
        "warning": (
            "This is a two-slice validation diagnostic with one fixed candidate "
            "prompt. It is not a full-validation or test result and does not "
            "establish causality beyond this local comparison."
        ),
        "validation_slice": context.manifest["validation_slice"],
        "question_count": len(questions),
        "expected_output_count": settings.expected_output_count,
        "actual_output_count": len(rows),
        "conditions": condition_summaries,
        "paired_transitions": transitions,
        "elapsed_seconds_current_execution": execution_seconds,
        "model_load_seconds_current_execution": model_load_seconds,
        "memory": memory_snapshot(),
        "dataset": context.manifest["dataset"],
        "model": context.manifest["model"],
        "prompt_variants": context.manifest["prompt_variants"],
        "scorer": context.manifest["scorer"],
        "context_policy": context.manifest["context_policy"],
        "corpus_assumption": context.manifest["corpus_assumption"],
    }
    atomic_write_json(context.run_dir / "summary.json", summary)
    atomic_write_json(
        context.run_dir / "paired_transitions.json",
        transitions,
    )
    write_question_pairs(context.run_dir / "question_pairs.csv", pairs)

    csv_fields = [
        "prompt_version",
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
        "mean_context_tokens",
        "mean_generation_ms",
    ]
    temporary = context.run_dir / "summary.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for item in condition_summaries:
            official = item["official_scorer"]
            writer.writerow(
                {
                    **{field: item[field] for field in csv_fields if field in item},
                    "exact_match": official.get("exact_match"),
                    "f1": official.get("f1"),
                }
            )
    os.replace(temporary, context.run_dir / "summary.csv")
    return summary


def run_prompt_study(
    context: RunContext,
    settings: PromptStudyConfig,
    paths: DataPaths,
    generator_factory,
    resume: bool = True,
) -> dict:
    settings.validate()
    if context.manifest["settings"] != settings.to_dict():
        raise ValueError("study settings do not match the run identity")
    questions = select_validation_slice(paths.split_dir, settings.offset, settings.limit)
    if context.manifest["validation_slice"]["question_ids"] != [
        question["QuestionId"] for question in questions
    ]:
        raise ValueError("validation slice does not match the run identity")
    allowed = {question["QuestionId"] for question in questions}

    if not resume:
        for version in settings.prompt_versions:
            for condition in settings.conditions:
                path = _result_path(context.run_dir, version, condition)
                if path.exists():
                    path.unlink()

    completed = {
        (version, condition): _load_study_rows(
            _result_path(context.run_dir, version, condition),
            context.fingerprint,
            version,
            condition,
            allowed,
        )
        for version in settings.prompt_versions
        for condition in settings.conditions
    }
    pending_count = sum(
        settings.limit - len(rows) for rows in completed.values()
    )
    if pending_count:
        generator = generator_factory()
        model_load_seconds = generator.load_seconds
    else:
        generator = None
        model_load_seconds = None

    started = time.perf_counter()
    generated_rows = 0
    for index, question in enumerate(questions, start=1):
        active_keys = [
            (version, condition)
            for version in settings.prompt_versions
            for condition in settings.conditions
            if question["QuestionId"] not in completed[(version, condition)]
        ]
        if not active_keys:
            continue

        retrieval_started = time.perf_counter()
        documents, missing = load_evidence(paths.evidence_dir, question)
        chunks = chunk_documents(documents, settings.chunk)
        ranked_scored = BM25Index(chunks).search(
            question["QuestionText"],
            settings.retrieval_k,
        )
        ranked_chunks = [item.chunk for item in ranked_scored]
        hit_1, hit_5, hit_10, hit_positions = retrieval_hits(
            question,
            ranked_chunks,
        )
        relevant_oracle = oracle_chunks(question, chunks)
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
        retrieval_coverage = {
            "referenced_files": len(question.get("EntityPages", []))
            + len(question.get("SearchResults", [])),
            "found_files": len(documents),
            "missing_files": missing,
            "has_evidence": bool(documents),
        }
        retrieval_record = {
            "recall": {
                "1": hit_1,
                "5": hit_5,
                "10": hit_10,
            },
            "first_hit_positions": hit_positions,
        }

        for condition in settings.conditions:
            active_versions = [
                version
                for version in settings.prompt_versions
                if question["QuestionId"] not in completed[(version, condition)]
            ]
            if not active_versions:
                continue
            if condition == "closed_book":
                candidates: list[Chunk] = []
            elif condition == "rag":
                candidates = ranked_chunks[: settings.rag_k]
            else:
                candidates = relevant_oracle
            pair_error = None
            try:
                paired = fit_paired_prompts(
                    question["QuestionText"],
                    condition,
                    candidates,
                    renderer=generator.render_messages,
                    token_counter=generator.count_tokens,
                    generation=settings.generation,
                    prompt_versions=settings.prompt_versions,
                )
            except Exception as exc:
                pair_error = f"{type(exc).__name__}: {exc}"
                paired = {
                    "prompts_by_version": {
                        version: ""
                        for version in settings.prompt_versions
                    },
                    "token_counts_by_version": {
                        version: 0
                        for version in settings.prompt_versions
                    },
                    "chunk_ids_by_version": {
                        version: []
                        for version in settings.prompt_versions
                    },
                    "user_context_sha256_by_version": {
                        version: ""
                        for version in settings.prompt_versions
                    },
                    "included_chunks": [],
                    "evidence_context_sha256": "",
                    "candidate_chunk_count": len(candidates),
                    "included_chunk_count": 0,
                    "dropped_chunk_count": len(candidates),
                }

            for version in active_versions:
                variant_started = time.perf_counter()
                prompt = paired["prompts_by_version"][version]
                prediction = ""
                error = pair_error
                generation_ms = 0.0
                if error is None:
                    try:
                        generation_started = time.perf_counter()
                        prediction = generator.generate(prompt)
                        generation_ms = (
                            time.perf_counter() - generation_started
                        ) * 1000
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                exact_match, f1 = score_prediction(question, prediction)
                spec = get_prompt_spec(version)
                row = {
                    "schema_version": 1,
                    "run_fingerprint": context.fingerprint,
                    "validation_index": settings.offset + index - 1,
                    "question_id": question["QuestionId"],
                    "question": question["QuestionText"],
                    "condition": condition,
                    "prompt_version": version,
                    "prompt_spec": spec.to_dict(),
                    "prediction": prediction,
                    "error": error,
                    "official": {
                        "exact_match": exact_match,
                        "f1": f1,
                    },
                    "retrieved_chunks": [
                        {
                            **item.chunk.provenance(include_text=True),
                            "bm25_score": item.score,
                            "rank": rank,
                        }
                        for rank, item in enumerate(ranked_scored, start=1)
                    ],
                    "context_chunks": [
                        item.provenance(include_text=True)
                        for item in paired["included_chunks"]
                    ],
                    "context_chunk_ids": [
                        item.chunk_id for item in paired["included_chunks"]
                    ],
                    "context_text": prompt,
                    "context_sha256": text_hash(prompt) if prompt else "",
                    "user_context_sha256": paired[
                        "user_context_sha256_by_version"
                    ][version],
                    "evidence_context_sha256": paired[
                        "evidence_context_sha256"
                    ],
                    "context_tokens": paired["token_counts_by_version"][version],
                    "context_candidate_chunks": paired["candidate_chunk_count"],
                    "context_included_chunks": paired["included_chunk_count"],
                    "context_dropped_chunks": paired["dropped_chunk_count"],
                    "context_truncated": (
                        paired["included_chunk_count"]
                        < paired["candidate_chunk_count"]
                    ),
                    "paired_prompt_versions": list(settings.prompt_versions),
                    "retrieval_coverage": retrieval_coverage,
                    "retrieval": retrieval_record,
                    "recall_at_1": hit_1,
                    "recall_at_5": hit_5,
                    "recall_at_10": hit_10,
                    "oracle_context_available": (
                        condition == "oracle"
                        and bool(paired["included_chunks"])
                    ),
                    "oracle_context_candidate_available": (
                        condition == "oracle" and bool(relevant_oracle)
                    ),
                    "timing": {
                        "retrieval_ms": retrieval_ms,
                        "generation_ms": generation_ms,
                        "total_ms": (
                            time.perf_counter() - variant_started
                        ) * 1000,
                    },
                    "provenance": {
                        "model": context.manifest["model"],
                        "dataset": context.manifest["dataset"],
                        "validation_slice": context.manifest["validation_slice"],
                        "prompt": spec.to_dict(),
                        "settings": context.manifest["settings"],
                        "implementation_sha256": context.manifest[
                            "fingerprint_inputs"
                        ]["implementation_sha256"],
                    },
                }
                append_jsonl(
                    _result_path(context.run_dir, version, condition),
                    row,
                )
                completed[(version, condition)][
                    question["QuestionId"]
                ] = row
                generated_rows += 1

        if index % 10 == 0 or index == len(questions):
            print(
                f"prompt study: processed {index}/{len(questions)} "
                f"validation questions at offset {settings.offset}"
            )

    execution_seconds = time.perf_counter() - started
    rows: list[dict] = []
    for version in settings.prompt_versions:
        for condition in settings.conditions:
            ordered = completed[(version, condition)]
            condition_rows = [
                ordered[question["QuestionId"]]
                for question in questions
                if question["QuestionId"] in ordered
            ]
            rows.extend(condition_rows)
            _write_predictions(
                context.run_dir,
                version,
                condition,
                condition_rows,
            )
    append_jsonl(
        context.run_dir / "execution_history.jsonl",
        {
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "run_fingerprint": context.fingerprint,
            "validation_offset": settings.offset,
            "validation_limit": settings.limit,
            "generated_rows": generated_rows,
            "elapsed_seconds": execution_seconds,
            "model_load_seconds": model_load_seconds,
            "memory": memory_snapshot(),
        },
    )
    return _summarize(
        context,
        settings,
        questions,
        rows,
        execution_seconds,
        model_load_seconds,
    )


def prepare_study_evidence(
    archive_path: Path,
    split_dir: Path,
    evidence_dir: Path,
    offset: int,
    limit: int,
) -> dict:
    questions = select_validation_slice(split_dir, offset, limit)
    return extract_evidence_for_questions(
        archive_path,
        questions,
        evidence_dir,
    )
