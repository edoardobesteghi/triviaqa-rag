from __future__ import annotations

import csv
import json
import os
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from .bm25 import BM25Index, ScoredChunk
from .config import (
    DATASET_URL,
    MODEL_REPO,
    MODEL_REVISION,
    PROMPT_EVIDENCE_HEADER,
    PROMPT_SYSTEM,
    PROMPT_VERSION,
    SCORER_FILE,
    SCORER_REPO,
    SCORER_REVISION,
    BenchmarkConfig,
    ChunkConfig,
    GenerationConfig,
)
from .data import load_evidence, load_split, read_json
from .evidence import Chunk, chunk_documents
from .generator import memory_snapshot
from .metrics import (
    aggregate_official,
    oracle_chunks,
    retrieval_hits,
    score_prediction,
)
from .prompts import fit_prompt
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


class Generator(Protocol):
    load_seconds: float

    def render_messages(self, messages: list[dict]) -> str: ...

    def count_tokens(self, text: str) -> int: ...

    def generate(self, prompt: str) -> str: ...

    def provenance(self) -> dict: ...


@dataclass(frozen=True)
class DataPaths:
    split_dir: Path
    evidence_dir: Path
    evidence_manifest: Path
    archive_path: Path


@dataclass(frozen=True)
class RunContext:
    run_dir: Path
    fingerprint: str
    manifest: dict


def select_validation_subset(
    split_dir: Path,
    split: str,
    limit: int,
) -> list[dict]:
    available = load_split(split_dir, split)
    if not available:
        raise ValueError(f"{split} split is empty")
    if limit > len(available):
        raise ValueError(
            f"benchmark limit {limit} exceeds {len(available)} "
            f"available {split} questions"
        )
    return available[:limit]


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


def create_run_context(
    settings: BenchmarkConfig,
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
    selected = select_validation_subset(
        paths.split_dir,
        settings.split,
        settings.limit,
    )
    if model_tree_sha256 is None:
        if not model_path.is_dir():
            raise FileNotFoundError(f"local model directory not found: {model_path}")
        model_tree_sha256 = tree_hash(_model_artifact_paths(model_path), root=model_path)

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
    prompt_contract = {
        "version": PROMPT_VERSION,
        "system": PROMPT_SYSTEM,
        "evidence_header": PROMPT_EVIDENCE_HEADER,
    }
    fingerprint_inputs = {
        "benchmark": settings.to_dict(),
        "dataset_url": DATASET_URL,
        "archive_sha256": split_manifest["archive"]["sha256"],
        "split_sha256": sha256_file(validation_path),
        "split_manifest": split_manifest,
        "evidence_manifest": evidence_manifest,
        "evidence_tree_sha256": evidence_tree_sha256,
        "model": {
            "repo_id": MODEL_REPO,
            "revision": MODEL_REVISION,
            "tree_sha256": model_tree_sha256,
        },
        "prompt": prompt_contract,
        "prompt_sha256": stable_hash(prompt_contract),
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
        "benchmark_kind": f"diagnostic first-{settings.limit} validation questions",
        "fingerprint_inputs": fingerprint_inputs,
        "dataset": {
            "source_url": DATASET_URL,
            "archive_sha256": split_manifest["archive"]["sha256"],
            "split": settings.split,
            "split_sha256": fingerprint_inputs["split_sha256"],
            "split_rule": split_manifest["split_rule"],
        },
        "model": {
            "repo_id": MODEL_REPO,
            "revision": MODEL_REVISION,
            "local_path": str(model_path),
            "tree_sha256": model_tree_sha256,
        },
        "prompt": {
            **prompt_contract,
            "sha256": fingerprint_inputs["prompt_sha256"],
        },
        "scorer": {
            "repo": SCORER_REPO,
            "revision": SCORER_REVISION,
            "path": SCORER_FILE,
            "upstream_blob_sha": "b67ffcda2fc1af0616a427dc3280aa4189aef7db",
            "sha256": scorer_sha256,
        },
        "environment": fingerprint_inputs["environment"],
        "settings": settings.to_dict(),
        "corpus_assumption": (
            "Retrieval uses only each question's supplied Wikipedia EntityPages/"
            "SearchResults evidence; this is a question-associated reading "
            "comprehension setting, not a global-corpus open-domain benchmark."
        ),
        "selected_question_ids": [question["QuestionId"] for question in selected],
    }
    run_dir = output_root / run_name
    stored = ensure_run_identity(run_dir, fingerprint, manifest)
    return RunContext(run_dir=run_dir, fingerprint=fingerprint, manifest=stored)


def _load_completed(
    path: Path,
    run_fingerprint: str,
    condition: str,
    allowed_qids: set[str],
    include_errors: bool = False,
) -> dict[str, dict]:
    completed: dict[str, dict] = {}
    for row in read_jsonl(path, repair_tail=True):
        if row.get("run_fingerprint") != run_fingerprint:
            raise ValueError(f"stale row fingerprint in {path}")
        if row.get("condition") != condition:
            raise ValueError(f"condition mismatch in {path}")
        qid = row.get("question_id")
        if qid not in allowed_qids:
            raise ValueError(f"unexpected question id in {path}: {qid}")
        if row.get("error") and not include_errors:
            continue
        completed[qid] = row
    return completed


def _write_predictions(run_dir: Path, condition: str, rows: list[dict]) -> None:
    predictions = {
        row["question_id"]: row["prediction"]
        for row in rows
        if not row.get("error")
    }
    atomic_write_json(run_dir / "predictions" / f"{condition}.json", predictions)


def _mean(values: list[float | int | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return sum(present) / len(present) if present else None


def _condition_summary(
    condition: str,
    rows: list[dict],
    questions: list[dict],
) -> dict:
    predictions = {row["question_id"]: row["prediction"] for row in rows}
    official = aggregate_official(questions, predictions)
    recall_rows = [row for row in rows if row["retrieval"]]
    condition_seconds = sum(row["timing"]["total_ms"] for row in rows) / 1000
    return {
        "condition": condition,
        "questions": len(rows),
        "prediction_count": len(predictions),
        "error_count": sum(bool(row.get("error")) for row in rows),
        "empty_prediction_count": sum(not row["prediction"] for row in rows),
        "missing_evidence_count": sum(
            len(row["retrieval_coverage"]["missing_files"]) for row in rows
        ),
        "questions_with_missing_evidence": sum(
            bool(row["retrieval_coverage"]["missing_files"]) for row in rows
        ),
        "official_scorer": official,
        "recall_at_1": _mean([row["recall_at_1"] for row in recall_rows]),
        "recall_at_5": _mean([row["recall_at_5"] for row in recall_rows]),
        "recall_at_10": _mean([row["recall_at_10"] for row in recall_rows]),
        "oracle_context_coverage": (
            sum(row["oracle_context_available"] for row in rows) / len(rows)
            if condition == "oracle" and rows
            else None
        ),
        "oracle_candidate_coverage": (
            sum(row["oracle_context_candidate_available"] for row in rows) / len(rows)
            if condition == "oracle" and rows
            else None
        ),
        "mean_retrieval_ms": _mean([row["timing"]["retrieval_ms"] for row in rows]),
        "mean_generation_ms": _mean(
            [row["timing"]["generation_ms"] for row in rows]
        ),
        "mean_context_tokens": _mean([row["context_tokens"] for row in rows]),
        "elapsed_seconds_from_rows": condition_seconds,
        "questions_per_second": (
            len(rows) / condition_seconds if condition_seconds else None
        ),
    }


def _write_csv(path: Path, summaries: list[dict]) -> None:
    fields = list(summaries[0]) if summaries else []
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in summaries:
            writer.writerow(
                {
                    key: (
                        json.dumps(value, sort_keys=True)
                        if isinstance(value, dict)
                        else value
                    )
                    for key, value in row.items()
                }
            )
    os.replace(temporary, path)


def _summarize(
    context: RunContext,
    settings: BenchmarkConfig,
    questions: list[dict],
    rows_by_condition: dict[str, list[dict]],
    execution_seconds: float,
    model_load_seconds: float | None,
) -> dict:
    summaries = [
        _condition_summary(condition, rows_by_condition[condition], questions)
        for condition in settings.conditions
        if condition in rows_by_condition
    ]
    all_complete = all(
        len(rows_by_condition.get(condition, [])) == len(questions)
        for condition in settings.conditions
    )
    successful = all_complete and all(
        not row.get("error")
        for rows in rows_by_condition.values()
        for row in rows
    )
    total_question_seconds = sum(
        row["timing"]["total_ms"] for rows in rows_by_condition.values() for row in rows
    ) / 1000
    summary = {
        "schema_version": 1,
        "run_fingerprint": context.fingerprint,
        "benchmark_kind": f"diagnostic first-{settings.limit} validation questions",
        "warning": (
            "This is a smoke diagnostic subset, not a full validation or test result."
        ),
        "complete": all_complete,
        "successful": successful,
        "question_count": len(questions),
        "question_ids": [question["QuestionId"] for question in questions],
        "conditions": summaries,
        "elapsed_seconds_current_execution": execution_seconds,
        "elapsed_seconds_summed_questions": total_question_seconds,
        "throughput_questions_per_second": (
            sum(item["questions"] for item in summaries) / total_question_seconds
            if total_question_seconds
            else None
        ),
        "model_load_seconds_current_execution": model_load_seconds,
        "memory": memory_snapshot(),
        "dataset": context.manifest["dataset"],
        "model": context.manifest["model"],
        "prompt": context.manifest["prompt"],
        "scorer": context.manifest["scorer"],
        "corpus_assumption": context.manifest["corpus_assumption"],
    }
    atomic_write_json(context.run_dir / "summary.json", summary)
    _write_csv(context.run_dir / "summary.csv", summaries)
    atomic_write_json(
        context.run_dir / "runtime.json",
        {
            "elapsed_seconds_current_execution": execution_seconds,
            "elapsed_seconds_summed_questions": total_question_seconds,
            "throughput_questions_per_second": summary[
                "throughput_questions_per_second"
            ],
            "model_load_seconds_current_execution": model_load_seconds,
            "memory": summary["memory"],
            "condition_runtimes_from_rows": {
                item["condition"]: {
                    "questions": item["questions"],
                    "mean_retrieval_ms": item["mean_retrieval_ms"],
                    "mean_generation_ms": item["mean_generation_ms"],
                }
                for item in summaries
            },
        },
    )
    return summary


def run_benchmark(
    context: RunContext,
    settings: BenchmarkConfig,
    paths: DataPaths,
    generator_factory,
    resume: bool = True,
) -> dict:
    settings.validate()
    questions = select_validation_subset(
        paths.split_dir,
        settings.split,
        settings.limit,
    )
    allowed = {question["QuestionId"] for question in questions}
    results_dir = context.run_dir / "results"

    if not resume:
        for condition in settings.conditions:
            path = results_dir / f"{condition}.jsonl"
            if path.exists():
                path.unlink()

    completed_by_condition = {
        condition: _load_completed(
            results_dir / f"{condition}.jsonl",
            context.fingerprint,
            condition,
            allowed,
        )
        for condition in settings.conditions
    }
    pending = {
        condition: [q for q in questions if q["QuestionId"] not in completed]
        for condition, completed in completed_by_condition.items()
    }
    pending_ids = {
        condition: {question["QuestionId"] for question in pending_questions}
        for condition, pending_questions in pending.items()
    }
    initial_pending_counts = {
        condition: len(pending_questions)
        for condition, pending_questions in pending.items()
    }
    if any(pending.values()):
        generator = generator_factory()
        model_load_seconds = generator.load_seconds
    else:
        generator = None
        model_load_seconds = None

    started = time.perf_counter()
    generated_rows = 0
    for index, question in enumerate(questions, start=1):
        active_conditions = [
            condition
            for condition in settings.conditions
            if question["QuestionId"] in pending_ids[condition]
        ]
        if not active_conditions:
            continue

        retrieval_started = time.perf_counter()
        documents, missing = load_evidence(paths.evidence_dir, question)
        chunks = chunk_documents(documents, settings.chunk)
        needs_ranking = any(
            condition in {"rag", "oracle"} for condition in active_conditions
        )
        ranked_scored = (
            BM25Index(chunks).search(question["QuestionText"], settings.retrieval_k)
            if needs_ranking
            else []
        )
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
        ranked_chunks = [item.chunk for item in ranked_scored]
        hit_1, hit_5, hit_10, hit_positions = retrieval_hits(question, ranked_chunks)
        relevant_oracle = oracle_chunks(question, chunks)
        retrieval_coverage = {
            "referenced_files": len(question.get("EntityPages", []))
            + len(question.get("SearchResults", [])),
            "found_files": len(documents),
            "missing_files": missing,
            "has_evidence": bool(documents),
        }
        retrieval_record = (
            {
                "recall": {
                    "1": hit_1,
                    "5": hit_5,
                    "10": hit_10,
                },
                "first_hit_positions": hit_positions,
            }
            if needs_ranking
            else None
        )

        for condition in active_conditions:
            question_started = time.perf_counter()
            if condition == "closed_book":
                candidates: list[Chunk] = []
            elif condition == "rag":
                candidates = ranked_chunks[: settings.rag_k]
            else:
                candidates = relevant_oracle

            error = None
            prediction = ""
            prompt = ""
            included_chunks: list[Chunk] = []
            context_tokens = 0
            generation_ms = 0.0
            try:
                prompt, included_chunks, context_tokens = fit_prompt(
                    question["QuestionText"],
                    condition,
                    candidates,
                    renderer=generator.render_messages,
                    token_counter=generator.count_tokens,
                    generation=settings.generation,
                )
                generation_started = time.perf_counter()
                prediction = generator.generate(prompt)
                generation_ms = (time.perf_counter() - generation_started) * 1000
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"

            exact_match, f1 = score_prediction(question, prediction)
            row = {
                "schema_version": 1,
                "run_fingerprint": context.fingerprint,
                "question_id": question["QuestionId"],
                "question": question["QuestionText"],
                "condition": condition,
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
                    chunk.provenance(include_text=True) for chunk in included_chunks
                ],
                "context_text": prompt,
                "context_sha256": text_hash(prompt),
                "context_tokens": context_tokens,
                "context_truncated": len(included_chunks) < len(candidates),
                "retrieval_coverage": retrieval_coverage,
                "retrieval": retrieval_record,
                "recall_at_1": hit_1 if needs_ranking else None,
                "recall_at_5": hit_5 if needs_ranking else None,
                "recall_at_10": hit_10 if needs_ranking else None,
                "oracle_context_available": (
                    condition == "oracle" and bool(included_chunks)
                ),
                "oracle_context_candidate_available": bool(relevant_oracle),
                "timing": {
                    "retrieval_ms": retrieval_ms,
                    "generation_ms": generation_ms,
                    "total_ms": (time.perf_counter() - question_started) * 1000,
                },
                "provenance": {
                    "model": context.manifest["model"],
                    "dataset": context.manifest["dataset"],
                    "prompt": context.manifest["prompt"],
                    "scorer": context.manifest["scorer"],
                    "settings": context.manifest["settings"],
                },
            }
            append_jsonl(results_dir / f"{condition}.jsonl", row)
            completed_by_condition[condition][question["QuestionId"]] = row
            generated_rows += 1

        if index % 10 == 0 or index == len(questions):
            print(f"processed {index}/{len(questions)} validation questions")

    execution_seconds = time.perf_counter() - started
    ordered_rows: dict[str, list[dict]] = {}
    for condition in settings.conditions:
        path = results_dir / f"{condition}.jsonl"
        completed = _load_completed(
            path,
            context.fingerprint,
            condition,
            allowed,
            include_errors=True,
        )
        ordered_rows[condition] = [
            completed[question["QuestionId"]]
            for question in questions
            if question["QuestionId"] in completed
        ]
        _write_predictions(context.run_dir, condition, ordered_rows[condition])
    execution = {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "run_fingerprint": context.fingerprint,
        "initial_pending_counts": initial_pending_counts,
        "generated_rows": generated_rows,
        "elapsed_seconds": execution_seconds,
        "model_load_seconds": model_load_seconds,
        "memory": memory_snapshot(),
    }
    append_jsonl(context.run_dir / "execution_history.jsonl", execution)

    existing_summary_path = context.run_dir / "summary.json"
    if generated_rows == 0 and existing_summary_path.exists():
        existing_summary = json.loads(existing_summary_path.read_text(encoding="utf-8"))
        if existing_summary.get("run_fingerprint") != context.fingerprint:
            raise ValueError("existing summary fingerprint does not match this run")
        return existing_summary

    return _summarize(
        context,
        settings,
        questions,
        ordered_rows,
        execution_seconds,
        model_load_seconds,
    )

