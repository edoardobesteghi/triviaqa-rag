from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Iterable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from triviaqa_rag.evidence import Chunk  # noqa: E402
from triviaqa_rag.metrics import (  # noqa: E402
    aggregate_official,
    chunk_has_answer,
    retrieval_aliases,
    score_prediction,
)


DEVELOPMENT_POLICIES = ("baseline_bm25", "title_bm25", "tfidf_cosine")
HOLDOUT_POLICIES = ("baseline_bm25", "tfidf_cosine")
CONDITIONS = ("closed_book", "rag", "oracle")
MODEL_SHORT_LABELS = {
    "qwen2.5_1.5b_instruct_4bit": "Qwen2.5 1.5B",
    "smollm2_1.7b_instruct_mlx_4bit": "SmolLM2 1.7B",
}
POLICY_LABELS = {
    "baseline_bm25": "BM25",
    "title_bm25": "Title BM25",
    "tfidf_cosine": "TF-IDF cosine",
}
DEFAULT_OUTPUT_DIR = Path("docs/analysis/report-analysis-completion")
DEFAULT_TABLE_DIR = Path("docs/report/generated")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl_lines(path: Path) -> list[dict]:
    """Read physical JSONL records without splitting inside Unicode data."""
    rows: list[dict] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}: invalid JSON at physical line {line_number}: {exc.msg}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(
                    f"{path}: record at physical line {line_number} is not an object"
                )
            rows.append(row)
    return rows


def build_unique_index(
    rows: Iterable[dict],
    key_fields: Sequence[str],
    label: str,
    *,
    expected_keys: set[tuple] | None = None,
) -> dict[tuple, dict]:
    result: dict[tuple, dict] = {}
    for row in rows:
        key = tuple(row.get(field) for field in key_fields)
        if any(value is None or value == "" for value in key):
            raise ValueError(
                f"{label} row is missing one of the join keys {tuple(key_fields)}: "
                f"{key}"
            )
        if key in result:
            raise ValueError(f"{label} contains duplicate key {key}")
        result[key] = row
    if expected_keys is not None:
        missing = sorted(expected_keys - set(result))
        unexpected = sorted(set(result) - expected_keys)
        if missing:
            raise ValueError(f"{label} is missing keys: {missing[:5]}")
        if unexpected:
            raise ValueError(f"{label} contains unexpected keys: {unexpected[:5]}")
    return result


def safe_rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def mean_or_none(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def chunk_from_record(record: dict) -> Chunk:
    return Chunk(
        filename=str(record["filename"]),
        title=str(record.get("title", "")),
        doc_source=str(record.get("doc_source", "")),
        doc_index=int(record["doc_index"]),
        chunk_index=int(record["chunk_index"]),
        start_char=int(record["start_char"]),
        end_char=int(record["end_char"]),
        start_word=int(record["start_word"]),
        end_word=int(record["end_word"]),
        text=str(record["text"]),
    )


def context_alias_presence(chunks: Sequence[Chunk], aliases: Sequence[str]) -> bool:
    return any(chunk_has_answer(chunk, list(aliases)) for chunk in chunks)


def hit_positions(chunks: Sequence[Chunk], aliases: Sequence[str]) -> list[int]:
    aliases_list = list(aliases)
    return [
        index
        for index, item in enumerate(chunks, start=1)
        if chunk_has_answer(item, aliases_list)
    ]


def recall_flags(positions: Sequence[int]) -> dict[str, bool]:
    first = positions[0] if positions else None
    return {
        str(k): first is not None and first <= k
        for k in (1, 5, 10)
    }


def build_holdout_index(
    policy_rows: dict[str, list[dict]],
    holdout_question_ids: Sequence[str],
    *,
    policies: Sequence[str] = HOLDOUT_POLICIES,
) -> dict[tuple, dict]:
    if set(policy_rows) != set(policies):
        raise ValueError(
            f"holdout policy files differ: expected {tuple(policies)}, "
            f"got {tuple(policy_rows)}"
        )
    expected_question_ids = set(holdout_question_ids)
    combined_rows: list[dict] = []
    for policy in policies:
        expected_file_keys = {
            (question_id, policy)
            for question_id in holdout_question_ids
        }
        file_index = build_unique_index(
            policy_rows[policy],
            ("question_id", "policy"),
            f"holdout retrieval {policy}",
            expected_keys=expected_file_keys,
        )
        for (question_id, row_policy), row in file_index.items():
            if question_id not in expected_question_ids:
                raise ValueError(f"holdout {policy} has unexpected question {question_id}")
            require_equal(
                row_policy,
                policy,
                f"holdout file/{question_id} policy",
            )
            combined_rows.append(row)
    expected_combined = {
        (question_id, policy)
        for question_id in holdout_question_ids
        for policy in policies
    }
    return build_unique_index(
        combined_rows,
        ("question_id", "policy"),
        "holdout retrieval combined",
        expected_keys=expected_combined,
    )


def validate_result_plan_alignment(
    plan: dict,
    row: dict,
    question: dict,
    *,
    model_id: str,
    expected_run_fingerprint: str | None,
) -> list[Chunk]:
    require_equal(
        plan["question_id"],
        question["QuestionId"],
        "plan question id",
    )
    require_equal(plan["question"], question["QuestionText"], "plan question text")
    require_equal(row["question_id"], question["QuestionId"], "result question id")
    require_equal(row["question"], question["QuestionText"], "result question text")
    require_equal(row["model_id"], model_id, "result model id")
    require_equal(row["condition"], plan["condition"], "result/plan condition")
    require_equal(row["phase"], plan["phase"], "result/plan phase")
    require_equal(
        row["condition_uses_gold_for_context"],
        plan["condition_uses_gold_for_context"],
        "result/plan gold-context flag",
    )

    context_chunks = [
        chunk_from_record(item)
        for item in plan["context_chunks"]
    ]
    ordered_ids = [item.chunk_id for item in context_chunks]
    require_equal(
        ordered_ids,
        plan["context_chunk_ids"],
        "plan declared IDs and ordered context chunks",
    )
    require_equal(
        row["context_chunk_ids"],
        ordered_ids,
        "result/plan context chunk ids",
    )
    require_equal(
        row["shared_context_sha256"],
        plan["evidence_context_sha256"],
        "result/plan shared context hash",
    )
    require_equal(
        row["context_messages_sha256"],
        plan["context_messages_sha256"],
        "result/plan context message hash",
    )
    require_equal(
        row["user_context_sha256"],
        plan["user_context_sha256"],
        "result/plan user context hash",
    )

    model_prompt = plan["model_prompts"].get(model_id)
    if model_prompt is None:
        raise ValueError(f"plan is missing model-specific prompt for {model_id}")
    require_equal(
        row["prompt_sha256"],
        model_prompt["prompt_sha256"],
        f"result/plan prompt hash for {model_id}",
    )
    require_equal(
        int(row["context_tokens"]),
        int(model_prompt["token_count"]),
        f"result/plan prompt token count for {model_id}",
    )
    if row.get("run_fingerprint") is not None:
        require_equal(
            row["run_fingerprint"],
            expected_run_fingerprint,
            "result run fingerprint",
        )
    if plan.get("run_fingerprint") is not None:
        require_equal(
            plan["run_fingerprint"],
            expected_run_fingerprint,
            "plan run fingerprint",
        )
    return context_chunks


def close_enough(actual: float, expected: float, tolerance: float = 1e-10) -> bool:
    return math.isclose(float(actual), float(expected), rel_tol=tolerance, abs_tol=tolerance)


def require_equal(actual: object, expected: object, message: str) -> None:
    if actual != expected:
        raise ValueError(f"{message}: expected {expected!r}, got {actual!r}")


def require_close(actual: float, expected: float, message: str) -> None:
    if not close_enough(actual, expected):
        raise ValueError(f"{message}: expected {expected!r}, got {actual!r}")


def csv_text(rows: Sequence[dict], fields: Sequence[str] | None = None) -> str:
    if fields is None:
        fields = tuple(rows[0]) if rows else ()
    from io import StringIO

    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(fields), extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def json_text(value: object) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _source_paths(project_root: Path) -> list[Path]:
    retrieval_run = (
        project_root
        / "outputs/runs/retrieval-study-validation-400-qwen2.5-1.5b-instruct-4bit"
    )
    final_run = (
        project_root / "outputs/runs/final-evaluation-test-318-two-models"
    )
    return [
        project_root / "data/processed/splits/validation.jsonl",
        project_root / "data/processed/splits/test.jsonl",
        retrieval_run / "development/retrieval.jsonl",
        retrieval_run / "results/baseline_bm25.jsonl",
        retrieval_run / "results/tfidf_cosine.jsonl",
        retrieval_run / "summary.json",
        retrieval_run / "selection_frozen.json",
        retrieval_run / "run_manifest.json",
        final_run / "context_plan.jsonl",
        final_run / "run_manifest.json",
        final_run / "summary.csv",
        project_root / "docs/analysis/final-test-318/six-group-summary.csv",
        project_root
        / "triviaqa_rag/vendor/triviaqa/evaluation/triviaqa_evaluation.py",
        *[
            final_run / "results" / model / f"{condition}.jsonl"
            for model in (
                "qwen2.5_1.5b_instruct_4bit",
                "smollm2_1.7b_instruct_mlx_4bit",
            )
            for condition in CONDITIONS
        ],
    ]


def _source_hashes(project_root: Path) -> dict[str, str]:
    return {
        path.relative_to(project_root).as_posix(): sha256_file(path)
        for path in _source_paths(project_root)
    }


def _load_questions(
    path: Path,
) -> tuple[list[dict], dict[str, dict]]:
    rows = read_jsonl_lines(path)
    index = build_unique_index(rows, ("QuestionId",), str(path))
    return rows, {
        row["QuestionId"]: row
        for row in rows
    }


def _validate_retrieval_row(
    row: dict,
    question: dict,
    *,
    slice_name: str,
    position: int,
    absolute_index: int,
) -> tuple[dict, list[int], int]:
    require_equal(row["question_id"], question["QuestionId"], f"{slice_name} question id")
    require_equal(row["question"], question["QuestionText"], f"{slice_name} question text")
    require_equal(row["phase"], slice_name, f"{slice_name} phase")
    if int(row["retrieval_k"]) < 10:
        raise ValueError(f"{slice_name} row does not retain Recall@10")
    chunks = [chunk_from_record(item) for item in row["retrieved_chunks"]]
    derived_positions = hit_positions(
        chunks,
        retrieval_aliases(question),
    )
    stored_positions = [int(value) for value in row["first_hit_positions"]]
    require_equal(
        derived_positions,
        stored_positions,
        f"{slice_name}/{row['policy']}/{row['question_id']} alias positions",
    )
    derived_recall = recall_flags(derived_positions)
    for k in (1, 5, 10):
        require_equal(
            bool(row[f"recall_at_{k}"]),
            derived_recall[str(k)],
            f"{slice_name}/{row['policy']}/{row['question_id']} Recall@{k}",
        )
    raw_index = int(row["validation_index"])
    expected_raw_index = absolute_index if slice_name == "development" else position
    require_equal(
        raw_index,
        expected_raw_index,
        f"{slice_name}/{row['policy']}/{row['question_id']} raw validation index",
    )
    context_chunks = [
        chunk_from_record(item)
        for item in row.get("context_chunks", [])
    ]
    supplied_alias = context_alias_presence(
        context_chunks,
        retrieval_aliases(question),
    )
    if "supplied_context_alias_available" in row:
        require_equal(
            bool(row["supplied_context_alias_available"]),
            supplied_alias,
            f"{slice_name}/{row['policy']}/{row['question_id']} supplied coverage",
        )
    audit_row = {
        "slice": slice_name,
        "validation_position": position,
        "absolute_validation_index": absolute_index,
        "raw_validation_index": raw_index,
        "policy": row["policy"],
        "question_id": row["question_id"],
        "hit_at_1": derived_recall["1"],
        "hit_at_5": derived_recall["5"],
        "hit_at_10": derived_recall["10"],
        "first_hit_positions": "|".join(str(value) for value in derived_positions),
        "supplied_context_alias_available": supplied_alias,
        "retrieved_chunk_count": len(chunks),
    }
    return audit_row, derived_positions, len(chunks)


def _analyze_retrieval(
    project_root: Path,
    validation_rows: list[dict],
    validation_by_id: dict[str, dict],
) -> tuple[list[dict], list[dict], list[dict], dict]:
    retrieval_run = (
        project_root
        / "outputs/runs/retrieval-study-validation-400-qwen2.5-1.5b-instruct-4bit"
    )
    development_rows = read_jsonl_lines(
        retrieval_run / "development/retrieval.jsonl"
    )
    holdout_policy_rows = {
        policy: read_jsonl_lines(retrieval_run / "results" / f"{policy}.jsonl")
        for policy in HOLDOUT_POLICIES
    }
    development_questions = validation_rows[:200]
    holdout_questions = validation_rows[200:400]
    if len(development_questions) != len(holdout_questions):
        raise ValueError("retrieval slices have unequal sample sizes")

    expected_development = {
        (question["QuestionId"], policy)
        for question in development_questions
        for policy in DEVELOPMENT_POLICIES
    }
    development_index = build_unique_index(
        development_rows,
        ("question_id", "policy"),
        "development retrieval",
        expected_keys=expected_development,
    )
    holdout_positions = {
        question["QuestionId"]: index
        for index, question in enumerate(holdout_questions)
    }
    holdout_index = build_holdout_index(
        holdout_policy_rows,
        [question["QuestionId"] for question in holdout_questions],
        policies=HOLDOUT_POLICIES,
    )

    audit_rows: list[dict] = []
    metric_rows: list[dict] = []
    index_correction: list[dict] = []
    rank_entries = 0
    holdout_predictions: dict[str, dict[str, str]] = {
        policy: {} for policy in HOLDOUT_POLICIES
    }
    for policy in DEVELOPMENT_POLICIES:
        hits = {1: 0, 5: 0, 10: 0}
        for position, question in enumerate(development_questions):
            row = development_index[(question["QuestionId"], policy)]
            audit_row, _, chunk_count = _validate_retrieval_row(
                row,
                question,
                slice_name="development",
                position=position,
                absolute_index=position,
            )
            audit_rows.append(audit_row)
            rank_entries += chunk_count
            for k in hits:
                hits[k] += int(audit_row[f"hit_at_{k}"])
        metric_rows.append(
            {
                "slice": "development_[0:200]",
                "method": policy,
                "method_label": POLICY_LABELS[policy],
                "questions": len(development_questions),
                "recall_at_1_count": hits[1],
                "recall_at_5_count": hits[5],
                "recall_at_10_count": hits[10],
                "recall_at_1_percent": 100 * hits[1] / len(development_questions),
                "recall_at_5_percent": 100 * hits[5] / len(development_questions),
                "recall_at_10_percent": 100 * hits[10] / len(development_questions),
                "rag_exact_match_percent": None,
                "rag_f1_percent": None,
                "supplied_context_alias_recall_percent": None,
            }
        )

    for policy in HOLDOUT_POLICIES:
        hits = {1: 0, 5: 0, 10: 0}
        supplied = 0
        for question in holdout_questions:
            position = holdout_positions[question["QuestionId"]]
            row = holdout_index[(question["QuestionId"], policy)]
            audit_row, _, chunk_count = _validate_retrieval_row(
                row,
                question,
                slice_name="holdout",
                position=position,
                absolute_index=position + 200,
            )
            audit_rows.append(audit_row)
            rank_entries += chunk_count
            holdout_predictions[policy][question["QuestionId"]] = str(row["prediction"])
            derived_official = score_prediction(question, str(row["prediction"]))
            require_close(
                float(row["official"]["exact_match"]),
                derived_official[0],
                f"holdout/{policy}/{question['QuestionId']} official EM",
            )
            require_close(
                float(row["official"]["f1"]),
                derived_official[1],
                f"holdout/{policy}/{question['QuestionId']} official F1",
            )
            for k in hits:
                hits[k] += int(audit_row[f"hit_at_{k}"])
            supplied += int(audit_row["supplied_context_alias_available"])
        official = aggregate_official(holdout_questions, holdout_predictions[policy])
        metric_rows.append(
            {
                "slice": "holdout_[200:400]",
                "method": policy,
                "method_label": POLICY_LABELS[policy],
                "questions": len(holdout_questions),
                "recall_at_1_count": hits[1],
                "recall_at_5_count": hits[5],
                "recall_at_10_count": hits[10],
                "recall_at_1_percent": 100 * hits[1] / len(holdout_questions),
                "recall_at_5_percent": 100 * hits[5] / len(holdout_questions),
                "recall_at_10_percent": 100 * hits[10] / len(holdout_questions),
                "rag_exact_match_percent": official["exact_match"],
                "rag_f1_percent": official["f1"],
                "supplied_context_alias_recall_percent": (
                    100 * supplied / len(holdout_questions)
                ),
            }
        )

    for position, question in enumerate(holdout_questions):
        index_correction.append(
            {
                "question_id": question["QuestionId"],
                "holdout_position": position,
                "raw_validation_index": position,
                "absolute_validation_index": position + 200,
            }
        )

    summary = json.loads((retrieval_run / "summary.json").read_text(encoding="utf-8"))
    for metric in metric_rows:
        questions = int(metric["questions"])
        if metric["slice"].startswith("development"):
            recorded = summary["development_summaries"][metric["method"]]
            require_equal(recorded["questions"], questions, f"{metric['method']} dev count")
            for k in (1, 5, 10):
                require_equal(
                    recorded[f"recall_at_{k}_count"],
                    metric[f"recall_at_{k}_count"],
                    f"{metric['method']} dev Recall@{k} count",
                )
                require_close(
                    recorded[f"recall_at_{k}"],
                    metric[f"recall_at_{k}_percent"] / 100,
                    f"{metric['method']} dev Recall@{k}",
                )
        else:
            recorded = next(
                row
                for row in summary["holdout_policy_summaries"]
                if row["policy"] == metric["method"]
            )
            require_equal(recorded["questions"], questions, f"{metric['method']} holdout count")
            for k in (1, 5, 10):
                require_close(
                    recorded[f"recall_at_{k}"],
                    metric[f"recall_at_{k}_percent"] / 100,
                    f"{metric['method']} holdout Recall@{k}",
                )
            require_close(
                recorded["official_scorer"]["exact_match"],
                metric["rag_exact_match_percent"],
                f"{metric['method']} holdout RAG EM",
            )
            require_close(
                recorded["official_scorer"]["f1"],
                metric["rag_f1_percent"],
                f"{metric['method']} holdout RAG F1",
            )
            require_close(
                recorded["supplied_context_alias_recall"] * 100,
                metric["supplied_context_alias_recall_percent"],
                f"{metric['method']} supplied alias coverage",
            )
    require_equal(
        summary["selected_policy"],
        "tfidf_cosine",
        "frozen retrieval selection",
    )
    if not str(summary["adoption"]).startswith("not adopted"):
        raise ValueError("retrieval artifact unexpectedly adopts the frozen candidate")
    return metric_rows, audit_rows, index_correction, {
        "development_questions": len(development_questions),
        "holdout_questions": len(holdout_questions),
        "rank_checks": rank_entries,
        "ranking_sets": len(audit_rows),
        "raw_holdout_indices_preserved": len(holdout_questions),
        "adoption": summary["adoption"],
    }


def _read_summary_groups(
    path: Path,
) -> tuple[list[dict], list[str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    build_unique_index(
        rows,
        ("model_id", "condition"),
        str(path),
    )
    models: list[str] = []
    for row in rows:
        if row["model_id"] not in models:
            models.append(row["model_id"])
    return rows, models


def _analyze_qa(
    project_root: Path,
    test_rows: list[dict],
    test_by_id: dict[str, dict],
) -> tuple[list[dict], list[dict], list[dict], list[dict], dict]:
    final_run = (
        project_root / "outputs/runs/final-evaluation-test-318-two-models"
    )
    run_manifest = json.loads(
        (final_run / "run_manifest.json").read_text(encoding="utf-8")
    )
    expected_run_fingerprint = run_manifest.get("run_fingerprint")
    recorded_summary_rows, models = _read_summary_groups(final_run / "summary.csv")
    summary_index = build_unique_index(
        recorded_summary_rows,
        ("model_id", "condition"),
        "final summary",
    )
    context_plan_rows = read_jsonl_lines(final_run / "context_plan.jsonl")
    question_ids = [question["QuestionId"] for question in test_rows]
    expected_context_keys = {
        (condition, question_id)
        for condition in CONDITIONS
        for question_id in question_ids
    }
    plan_index = build_unique_index(
        context_plan_rows,
        ("condition", "question_id"),
        "context plan",
        expected_keys=expected_context_keys,
    )

    result_rows: list[dict] = []
    for model in models:
        for condition in CONDITIONS:
            path = final_run / "results" / model / f"{condition}.jsonl"
            rows = read_jsonl_lines(path)
            for row in rows:
                require_equal(row["model_id"], model, f"{model}/{condition} model id")
                require_equal(row["condition"], condition, f"{model}/{condition} condition")
                result_rows.append(row)
    expected_result_keys = {
        (model, condition, question_id)
        for model in models
        for condition in CONDITIONS
        for question_id in question_ids
    }
    result_index = build_unique_index(
        result_rows,
        ("model_id", "condition", "question_id"),
        "final results",
        expected_keys=expected_result_keys,
    )

    rag_alias_by_question: dict[str, bool] = {}
    row_analysis: list[dict] = []
    group_predictions: dict[tuple[str, str], dict[str, str]] = {}
    result_plan_alignment_checks = 0
    run_fingerprint_checks = 0
    for model in models:
        for condition in CONDITIONS:
            predictions: dict[str, str] = {}
            for question in test_rows:
                question_id = question["QuestionId"]
                row = result_index[(model, condition, question_id)]
                require_equal(
                    row["question_id"],
                    question_id,
                    f"{model}/{condition} question id",
                )
                if row["error"] not in (None, ""):
                    raise ValueError(f"{model}/{condition}/{question_id} has an error")
                plan = plan_index[(condition, question_id)]
                context_chunks = validate_result_plan_alignment(
                    plan,
                    row,
                    question,
                    model_id=model,
                    expected_run_fingerprint=expected_run_fingerprint,
                )
                result_plan_alignment_checks += 1
                run_fingerprint_checks += int(
                    row.get("run_fingerprint") is not None
                )
                prediction = str(row["prediction"])
                predictions[question_id] = prediction
                derived = score_prediction(question, prediction)
                require_close(
                    float(row["official"]["exact_match"]),
                    derived[0],
                    f"{model}/{condition}/{question_id} official EM",
                )
                require_close(
                    float(row["official"]["f1"]),
                    derived[1],
                    f"{model}/{condition}/{question_id} official F1",
                )
                if condition == "rag":
                    alias_present = context_alias_presence(
                        context_chunks,
                        retrieval_aliases(question),
                    )
                    if question_id in rag_alias_by_question:
                        require_equal(
                            rag_alias_by_question[question_id],
                            alias_present,
                            f"RAG plan alias coverage for {question_id}",
                        )
                    else:
                        rag_alias_by_question[question_id] = alias_present
                    require_equal(
                        bool(plan["alias_recall_in_supplied_context"]),
                        alias_present,
                        f"plan alias flag for {question_id}",
                    )
                    require_equal(
                        bool(row["alias_recall_in_supplied_context"]),
                        alias_present,
                        f"result alias flag for {model}/{question_id}",
                    )
                row_analysis.append(
                    {
                        "model_id": model,
                        "question_id": question_id,
                        "condition": condition,
                        "prediction": prediction,
                        "exact_match": derived[0],
                        "f1": derived[1],
                        "alias_in_supplied_context": (
                            rag_alias_by_question[question_id]
                            if condition == "rag"
                            else None
                        ),
                    }
                )
            group_predictions[(model, condition)] = predictions

    group_rows: list[dict] = []
    recorded_six_group_path = (
        project_root / "docs/analysis/final-test-318/six-group-summary.csv"
    )
    with recorded_six_group_path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as handle:
        six_group_rows = list(csv.DictReader(handle))
    six_group_index = build_unique_index(
        six_group_rows,
        ("model_id", "condition"),
        "published six-group summary",
    )
    for model in models:
        for condition in CONDITIONS:
            predictions = group_predictions[(model, condition)]
            official = aggregate_official(test_rows, predictions)
            recorded = summary_index[(model, condition)]
            published = six_group_index[(model, condition)]
            require_equal(int(recorded["questions"]), len(test_rows), "summary question count")
            require_close(
                float(recorded["exact_match"]),
                official["exact_match"],
                f"{model}/{condition} aggregate EM",
            )
            require_close(
                float(recorded["f1"]),
                official["f1"],
                f"{model}/{condition} aggregate F1",
            )
            require_close(
                float(published["exact_match_percent"]),
                official["exact_match"],
                f"{model}/{condition} published EM",
            )
            require_close(
                float(published["f1_percent"]),
                official["f1"],
                f"{model}/{condition} published F1",
            )
            group_rows.append(
                {
                    "model_id": model,
                    "condition": condition,
                    "questions": len(test_rows),
                    "exact_match_percent": official["exact_match"],
                    "f1_percent": official["f1"],
                }
            )

    alias_group_rows: list[dict] = []
    for model in models:
        rag_rows = [
            row
            for row in row_analysis
            if row["model_id"] == model and row["condition"] == "rag"
        ]
        for alias_present in (True, False):
            selected = [
                row
                for row in rag_rows
                if row["alias_in_supplied_context"] is alias_present
            ]
            correct = sum(int(row["exact_match"] == 1.0) for row in selected)
            wrong = len(selected) - correct
            alias_group_rows.append(
                {
                    "model_id": model,
                    "alias_in_supplied_context": alias_present,
                    "questions": len(selected),
                    "exact_match_correct": correct,
                    "exact_match_wrong": wrong,
                    "conditional_exact_match": safe_rate(correct, len(selected)),
                    "conditional_mean_f1": mean_or_none(
                        [float(row["f1"]) for row in selected]
                    ),
                    "present_error_rate": (
                        safe_rate(wrong, len(selected))
                        if alias_present
                        else None
                    ),
                    "absent_success_rate": (
                        safe_rate(correct, len(selected))
                        if not alias_present
                        else None
                    ),
                }
            )

    no_change_rows: list[dict] = []
    for model in models:
        closed_predictions = group_predictions[(model, "closed_book")]
        rag_predictions = group_predictions[(model, "rag")]
        same_em = 0
        both_correct = 0
        both_wrong = 0
        different_predictions = 0
        different_f1 = 0
        for question_id in question_ids:
            closed = result_index[(model, "closed_book", question_id)]
            rag = result_index[(model, "rag", question_id)]
            closed_correct = float(closed["official"]["exact_match"]) == 1.0
            rag_correct = float(rag["official"]["exact_match"]) == 1.0
            if closed_correct == rag_correct:
                same_em += 1
                both_correct += int(closed_correct and rag_correct)
                both_wrong += int(not closed_correct and not rag_correct)
                different_predictions += int(
                    closed_predictions[question_id] != rag_predictions[question_id]
                )
                different_f1 += int(
                    not close_enough(
                        float(closed["official"]["f1"]),
                        float(rag["official"]["f1"]),
                    )
                )
        no_change_rows.append(
            {
                "model_id": model,
                "same_em_questions": same_em,
                "both_correct": both_correct,
                "both_wrong": both_wrong,
                "different_prediction_strings": different_predictions,
                "different_f1_values": different_f1,
            }
        )

    counts = {
        model: {
            ("present" if row["alias_in_supplied_context"] else "absent"): row
            for row in alias_group_rows
            if row["model_id"] == model
        }
        for model in models
    }
    for model in models:
        if set(counts[model]) != {"present", "absent"}:
            raise ValueError(f"{model} does not have both defined alias groups")
        present = counts[model]["present"]
        absent = counts[model]["absent"]
        require_equal(
            int(present["questions"]) + int(absent["questions"]),
            len(test_rows),
            f"{model} alias denominator reconciliation",
        )
        require_equal(
            int(present["exact_match_correct"])
            + int(absent["exact_match_correct"]),
            sum(
                int(row["exact_match"] == 1.0)
                for row in row_analysis
                if row["model_id"] == model and row["condition"] == "rag"
            ),
            f"{model} alias success reconciliation",
        )
    return (
        alias_group_rows,
        row_analysis,
        no_change_rows,
        group_rows,
        {
            "questions": len(test_rows),
            "logical_outputs": len(result_rows),
            "result_plan_alignment_checks": result_plan_alignment_checks,
            "run_fingerprint_checks": run_fingerprint_checks,
            "models": models,
            "conditions": list(CONDITIONS),
            "context_plan_rows": len(context_plan_rows),
            "alias_present_by_model": {
                model: int(counts[model]["present"]["questions"])
                for model in models
            },
            "alias_absent_by_model": {
                model: int(counts[model]["absent"]["questions"])
                for model in models
            },
        },
    )


def _fmt(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "--"
    return f"{value:.{digits}f}"


def _latex_escape(value: str) -> str:
    return (
        value.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
    )


def _retrieval_table(metric_rows: list[dict]) -> str:
    lines = [
        "% Generated by scripts/analyze_report_completion.py",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Validation-only retrieval and held-out RAG comparison. Development uses 200 questions and includes all three retrieval methods; holdout uses disjoint questions [200:400] and only the baseline and frozen TF-IDF candidate. Dashes mark conditions that were not run.}",
        r"\label{tab:retrieval-complete}",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"Slice & Method & \multicolumn{3}{c}{Recall (\%)} & \multicolumn{2}{c}{Holdout RAG (\%)} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
        r" & & @1 & @5 & @10 & EM & F1 \\",
        r"\midrule",
    ]
    for row in metric_rows:
        slice_label = (
            "Development [0:200]"
            if row["slice"].startswith("development")
            else "Holdout [200:400]"
        )
        lines.append(
            "{} & {} & {} & {} & {} & {} & {} \\\\".format(
                slice_label,
                _latex_escape(row["method_label"]),
                _fmt(row["recall_at_1_percent"]),
                _fmt(row["recall_at_5_percent"]),
                _fmt(row["recall_at_10_percent"]),
                _fmt(row["rag_exact_match_percent"]),
                _fmt(row["rag_f1_percent"], 4),
            )
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def _alias_table(alias_group_rows: list[dict]) -> str:
    lines = [
        "% Generated by scripts/analyze_report_completion.py",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Quality conditional on lexical alias occurrence in the RAG chunks actually supplied to each model. Aliases and answers use the unchanged official TriviaQA scorer. The two alias groups partition all 318 questions for each model.}",
        r"\label{tab:alias-conditional}",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"Model & Alias in supplied RAG context & N & EM correct & EM wrong & EM (\%) & \shortstack{Mean official\\F1 (\%)} \\",
        r"\midrule",
    ]
    for row in alias_group_rows:
        model = MODEL_SHORT_LABELS.get(row["model_id"], row["model_id"])
        alias_label = "Present" if row["alias_in_supplied_context"] else "Absent"
        lines.append(
            "{} & {} & {} & {} & {} & {} & {} \\\\".format(
                _latex_escape(model),
                alias_label,
                row["questions"],
                row["exact_match_correct"],
                row["exact_match_wrong"],
                _fmt(
                    None
                    if row["conditional_exact_match"] is None
                    else 100 * row["conditional_exact_match"],
                    1,
                ),
                _fmt(
                    None
                    if row["conditional_mean_f1"] is None
                    else 100 * row["conditional_mean_f1"],
                    1,
                ),
            )
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def _report_macros(
    retrieval_checks: dict,
    alias_group_rows: list[dict],
    no_change_rows: list[dict],
) -> str:
    by_model = {
        model: {
            bool(row["alias_in_supplied_context"]): row
            for row in alias_group_rows
            if row["model_id"] == model
        }
        for model in MODEL_SHORT_LABELS
    }
    qwen = by_model["qwen2.5_1.5b_instruct_4bit"]
    smol = by_model["smollm2_1.7b_instruct_mlx_4bit"]
    no_change = {row["model_id"]: row for row in no_change_rows}
    qwen_change = no_change["qwen2.5_1.5b_instruct_4bit"]
    smol_change = no_change["smollm2_1.7b_instruct_mlx_4bit"]
    values = {
        "QwenAliasPresentN": qwen[True]["questions"],
        "QwenAliasPresentEM": 100 * qwen[True]["conditional_exact_match"],
        "QwenAliasPresentFone": 100 * qwen[True]["conditional_mean_f1"],
        "QwenAliasPresentError": 100 * qwen[True]["present_error_rate"],
        "QwenAliasAbsentN": qwen[False]["questions"],
        "QwenAliasAbsentEM": 100 * qwen[False]["conditional_exact_match"],
        "QwenAliasAbsentFone": 100 * qwen[False]["conditional_mean_f1"],
        "SmolAliasPresentN": smol[True]["questions"],
        "SmolAliasPresentEM": 100 * smol[True]["conditional_exact_match"],
        "SmolAliasPresentFone": 100 * smol[True]["conditional_mean_f1"],
        "SmolAliasPresentError": 100 * smol[True]["present_error_rate"],
        "SmolAliasAbsentN": smol[False]["questions"],
        "SmolAliasAbsentEM": 100 * smol[False]["conditional_exact_match"],
        "SmolAliasAbsentFone": 100 * smol[False]["conditional_mean_f1"],
        "QwenSameEM": qwen_change["same_em_questions"],
        "QwenSameEMDifferentPredictions": qwen_change[
            "different_prediction_strings"
        ],
        "SmolSameEM": smol_change["same_em_questions"],
        "SmolSameEMDifferentPredictions": smol_change[
            "different_prediction_strings"
        ],
        "RetrievalRankEntries": retrieval_checks["rank_checks"],
        "RetrievalRankingSets": retrieval_checks["ranking_sets"],
    }
    allowed = {
        "QwenAliasPresentN",
        "QwenAliasPresentEM",
        "QwenAliasPresentFone",
        "QwenAliasPresentError",
        "QwenAliasAbsentN",
        "QwenAliasAbsentEM",
        "QwenAliasAbsentFone",
        "SmolAliasPresentN",
        "SmolAliasPresentEM",
        "SmolAliasPresentFone",
        "SmolAliasPresentError",
        "SmolAliasAbsentN",
        "SmolAliasAbsentEM",
        "SmolAliasAbsentFone",
        "QwenSameEM",
        "QwenSameEMDifferentPredictions",
        "SmolSameEM",
        "SmolSameEMDifferentPredictions",
        "RetrievalRankEntries",
        "RetrievalRankingSets",
    }
    lines = ["% Generated by scripts/analyze_report_completion.py"]
    for name in sorted(allowed):
        value = values[name]
        if isinstance(value, float):
            lines.append(rf"\newcommand{{\{name}}}{{{value:.1f}}}")
        else:
            lines.append(rf"\newcommand{{\{name}}}{{{value}}}")
    return "\n".join(lines) + "\n"


def _analysis_note(
    retrieval_metric_rows: list[dict],
    retrieval_checks: dict,
    alias_group_rows: list[dict],
    no_change_rows: list[dict],
    qa_checks: dict,
    source_hashes: dict[str, str],
) -> str:
    lines = [
        "# Completed Report Analyses",
        "",
        "This note reports two post-hoc derivations from existing artifacts. It",
        "does not load a model, perform inference, change a frozen protocol, or",
        "replace historical raw rows.",
        "",
        "## Controlled retrieval",
        "",
        (
            f"The derivation covers {retrieval_checks['development_questions']} "
            f"development questions and {retrieval_checks['holdout_questions']} "
            "disjoint holdout questions."
        ),
        "These form two disjoint slices and five slice-method combinations.",
        (
            f"It verified {retrieval_checks['rank_checks']:,} top-10 rank positions "
            "against the recorded per-question hit positions and summary."
        ),
        "",
        "| Slice | Method | Questions | R@1 | R@5 | R@10 | Holdout RAG EM | Holdout RAG F1 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in retrieval_metric_rows:
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                row["slice"],
                row["method_label"],
                row["questions"],
                _fmt(row["recall_at_1_percent"]),
                _fmt(row["recall_at_5_percent"]),
                _fmt(row["recall_at_10_percent"]),
                _fmt(row["rag_exact_match_percent"]),
                _fmt(row["rag_f1_percent"], 4),
            )
        )
    lines.extend(
        [
            "",
            "Title BM25 has no holdout result. The historical holdout rows retain",
            "relative indices 0 to 199; the correction table maps them to absolute",
            "validation positions 200 to 399 by question ID without rewriting the raw",
            "files. The frozen TF-IDF condition improved lexical coverage but tied",
            "RAG EM and slightly reduced F1, so the baseline remains the default.",
            "",
            "## QA conditional on supplied alias coverage",
            "",
            f"The analysis joins {qa_checks['questions']} frozen test questions to",
            f"{qa_checks['logical_outputs']} existing model-condition rows by explicit",
            "model, condition, and question ID. Every result row is checked against",
            "its model-specific plan for ordered context IDs, shared-context hash,",
            "message and user-context hashes, prompt hash, recorded prompt-token count,",
            "and run fingerprint. Alias presence is then recomputed from the chunks",
            "actually supplied for RAG, using the official normalized aliases.",
            "",
            "| Model | Alias | N | EM correct | EM wrong | Conditional EM (%) | Mean official F1 (%) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in alias_group_rows:
        model = MODEL_SHORT_LABELS.get(row["model_id"], row["model_id"])
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} |".format(
                model,
                "Present" if row["alias_in_supplied_context"] else "Absent",
                row["questions"],
                row["exact_match_correct"],
                row["exact_match_wrong"],
                _fmt(
                    None
                    if row["conditional_exact_match"] is None
                    else 100 * row["conditional_exact_match"]
                ),
                _fmt(
                    None
                    if row["conditional_mean_f1"] is None
                    else 100 * row["conditional_mean_f1"]
                ),
            )
        )
    lines.extend(
        [
            "",
            "For every model these groups partition all questions. The aggregate",
            "EM/F1 values were independently recomputed with the unchanged official",
            "scorer and reconciled to the published six-group summary.",
            "Plan/result alignment compares stored prompt metadata; this derivation",
            "does not load tokenizers or recompute rendered prompt token counts.",
            "",
            "Alias presence is a lexical proxy and does not establish semantic",
            "sufficiency or causality. Success without an alias is not evidence that a",
            "model used parametric knowledge, and failure with an alias is not evidence",
            "that distractors caused the error.",
            "",
            "Closed-book and RAG rows with the same EM category can still differ in",
            "their prediction strings or F1. The stored counts are:",
            "",
            "| Model | Same-EM rows | Different predictions | Different F1 |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for row in no_change_rows:
        lines.append(
            "| {} | {} | {} | {} |".format(
                MODEL_SHORT_LABELS.get(row["model_id"], row["model_id"]),
                row["same_em_questions"],
                row["different_prediction_strings"],
                row["different_f1_values"],
            )
        )
    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            "```bash",
            ".venv/bin/python scripts/analyze_report_completion.py",
            ".venv/bin/python -m pytest tests/test_report_analysis_completion.py -q",
            "```",
            "",
            "## Source hashes",
            "",
            "| Source | SHA-256 |",
            "| --- | --- |",
        ]
    )
    for path, digest in source_hashes.items():
        lines.append(f"| `{path}` | `{digest}` |")
    lines.append("")
    return "\n".join(lines)


def build_artifacts(project_root: Path) -> dict[Path, str]:
    project_root = project_root.resolve()
    validation_rows, validation_by_id = _load_questions(
        project_root / "data/processed/splits/validation.jsonl"
    )
    test_rows, test_by_id = _load_questions(
        project_root / "data/processed/splits/test.jsonl"
    )
    (
        retrieval_metric_rows,
        retrieval_audit_rows,
        index_correction_rows,
        retrieval_checks,
    ) = _analyze_retrieval(project_root, validation_rows, validation_by_id)
    (
        alias_group_rows,
        qa_row_analysis,
        no_change_rows,
        group_rows,
        qa_checks,
    ) = _analyze_qa(project_root, test_rows, test_by_id)
    source_hashes = _source_hashes(project_root)

    summary = {
        "schema_version": 1,
        "status": "passed",
        "scope": "existing-output post-hoc analysis; no model inference",
        "retrieval": {
            "checks": retrieval_checks,
            "metrics": retrieval_metric_rows,
        },
        "qa": {
            "checks": qa_checks,
            "alias_groups": alias_group_rows,
            "no_change": no_change_rows,
            "six_groups": group_rows,
        },
        "source_hashes": source_hashes,
    }
    output_dir = project_root / DEFAULT_OUTPUT_DIR
    table_dir = project_root / DEFAULT_TABLE_DIR
    retrieval_fields = (
        "slice",
        "method",
        "method_label",
        "questions",
        "recall_at_1_count",
        "recall_at_5_count",
        "recall_at_10_count",
        "recall_at_1_percent",
        "recall_at_5_percent",
        "recall_at_10_percent",
        "rag_exact_match_percent",
        "rag_f1_percent",
        "supplied_context_alias_recall_percent",
    )
    alias_fields = (
        "model_id",
        "alias_in_supplied_context",
        "questions",
        "exact_match_correct",
        "exact_match_wrong",
        "conditional_exact_match",
        "conditional_mean_f1",
        "present_error_rate",
        "absent_success_rate",
    )
    no_change_fields = (
        "model_id",
        "same_em_questions",
        "both_correct",
        "both_wrong",
        "different_prediction_strings",
        "different_f1_values",
    )
    source_hash_rows = [
        {"source": path, "sha256": digest}
        for path, digest in source_hashes.items()
    ]
    return {
        output_dir / "retrieval-metrics.csv": csv_text(
            retrieval_metric_rows,
            retrieval_fields,
        ),
        output_dir / "retrieval-hit-audit.csv": csv_text(retrieval_audit_rows),
        output_dir / "validation-index-correction.csv": csv_text(
            index_correction_rows
        ),
        output_dir / "qa-alias-groups.csv": csv_text(
            alias_group_rows,
            alias_fields,
        ),
        output_dir / "qa-row-analysis.csv": csv_text(qa_row_analysis),
        output_dir / "qa-no-change.csv": csv_text(
            no_change_rows,
            no_change_fields,
        ),
        output_dir / "six-group-replay.csv": csv_text(group_rows),
        output_dir / "source-hashes.csv": csv_text(source_hash_rows),
        output_dir / "summary.json": json_text(summary),
        output_dir.parent / "report-analysis-completion.md": _analysis_note(
            retrieval_metric_rows,
            retrieval_checks,
            alias_group_rows,
            no_change_rows,
            qa_checks,
            source_hashes,
        ),
        table_dir / "validation-analysis.tex": _retrieval_table(
            retrieval_metric_rows
        ),
        table_dir / "qa-alias-conditional.tex": _alias_table(alias_group_rows),
        table_dir / "report-analysis-values.tex": _report_macros(
            retrieval_checks,
            alias_group_rows,
            no_change_rows,
        ),
    }


def write_artifacts(artifacts: dict[Path, str]) -> None:
    for path, content in artifacts.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(content, encoding="utf-8", newline="")
        temporary.replace(path)


def check_artifacts(artifacts: dict[Path, str]) -> None:
    stale = []
    for path, content in artifacts.items():
        if not path.exists():
            stale.append(str(path))
            continue
        with path.open("r", encoding="utf-8", newline="") as handle:
            if handle.read() != content:
                stale.append(str(path))
    if stale:
        raise ValueError(f"analysis outputs are stale or missing: {stale}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce report completion analyses from existing outputs."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify that checked-in derived artifacts match a fresh derivation",
    )
    args = parser.parse_args()
    artifacts = build_artifacts(args.project_root)
    if args.check:
        check_artifacts(artifacts)
        print(f"verified {len(artifacts)} derived artifacts")
    else:
        write_artifacts(artifacts)
        print(f"wrote {len(artifacts)} derived artifacts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
