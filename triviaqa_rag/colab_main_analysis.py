"""Official scoring and paired analysis for the main TriviaQA experiment."""

from __future__ import annotations

import math
import random
import sys
from collections import defaultdict
from pathlib import Path


SCORER_ROOT = Path(__file__).resolve().parent / "scorer"
if SCORER_ROOT.is_dir() and str(SCORER_ROOT) not in sys.path:
    sys.path.insert(0, str(SCORER_ROOT))

try:
    from triviaqa_rag.official_scorer import (
        evaluate_triviaqa,
        exact_match_score,
        f1_score,
        get_ground_truths,
        metric_max_over_ground_truths,
    )
except ImportError:
    from evaluation.triviaqa_evaluation import (
        evaluate_triviaqa,
        exact_match_score,
        f1_score,
        get_ground_truths,
        metric_max_over_ground_truths,
    )


CONDITIONS = ("closed_book", "rag", "oracle")
PRIMARY_CONDITION = "rag"


class MainAnalysisError(RuntimeError):
    """Raised when a main result violates its paired evaluation contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise MainAnalysisError(message)


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    location = (len(ordered) - 1) * probability
    lower = math.floor(location)
    upper = math.ceil(location)
    if lower == upper:
        return ordered[lower]
    weight = location - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def paired_bootstrap(
    base_scores: list[float],
    adapted_scores: list[float],
    *,
    seed: int,
    resamples: int = 2_000,
) -> dict:
    _require(
        len(base_scores) == len(adapted_scores) and base_scores,
        "bootstrap arrays must be nonempty and paired",
    )
    rng = random.Random(seed)
    count = len(base_scores)
    estimates = []
    for _ in range(resamples):
        indices = [rng.randrange(count) for _ in range(count)]
        estimates.append(
            sum(adapted_scores[index] - base_scores[index] for index in indices)
            / count
        )
    point = sum(
        adapted - base
        for base, adapted in zip(base_scores, adapted_scores, strict=True)
    ) / count
    return {
        "questions": count,
        "resamples": resamples,
        "seed": seed,
        "delta": 100 * point,
        "ci95_low": 100 * _percentile(estimates, 0.025),
        "ci95_high": 100 * _percentile(estimates, 0.975),
    }


def _validate_rows(
    rows: list[dict],
    *,
    expected_ids: set[str],
    version: str,
) -> dict[tuple[str, str], dict]:
    indexed = {}
    for row in rows:
        question_id = row.get("question_id")
        condition = row.get("condition")
        key = (question_id, condition)
        _require(question_id in expected_ids, f"{version} unexpected question: {question_id}")
        _require(condition in CONDITIONS, f"{version} unsupported condition: {condition}")
        _require(key not in indexed, f"{version} duplicate row: {key}")
        _require(row.get("version") == version, f"{version} version label mismatch")
        _require(row.get("error") is None, f"{version} row has an error: {key}")
        _require(
            isinstance(row.get("prompt_sha256"), str) and row["prompt_sha256"],
            f"{version} row lacks prompt hash: {key}",
        )
        indexed[key] = row
    expected = {
        (question_id, condition)
        for question_id in expected_ids
        for condition in CONDITIONS
    }
    _require(set(indexed) == expected, f"{version} does not contain the exact row matrix")
    return indexed


def score_condition(
    rows: dict[tuple[str, str], dict],
    answers: dict[str, dict],
    condition: str,
) -> dict:
    qids = sorted(qid for qid, row_condition in rows if row_condition == condition)
    predictions = {qid: rows[(qid, condition)]["prediction"] for qid in qids}
    metrics = evaluate_triviaqa(
        answers,
        predictions,
        qid_list=qids,
        mute=True,
    )
    per_question = {}
    for qid in qids:
        aliases = get_ground_truths(answers[qid])
        per_question[qid] = {
            "exact_match": metric_max_over_ground_truths(
                exact_match_score,
                predictions[qid],
                aliases,
            ),
            "f1": metric_max_over_ground_truths(
                f1_score,
                predictions[qid],
                aliases,
            ),
        }
    return {**metrics, "questions": len(qids), "per_question": per_question}


def _cost_summary(rows: dict[tuple[str, str], dict], condition: str) -> dict:
    selected = [
        row for (question_id, row_condition), row in rows.items()
        if row_condition == condition
    ]
    return {
        "generation_seconds": sum(float(row.get("seconds", 0)) for row in selected),
        "input_tokens": sum(int(row.get("input_tokens", 0)) for row in selected),
        "generated_tokens": sum(int(row.get("generated_tokens", 0)) for row in selected),
        "peak_allocated_gib_max": max(
            (float(row.get("peak_allocated_gib", 0)) for row in selected),
            default=0,
        ),
    }


def analyze_main_results(
    *,
    base_rows: list[dict],
    adapted_rows: list[dict],
    answer_rows: list[dict],
    prompt_rows: list[dict],
    retrieval_rows: list[dict],
    bootstrap_seed: int,
    bootstrap_resamples: int = 2_000,
    model_id: str,
    model_revision: str,
    run_fingerprint: str,
) -> dict:
    answers = {
        row["question_id"]: row["answer_object"] for row in answer_rows
    }
    expected_ids = set(answers)
    base = _validate_rows(base_rows, expected_ids=expected_ids, version="base")
    adapted = _validate_rows(adapted_rows, expected_ids=expected_ids, version="adapted")
    prompt_pairs = {}
    for row in prompt_rows:
        key = (row["question_id"], row["condition"])
        _require(key not in prompt_pairs, f"duplicate prompt row: {key}")
        prompt_pairs[key] = row
    expected_keys = {
        (question_id, condition)
        for question_id in expected_ids
        for condition in CONDITIONS
    }
    _require(set(prompt_pairs) == expected_keys, "prompt matrix is incomplete")
    for key in expected_keys:
        _require(
            base[key]["prompt_sha256"] == adapted[key]["prompt_sha256"]
            == prompt_pairs[key]["prompt_sha256"],
            f"base/adapted prompt mismatch: {key}",
        )
    metrics = {}
    deltas = {}
    paired = {}
    for version, rows in (("base", base), ("adapted", adapted)):
        metrics[version] = {
            condition: score_condition(rows, answers, condition)
            for condition in CONDITIONS
        }
        metrics[version]["costs"] = {
            condition: _cost_summary(rows, condition)
            for condition in CONDITIONS
        }
    for condition in CONDITIONS:
        base_metric = metrics["base"][condition]
        adapted_metric = metrics["adapted"][condition]
        deltas[condition] = {
            "exact_match": adapted_metric["exact_match"] - base_metric["exact_match"],
            "f1": adapted_metric["f1"] - base_metric["f1"],
        }
        ids = sorted(expected_ids)
        paired[condition] = {
            "exact_match": paired_bootstrap(
                [
                    float(
                        base_metric["per_question"][qid]["exact_match"]
                    )
                    for qid in ids
                ],
                [
                    float(
                        adapted_metric["per_question"][qid]["exact_match"]
                    )
                    for qid in ids
                ],
                seed=bootstrap_seed,
                resamples=bootstrap_resamples,
            ),
            "f1": paired_bootstrap(
                [
                    float(base_metric["per_question"][qid]["f1"])
                    for qid in ids
                ],
                [
                    float(adapted_metric["per_question"][qid]["f1"])
                    for qid in ids
                ],
                seed=bootstrap_seed,
                resamples=bootstrap_resamples,
            ),
        }
        transitions = defaultdict(int, {
            "both_correct": 0,
            "gained": 0,
            "lost": 0,
            "both_incorrect": 0,
        })
        for qid in ids:
            base_correct = base_metric["per_question"][qid]["exact_match"]
            adapted_correct = adapted_metric["per_question"][qid]["exact_match"]
            transitions[
                "both_correct"
                if base_correct and adapted_correct
                else "gained"
                if adapted_correct
                else "lost"
                if base_correct
                else "both_incorrect"
            ] += 1
        paired[condition]["exact_transitions"] = dict(transitions)
        paired[condition]["changed_predictions"] = sum(
            base[(qid, condition)]["prediction"]
            != adapted[(qid, condition)]["prediction"]
            for qid in ids
        )

    retrieval = {
        row["question_id"]: row for row in retrieval_rows
    }
    _require(set(retrieval) == expected_ids, "retrieval matrix is incomplete")
    grouped = {}
    for version in ("base", "adapted"):
        grouped[version] = {}
        for present in (True, False):
            selected_ids = [
                qid for qid in expected_ids
                if prompt_pairs[(qid, "rag")]["supplied_alias_present"] is present
            ]
            if not selected_ids:
                grouped[version]["alias_present" if present else "alias_absent"] = {
                    "questions": 0,
                    "exact_match": None,
                    "f1": None,
                }
                continue
            em = sum(
                metrics[version]["rag"]["per_question"][qid]["exact_match"]
                for qid in selected_ids
            ) / len(selected_ids)
            f1 = sum(
                metrics[version]["rag"]["per_question"][qid]["f1"]
                for qid in selected_ids
            ) / len(selected_ids)
            grouped[version]["alias_present" if present else "alias_absent"] = {
                "questions": len(selected_ids),
                "exact_match": 100 * em,
                "f1": 100 * f1,
            }
    return {
        "schema_version": 1,
        "status": "complete",
        "run_fingerprint": run_fingerprint,
        "model_id": model_id,
        "model_revision": model_revision,
        "questions": len(expected_ids),
        "conditions": list(CONDITIONS),
        "metrics": metrics,
        "deltas": deltas,
        "paired": paired,
        "primary_endpoint": {
            "condition": PRIMARY_CONDITION,
            "exact_match_delta": deltas[PRIMARY_CONDITION]["exact_match"],
            "exact_match_ci95": paired[PRIMARY_CONDITION]["exact_match"],
        },
        "retrieval": {
            "alias_recall_at_1": sum(
                row["recall"]["1"] for row in retrieval.values()
            ) / len(retrieval),
            "alias_recall_at_5": sum(
                row["recall"]["5"] for row in retrieval.values()
            ) / len(retrieval),
            "alias_recall_at_10": sum(
                row["recall"]["10"] for row in retrieval.values()
            ) / len(retrieval),
        },
        "conditional_rag": grouped,
        "uncertainty_note": (
            "Question-level paired bootstrap intervals are descriptive for one "
            "saved model per version and evaluation uncertainty; they are not "
            "training-seed variance."
        ),
    }
