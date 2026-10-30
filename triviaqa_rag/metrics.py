from __future__ import annotations

import re

from .evidence import Chunk
from .official_scorer import (
    evaluate_triviaqa,
    get_ground_truths,
    metric_max_over_ground_truths,
    exact_match_score,
    f1_score,
    normalize_answer,
)


def question_gold(question: dict) -> list[str]:
    return get_ground_truths(question["Answer"])


def retrieval_aliases(question: dict) -> list[str]:
    return list(question["Answer"]["NormalizedAliases"])


def chunk_has_answer(chunk: Chunk, aliases: list[str]) -> bool:
    normalized = normalize_answer(chunk.text)
    for alias in aliases:
        if not alias:
            continue
        if re.search(rf"(?:^| ){re.escape(alias)}(?: |$)", normalized):
            return True
    return False


def retrieval_hits(
    question: dict,
    ranked_chunks: list[Chunk],
) -> tuple[bool, bool, bool, list[int]]:
    aliases = retrieval_aliases(question)
    hit_positions = [
        index
        for index, chunk in enumerate(ranked_chunks, start=1)
        if chunk_has_answer(chunk, aliases)
    ]
    return (
        bool(hit_positions and hit_positions[0] <= 1),
        bool(hit_positions and hit_positions[0] <= 5),
        bool(hit_positions and hit_positions[0] <= 10),
        hit_positions,
    )


def oracle_chunks(question: dict, chunks: list[Chunk]) -> list[Chunk]:
    aliases = question_gold(question)
    return [chunk for chunk in chunks if chunk_has_answer(chunk, aliases)]


def score_prediction(question: dict, prediction: str) -> tuple[float, float]:
    truths = question_gold(question)
    exact = float(
        metric_max_over_ground_truths(exact_match_score, prediction, truths)
    )
    f1 = float(metric_max_over_ground_truths(f1_score, prediction, truths))
    return exact, f1


def aggregate_official(
    questions: list[dict], predictions: dict[str, str]
) -> dict:
    ground_truth = {
        question["QuestionId"]: question["Answer"] for question in questions
    }
    return evaluate_triviaqa(
        ground_truth,
        predictions,
        qid_list=[question["QuestionId"] for question in questions],
        mute=True,
    )

