from __future__ import annotations

from pathlib import Path

import pytest

from triviaqa_rag.config import (
    MODEL_CONTEXT_TOKENS,
    BenchmarkConfig,
    GenerationConfig,
)
from triviaqa_rag.data import validate_evidence_limit
from triviaqa_rag.provenance import write_jsonl
from triviaqa_rag.runner import select_validation_subset


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_new_tokens": 0},
        {"max_new_tokens": -1},
        {"max_new_tokens": 257},
        {"max_input_tokens": 0},
        {"max_input_tokens": -5},
        {"max_input_tokens": MODEL_CONTEXT_TOKENS},
        {"max_input_tokens": MODEL_CONTEXT_TOKENS - 1, "max_new_tokens": 2},
    ],
)
def test_generation_budget_rejects_invalid_or_overflowing_values(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        GenerationConfig(**kwargs)


def test_generation_budget_accepts_exact_context_boundary() -> None:
    config = GenerationConfig(
        max_input_tokens=MODEL_CONTEXT_TOKENS - 1,
        max_new_tokens=1,
    )
    assert config.max_input_tokens + config.max_new_tokens == MODEL_CONTEXT_TOKENS


@pytest.mark.parametrize("limit", [0, -1])
def test_benchmark_limit_must_be_positive(limit: int) -> None:
    with pytest.raises(ValueError, match="limit"):
        BenchmarkConfig(limit=limit).validate()


def test_benchmark_subset_rejects_empty_or_oversized_split(tmp_path: Path) -> None:
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    with pytest.raises(ValueError, match="empty"):
        select_validation_subset(split_dir, "validation", 1)

    questions = [{"QuestionId": "q1"}, {"QuestionId": "q2"}]
    write_jsonl(split_dir / "validation.jsonl", questions)
    with pytest.raises(ValueError, match="exceeds"):
        select_validation_subset(split_dir, "validation", 3)
    assert select_validation_subset(split_dir, "validation", 2) == questions


@pytest.mark.parametrize("limit", [0, -1, 3])
def test_evidence_limit_is_bounded_by_validation(limit: int) -> None:
    with pytest.raises(ValueError):
        validate_evidence_limit(limit, [{"QuestionId": "q1"}, {"QuestionId": "q2"}])

