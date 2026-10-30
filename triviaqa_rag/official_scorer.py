from __future__ import annotations

import sys
from pathlib import Path


_VENDOR_ROOT = Path(__file__).resolve().parent / "vendor/triviaqa"
if str(_VENDOR_ROOT) not in sys.path:
    sys.path.insert(0, str(_VENDOR_ROOT))

from evaluation.triviaqa_evaluation import (  # noqa: E402
    evaluate_triviaqa,
    exact_match_score,
    f1_score,
    get_ground_truths,
    metric_max_over_ground_truths,
    normalize_answer,
)

__all__ = [
    "evaluate_triviaqa",
    "exact_match_score",
    "f1_score",
    "get_ground_truths",
    "metric_max_over_ground_truths",
    "normalize_answer",
]

