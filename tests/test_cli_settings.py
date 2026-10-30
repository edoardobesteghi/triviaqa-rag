from __future__ import annotations

from triviaqa_rag.cli import _settings, build_parser
from triviaqa_rag.config import BenchmarkConfig


def test_benchmark_cli_still_constructs_its_settings_without_inference() -> None:
    args = build_parser().parse_args(
        [
            "benchmark",
            "--limit",
            "7",
            "--retrieval-k",
            "12",
            "--rag-k",
            "4",
            "--conditions",
            "closed_book,oracle",
        ]
    )

    settings = _settings(args)

    assert isinstance(settings, BenchmarkConfig)
    assert settings.limit == 7
    assert settings.retrieval_k == 12
    assert settings.rag_k == 4
    assert settings.conditions == ("closed_book", "oracle")
