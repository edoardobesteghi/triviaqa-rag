from dataclasses import asdict
import json

import pytest

from triviaqa_rag.cli import build_parser
from triviaqa_rag.config import GenerationConfig
from triviaqa_rag.decision_controller import Decision
from triviaqa_rag.decision_pipeline import DecisionBudget
from triviaqa_rag.decision_study import execute_rows, load_completed, run_lock, summarize
from triviaqa_rag.provenance import (FingerprintMismatch, append_jsonl, ensure_run_identity)
from test_decision_controller import Generator, pool


def questions():
    return [{"QuestionId": "q", "QuestionText": "Where was Judi Dench born?",
             "Answer": {"Aliases": ["York"], "NormalizedAliases": ["york"], "Value": "York"}}]


def test_cli_defaults_and_no_test_split_option():
    args = build_parser().parse_args(["decision-study"])
    assert (args.limit, args.initial_k, args.max_k) == (30, 2, 5)
    with pytest.raises(SystemExit):
        build_parser().parse_args(["decision-study", "--split", "test"])


def test_all_policies_score_full_set_with_abstention_and_resume(tmp_path):
    class Abstain:
        def decide(self, obs): return Decision("abstain")
    gen = Generator()
    args = (questions(), {"q": pool()}, gen, GenerationConfig(), DecisionBudget(), Abstain(), tmp_path, "fp")
    summary = execute_rows(*args)
    assert summary["status"] == "complete"
    assert summary["conditions"]["fixed"]["exact_match"] == 100
    assert summary["conditions"]["kev"]["exact_match"] == 0
    assert summary["conditions"]["kev"]["questions"] == 1
    assert summary["conditions"]["kev"]["answer_rate"] == 0
    assert len(gen.calls) == 2
    assert execute_rows(*args) == summary
    assert len(gen.calls) == 2
    with pytest.raises(ValueError, match="frozen"):
        load_completed(tmp_path / "predictions.jsonl", "other", {"q"})


def test_error_saved_partial_then_retried_without_repeating_generation(tmp_path):
    class Fail:
        def decide(self, obs): raise RuntimeError("server offline")
    class Answer:
        def decide(self, obs): return Decision("answer")
    gen = Generator()
    args = (questions(), {"q": pool()}, gen, GenerationConfig(), DecisionBudget())
    with pytest.raises(RuntimeError, match="resume will retry"):
        execute_rows(*args, Fail(), tmp_path, "fp")
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["status"] == "partial" and summary["conditions"]["kev"]["errors"] == 1
    assert len(gen.calls) == 2
    summary = execute_rows(*args, Answer(), tmp_path, "fp")
    assert summary["status"] == "complete" and len(gen.calls) == 3


def test_config_mismatch_rejected_before_reusing_results(tmp_path):
    ensure_run_identity(tmp_path, "old", {"budget": asdict(DecisionBudget())})
    with pytest.raises(FingerprintMismatch):
        ensure_run_identity(tmp_path, "new", {"budget": asdict(DecisionBudget(max_k=8))})


def test_duplicate_complete_rows_are_rejected(tmp_path):
    row = {"fingerprint": "fp", "question_id": "q", "policy": "fixed", "status": "ok", "prediction": "York"}
    path = tmp_path / "predictions.jsonl"
    append_jsonl(path, row)
    append_jsonl(path, row)
    with pytest.raises(ValueError, match="duplicate"):
        load_completed(path, "fp", {"q"})


def test_process_lock_prevents_duplicate_jobs(tmp_path):
    with run_lock(tmp_path):
        with pytest.raises(RuntimeError, match="already owns"):
            with run_lock(tmp_path):
                pass
