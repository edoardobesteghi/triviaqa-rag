from dataclasses import asdict, replace
import json

import pytest

from triviaqa_rag import decision_ablation as ablation
from triviaqa_rag.config import GenerationConfig
from triviaqa_rag.decision_controller import Decision
from triviaqa_rag.provenance import append_jsonl, atomic_write_json, sha256_file, stable_hash
from test_decision_controller import Generator, observation, pool
from test_decision_study import questions


@pytest.mark.parametrize("trial", ablation.TRIALS)
def test_exact_request_order_and_legal_action_filter(trial):
    controller = ablation.OrderedKevController(trial.option_order, "http://127.0.0.1:8010")
    obs = observation()
    criteria = controller.payload(obs)["questions"]["action"]["criteria"]
    assert tuple(criteria) == trial.option_order
    exhausted = controller.payload(replace(obs, remaining_chunks=0))["questions"]["action"]["criteria"]
    assert tuple(exhausted) == tuple(a for a in trial.option_order if a != "retrieve_more")


def test_three_tests_balance_each_option_position():
    assert len(ablation.TRIALS) == 3
    for position in range(3):
        assert {t.option_order[position] for t in ablation.TRIALS} == {"answer", "retrieve_more", "abstain"}


def test_top2_matched_prompts_independent_generation_and_resume(tmp_path):
    calls = []
    class Answer:
        def decide(self, obs):
            calls.append(obs)
            assert "SecretGoldAlias" not in json.dumps(obs.to_state())
            return Decision("answer")
    qs = questions()
    qs[0]["Answer"]["Aliases"].append("SecretGoldAlias")
    generator = Generator()
    args = (qs, {"q": pool()}, generator, GenerationConfig(), tmp_path, "fingerprint", lambda order: Answer())
    summary = ablation.execute_trials(*args)
    assert summary["status"] == "complete" and len(generator.calls) == 6 and len(calls) == 3
    saved = ablation.load_rows(tmp_path / "predictions.jsonl", "fingerprint", {"q"})
    assert len(saved) == 6
    for trial in ablation.TRIALS:
        fixed, kev = saved[trial.name, "q", "fixed_top2"], saved[trial.name, "q", "kev"]
        assert fixed["chunks_inspected"] == 2
        assert fixed["prompt"] == kev["prompt"]
        assert kev["traces"][0]["request_option_order"] == list(trial.option_order)
    assert ablation.execute_trials(*args) == summary
    assert len(generator.calls) == 6 and len(calls) == 3
    with pytest.raises(ValueError, match="identity"):
        ablation.load_rows(tmp_path / "predictions.jsonl", "changed", {"q"})


def test_abstention_keeps_all_questions_in_every_test(tmp_path):
    class Abstain:
        def decide(self, obs): return Decision("abstain")
    generator = Generator()
    summary = ablation.execute_trials(questions(), {"q": pool()}, generator, GenerationConfig(),
                                     tmp_path, "fp", lambda order: Abstain())
    assert len(generator.calls) == 3
    for test in summary["tests"].values():
        assert test["arms"]["fixed_top2"]["exact_match"] == 100
        assert test["arms"]["kev"]["exact_match"] == 0
        assert test["arms"]["kev"]["abstentions"] == 1
        assert test["arms"]["kev"]["answer_rate"] == 0


def test_error_row_retried_without_repeating_completed_baseline(tmp_path):
    class Fail:
        def decide(self, obs): raise RuntimeError("offline")
    class Answer:
        def decide(self, obs): return Decision("answer")
    generator = Generator()
    args = (questions(), {"q": pool()}, generator, GenerationConfig(), tmp_path, "fp")
    with pytest.raises(RuntimeError, match="saved for retry"):
        ablation.execute_trials(*args, lambda order: Fail())
    assert len(generator.calls) == 1
    summary = ablation.execute_trials(*args, lambda order: Answer())
    assert summary["status"] == "complete" and len(generator.calls) == 6


def test_duplicate_trial_key_rejected(tmp_path):
    path = tmp_path / "predictions.jsonl"
    row = {"fingerprint": "fp", "question_id": "q", "trial": ablation.TRIALS[0].name,
           "arm": "fixed_top2", "option_order": None, "prediction": "York", "status": "ok"}
    append_jsonl(path, row)
    append_jsonl(path, row)
    with pytest.raises(ValueError, match="duplicate"):
        ablation.load_rows(path, "fp", {"q"})


def test_offline_audit_checks_180_rows_and_flags_order_tampering(tmp_path, monkeypatch):
    original_dir = tmp_path / "original"
    output = tmp_path / "ablation"
    qs = []
    for i in range(30):
        q = questions()[0]
        q["QuestionId"] = f"q{i}"
        qs.append(q)
    ids = [q["QuestionId"] for q in qs]
    original = {"question_ids": ids}
    atomic_write_json(original_dir / "protocol.json", {"source": "fixture"})
    atomic_write_json(original_dir / "evidence_pool.json", [])
    for qid in ids:
        append_jsonl(original_dir / "predictions.jsonl", {
            "question_id": qid, "policy": "kev", "prediction": "York", "traces": [{"action": "answer"}]})
    protocol = {"original_fingerprint": "original-fp",
                "original_protocol_sha256": sha256_file(original_dir / "protocol.json"),
                "original_evidence_sha256": sha256_file(original_dir / "evidence_pool.json"),
                "trials": [asdict(t) for t in ablation.TRIALS]}
    fp = stable_hash(protocol)
    atomic_write_json(output / "protocol.json", {**protocol, "fingerprint": fp})
    class Answer:
        def decide(self, obs): return Decision("answer")
    ablation.execute_trials(qs, {qid: pool() for qid in ids}, Generator(), GenerationConfig(), output, fp,
                            lambda order: Answer())
    monkeypatch.setattr(ablation, "frozen_inputs", lambda *args: (qs, {}, original, "original-fp"))
    result = ablation.audit_ablation(output, original_dir, tmp_path)
    assert result["rows"] == 180 and result["fixed_changed_questions"] == 0
    assert result["original_kev_replication_changed_ids"] == []
    path = output / "predictions.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    next(r for r in rows if r["arm"] == "kev")["traces"][0]["request_option_order"] = ["abstain"]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="wrong applied option order"):
        ablation.audit_ablation(output, original_dir, tmp_path)
