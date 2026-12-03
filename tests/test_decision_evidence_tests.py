import json

import pytest

from triviaqa_rag import decision_evidence_tests as experiments
from triviaqa_rag.decision_evidence_audit import audit_call
from triviaqa_rag.decision_controller import ControllerError, Query
from triviaqa_rag.config import GenerationConfig
from test_decision_controller import Generator, pool
from test_decision_study import questions


def response(p):
    return {"answers": {"support": {"type": "noul", "noul": p}},
            "usage": {"input_tokens": 100, "output_tokens": 10}}


def client_with_values(values, monkeypatch):
    client = experiments.SupportClient("http://127.0.0.1:8011")
    calls = []
    iterator = iter(values)
    def request(path, payload):
        calls.append(payload)
        return response(next(iterator))
    monkeypatch.setattr(client, "_request", request)
    return client, calls


@pytest.mark.parametrize("p", [0, 0.5, 1, 0.1234])
def test_official_noul_probability_and_usage(p):
    assert experiments.validate_noul(response(p)) == (float(p), 100, 10)


@pytest.mark.parametrize("p", [True, float("nan"), float("inf"), -0.1, 1.01, "0.9"])
def test_invalid_noul_probability_never_becomes_a_decision(p):
    with pytest.raises(ControllerError):
        experiments.validate_noul(response(p))


def test_binary_api_uses_only_inference_fields(monkeypatch):
    client, sent = client_with_values([0.5], monkeypatch)
    call = client.ask("Where was Judi Dench born?", experiments.pack([pool()[0].chunk]))
    assert call["supported"] is True
    assert set(sent[0]["state"]) == {"question", "passages"}
    assert sent[0]["questions"]["support"]["type"] == "noul"
    assert "Answer" not in sent[0]["state"] and "Aliases" not in sent[0]["state"]


def test_binary_insufficiency_triggers_real_expansion_before_generation(monkeypatch):
    client, sent = client_with_values([0.1, 0.9], monkeypatch)
    generator = Generator()
    row = experiments.execute_arm("binary_sufficiency", Query("q", "Where was Judi Dench born?"),
                                  pool(), generator, GenerationConfig(), client)
    assert [len(p["state"]["passages"]) for p in sent] == [2, 5]
    assert row["expansions"] == 1 and row["status"] == "ok" and row["controller_calls"] == 2
    assert len(generator.calls) == row["generator_calls"] == 1


def test_binary_rejection_at_budget_abstains_without_generation(monkeypatch):
    client, sent = client_with_values([0.1, 0.1], monkeypatch)
    generator = Generator()
    row = experiments.execute_arm("binary_sufficiency", Query("q", "Question?"), pool(), generator, GenerationConfig(), client)
    assert row["status"] == "abstained" and row["prediction"] == ""
    assert generator.calls == [] and row["generator_calls"] == 0 and len(sent) == 2


@pytest.mark.parametrize("last, status", [(0.9, "ok"), (0.1, "abstained")])
def test_verifier_counts_rejected_candidate_work(monkeypatch, last, status):
    client, sent = client_with_values([0.1, last], monkeypatch)
    generator = Generator()
    row = experiments.execute_arm("candidate_verifier", Query("q", "Question?"), pool(), generator, GenerationConfig(), client)
    assert row["status"] == status and row["generator_calls"] == len(generator.calls) == 2
    assert row["generator_input_tokens"] == sum(s["input_tokens"] for s in row["candidate_steps"])
    assert row["generator_input_tokens"] > row["candidate_steps"][-1]["input_tokens"]
    assert [len(p["state"]["passages"]) for p in sent] == [2, 5]
    assert all(p["state"]["candidate_answer"] == "York" for p in sent)
    assert row["controller_input_tokens"] == 200


def test_reranker_reads_five_selects_two_and_preserves_original_relative_order(monkeypatch):
    client, sent = client_with_values([0.1, 0.8, 0.2, 0.9, 0.3], monkeypatch)
    generator = Generator()
    row = experiments.execute_arm("passage_rerank_top2", Query("q", "Question?"), pool(), generator, GenerationConfig(), client)
    assert len(sent) == row["controller_calls"] == row["chunks_inspected"] == 5
    assert all(len(p["state"]["passages"]) == 1 for p in sent)
    assert row["evidence_ids"] == ["doc1.txt#0", "doc3.txt#0"]
    assert row["chunks_used"] == 2 and len(generator.calls) == 1


def test_rerank_ties_reproduce_plain_top2_prompt(monkeypatch):
    client, _ = client_with_values([0.5] * 5, monkeypatch)
    generator = Generator()
    query = Query("q", "Question?")
    base = experiments.execute_arm("fixed_top2", query, pool(), generator, GenerationConfig(), client)
    rerank = experiments.execute_arm("passage_rerank_top2", query, pool(), generator, GenerationConfig(), client)
    assert rerank["prompt"] == base["prompt"] and rerank["evidence_ids"] == base["evidence_ids"]


def test_synthetic_labels_stay_outside_requests_and_resume(monkeypatch, tmp_path):
    client, sent = client_with_values([p for _ in range(6) for p in (0.9, 0.1)], monkeypatch)
    rows = experiments.execute_diagnostics(client, tmp_path, "fp")
    assert len(rows) == 12 and sum(r["correct"] for r in rows.values()) == 12
    assert all(set(p["state"]) == {"question", "passages"} for p in sent)
    assert all(p["state"]["passages"][0]["chunk_id"] == "passage#0" for p in sent)
    assert "expected_supported" not in json.dumps(sent)
    assert experiments.execute_diagnostics(client, tmp_path, "fp") == rows
    assert len(sent) == 12


def test_all_arms_resume_without_repeating_generation_or_model_calls(monkeypatch, tmp_path):
    client, sent = client_with_values([0.9] * 7, monkeypatch)
    generator = Generator()
    args = (questions(), {"q": pool()}, generator, GenerationConfig(), client, tmp_path, "fp")
    summary = experiments.execute_qa(*args)
    assert summary["status"] == "complete" and len(generator.calls) == 5 and len(sent) == 7
    assert set(summary["arms"]) == set(experiments.ARMS)
    assert experiments.execute_qa(*args) == summary
    assert len(generator.calls) == 5 and len(sent) == 7


def test_audit_rejects_an_evaluation_label_in_request(monkeypatch):
    client, _ = client_with_values([0.9], monkeypatch)
    passage = experiments.pack([pool()[0].chunk])[0]
    call = client.ask("Question?", [passage])
    audit_call(call, "Question?", {passage["chunk_id"]: passage}, False)
    call["payload"]["state"]["expected_supported"] = True
    with pytest.raises(ValueError, match="unexpected inference fields"):
        audit_call(call, "Question?", {passage["chunk_id"]: passage}, False)
