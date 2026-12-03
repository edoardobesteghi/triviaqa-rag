import json

import pytest

from scripts import audit_kev_development as auditor
from triviaqa_rag.config import GenerationConfig
from triviaqa_rag.decision_controller import Decision
from triviaqa_rag.decision_pipeline import DecisionBudget
from triviaqa_rag.decision_study import execute_rows
from triviaqa_rag.provenance import atomic_write_json, stable_hash
from test_decision_controller import Generator, pool
from test_decision_study import questions


def fixture_run(path, monkeypatch):
    evidence = [{"question_id": "q", "chunks": []}]
    protocol = {"development_only": True, "question_ids": ["q"],
                "budget": {"max_k": 5, "max_decisions": 2},
                "labels_sha256": stable_hash([q["Answer"] for q in questions()]),
                "evidence_sha256": stable_hash(evidence)}
    fp = stable_hash(protocol)
    atomic_write_json(path / "protocol.json", {**protocol, "fingerprint": fp})
    atomic_write_json(path / "evidence_pool.json", evidence)
    class Answer:
        def decide(self, obs): return Decision("answer")
    execute_rows(questions(), {"q": pool()}, Generator(), GenerationConfig(),
                 DecisionBudget(), Answer(), path, fp)
    monkeypatch.setattr(auditor, "load_split", lambda *args: questions())


def test_offline_audit_recomputes_metrics_and_hashes(tmp_path, monkeypatch):
    fixture_run(tmp_path, monkeypatch)
    result = auditor.audit(tmp_path)
    assert result["status"] == "verified" and result["rows"] == 3
    assert set(result["artifact_sha256"]) == {"protocol.json", "evidence_pool.json", "predictions.jsonl", "summary.json"}


def test_audit_rejects_modified_evidence(tmp_path, monkeypatch):
    fixture_run(tmp_path, monkeypatch)
    atomic_write_json(tmp_path / "evidence_pool.json", [])
    with pytest.raises(ValueError, match="evidence pool changed"):
        auditor.audit(tmp_path)
