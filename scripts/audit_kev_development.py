"""Recompute official scores and audit a frozen Kev development run without a GPU."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from triviaqa_rag.config import SPLIT_DIR
from triviaqa_rag.data import load_split
from triviaqa_rag.decision_study import POLICIES, load_completed
from triviaqa_rag.metrics import aggregate_official
from triviaqa_rag.provenance import atomic_write_json, sha256_file, stable_hash


def audit(run_dir: Path) -> dict:
    protocol = json.loads((run_dir / "protocol.json").read_text())
    fingerprint = protocol.pop("fingerprint")
    if stable_hash(protocol) != fingerprint or not protocol.get("development_only"):
        raise ValueError("invalid development protocol fingerprint")
    ids = protocol["question_ids"]
    if not 1 <= len(ids) <= 100:
        raise ValueError("development subset must stay within exposed validation[0:100]")
    questions = load_split(SPLIT_DIR, "validation")[:len(ids)]
    if [q["QuestionId"] for q in questions] != ids:
        raise ValueError("question IDs differ from the frozen selection")
    if stable_hash([q["Answer"] for q in questions]) != protocol["labels_sha256"]:
        raise ValueError("labels changed since the experiment")
    pool = json.loads((run_dir / "evidence_pool.json").read_text())
    if stable_hash(pool) != protocol["evidence_sha256"]:
        raise ValueError("evidence pool changed since the experiment")
    rows = load_completed(run_dir / "predictions.jsonl", fingerprint, set(ids))
    if len(rows) != len(ids) * len(POLICIES) or any(r["status"] == "error" for r in rows.values()):
        raise ValueError("experiment is incomplete")
    summary = json.loads((run_dir / "summary.json").read_text())
    if summary["status"] != "complete" or summary["fingerprint"] != fingerprint:
        raise ValueError("summary is incomplete or belongs to another experiment")
    for policy in POLICIES:
        scores = aggregate_official(questions, {qid: rows[qid, policy]["prediction"] for qid in ids})
        for metric in ("exact_match", "f1"):
            if abs(scores[metric] - summary["conditions"][policy][metric]) > 1e-10:
                raise ValueError(f"official {metric} mismatch: {policy}")
    for row in rows.values():
        if row["chunks_inspected"] > protocol["budget"]["max_k"] or len(row["traces"]) > protocol["budget"]["max_decisions"]:
            raise ValueError("decision budget exceeded")
        if len(row["evidence_ids"]) != len(set(row["evidence_ids"])):
            raise ValueError("duplicate evidence")
        if row["status"] == "abstained" and (row["prediction"] or row["generator_input_tokens"]):
            raise ValueError("abstention called the generator or returned a prediction")
        for trace in row["traces"]:
            if "legal_actions" in trace and trace["action"] not in trace["legal_actions"]:
                raise ValueError("illegal controller action")
            if "state" in trace and set(trace["state"]) != {
                "question", "evidence", "action_history", "remaining_chunks", "remaining_decisions"
            }:
                raise ValueError("unexpected inference state fields")
    transitions, cases = Counter(), []
    for question in questions:
        qid = question["QuestionId"]
        fixed, kev = rows[qid, "fixed"], rows[qid, "kev"]
        transitions[f"fixed_{int(fixed['exact_match'])}_kev_{int(kev['exact_match'])}"] += 1
        if fixed["exact_match"] != kev["exact_match"] or kev["status"] == "abstained":
            cases.append({"question_id": qid, "question": question["QuestionText"],
                          "gold": question["Answer"]["Value"], "fixed": fixed["prediction"],
                          "kev": kev["prediction"], "kev_status": kev["status"],
                          "fixed_em": fixed["exact_match"], "kev_em": kev["exact_match"]})
    result = {
        "status": "verified", "questions": len(ids), "rows": len(rows),
        "official_scores_recomputed": True, "fingerprint_verified": True,
        "controller_state_schema_verified": True, "budget_and_ids_verified": True,
        "transitions": dict(transitions), "cases": cases,
        "kev_actions": dict(Counter(t["action"] for r in rows.values() if r["policy"] == "kev" for t in r["traces"])),
        "artifact_sha256": {name: sha256_file(run_dir / name) for name in (
            "protocol.json", "evidence_pool.json", "predictions.jsonl", "summary.json")},
        "scope_note": "Offline artifact/metric checks; not a fresh inference replication or proof of calibrated sufficiency.",
    }
    atomic_write_json(run_dir / "analysis.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "results/kev-development-2026-11-11")
    result = audit(parser.parse_args().run_dir)
    print(json.dumps({key: result[key] for key in ("status", "questions", "rows", "transitions", "kev_actions")}, indent=2))
