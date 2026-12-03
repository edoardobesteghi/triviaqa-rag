"""Offline artifact and metric audit for the three semantic Kev experiments."""
from __future__ import annotations

import json
from pathlib import Path

from .decision_ablation import frozen_inputs
from .decision_evidence_tests import (
    ARMS, DIAGNOSTICS, SUPPORT_CRITERIA, SUPPORT_INSTRUCTIONS, THRESHOLD,
    VERIFY_CRITERIA, VERIFY_INSTRUCTIONS, load_rows, summarize, validate_noul,
)
from .metrics import score_prediction
from .provenance import atomic_write_json, read_jsonl, sha256_file, stable_hash


def audit_call(call, question: str, known: dict, candidate_allowed: bool) -> None:
    p, inputs, outputs = validate_noul(call["response"])
    if (p, p >= THRESHOLD, inputs, outputs) != (
        call["p_supported"], call["supported"], call["input_tokens"], call["output_tokens"]
    ):
        raise ValueError("recorded support probability/decision differs from raw response")
    state = call["payload"]["state"]
    keys = {"question", "passages", "candidate_answer"} if candidate_allowed else {"question", "passages"}
    if set(state) != keys or state["question"] != question:
        raise ValueError("unexpected inference fields or question mismatch")
    for passage in state["passages"]:
        if set(passage) != {"chunk_id", "title", "text"} or known.get(passage["chunk_id"]) != passage:
            raise ValueError("passage does not match the frozen evidence")
    expected = {"type": "noul", "instructions": VERIFY_INSTRUCTIONS if candidate_allowed else SUPPORT_INSTRUCTIONS,
                "criteria": VERIFY_CRITERIA if candidate_allowed else SUPPORT_CRITERIA}
    if call["payload"].get("questions") != {"support": expected}:
        raise ValueError("support instructions/schema differ from the predeclared test")


def audit_study(run_dir: Path, original_dir: Path, top2_dir: Path, split_dir: Path) -> dict:
    questions, pools, old, old_fp = frozen_inputs(original_dir, split_dir)
    protocol = json.loads((run_dir / "protocol.json").read_text())
    fp = protocol.pop("fingerprint")
    if stable_hash(protocol) != fp or protocol["original_fingerprint"] != old_fp:
        raise ValueError("semantic experiment protocol fingerprint mismatch")
    if protocol["original_protocol_sha256"] != sha256_file(original_dir / "protocol.json") or protocol["original_evidence_sha256"] != sha256_file(original_dir / "evidence_pool.json"):
        raise ValueError("source protocol/evidence changed")
    if protocol["threshold"] != THRESHOLD or protocol["arms"] != list(ARMS) or protocol["synthetic_diagnostics"] != list(DIAGNOSTICS):
        raise ValueError("predeclared methods/threshold/diagnostics changed")
    ids = old["question_ids"]
    rows = load_rows(run_dir / "predictions.jsonl", fp, set(ids))
    if len(rows) != 150 or any(r["status"] == "error" for r in rows.values()):
        raise ValueError("all 150 QA rows must complete")
    if summarize(questions, rows, fp) != json.loads((run_dir / "summary.json").read_text()):
        raise ValueError("official summary recomputation mismatch")
    paired, cases = {}, []
    for arm in ARMS[2:]:
        paired[arm] = {control: {"gained_correct": 0, "lost_correct": 0,
                                "abstained_on_control_correct": 0, "abstained_on_control_wrong": 0}
                       for control in ARMS[:2]}
    for question in questions:
        qid = question["QuestionId"]
        pool = pools[qid]
        known = {item.chunk.chunk_id: {"chunk_id": item.chunk.chunk_id, "title": item.chunk.title,
                                     "text": item.chunk.text} for item in pool}
        for arm in ARMS:
            row = rows[qid, arm]
            if score_prediction(question, row["prediction"]) != (row["exact_match"], row["f1"]):
                raise ValueError("per-question official score mismatch")
            if row["chunks_inspected"] > 5 or row["generator_calls"] > 2 or row["expansions"] > 1:
                raise ValueError("per-question compute budget exceeded")
            if len(row["evidence_ids"]) != len(set(row["evidence_ids"])) or not set(row["evidence_ids"]) <= set(known):
                raise ValueError("invalid/duplicate final evidence IDs")
            calls = row["noul_calls"]
            if row["controller_calls"] != len(calls) or row["controller_input_tokens"] != sum(c["input_tokens"] for c in calls):
                raise ValueError("controller cost count mismatch")
            for call in calls:
                audit_call(call, question["QuestionText"], known, arm == "candidate_verifier")
            if row["status"] == "abstained" and row["prediction"]:
                raise ValueError("abstention has a nonempty final answer")
            if arm in ARMS[:2]:
                expected = list(known)[:2 if arm == "fixed_top2" else 5]
                if calls or row["generator_calls"] != 1 or row["evidence_ids"] != expected:
                    raise ValueError("fixed baseline changed")
            elif arm == "binary_sufficiency":
                if not 1 <= len(calls) <= 2 or len(row["traces"]) != len(calls):
                    raise ValueError("binary sufficiency call budget mismatch")
                for index, (trace, call) in enumerate(zip(row["traces"], calls, strict=True)):
                    call_ids = [p["chunk_id"] for p in call["payload"]["state"]["passages"]]
                    if call_ids != list(known)[:2 if index == 0 else 5] or call_ids != trace["selected_ids"]:
                        raise ValueError("binary sufficiency used unexpected passages")
                    expected = "answer" if call["supported"] else ("retrieve_more" if index == 0 else "abstain")
                    if trace["action"] != expected:
                        raise ValueError("binary decision does not follow the fixed threshold")
                if (row["status"] == "ok") != calls[-1]["supported"]:
                    raise ValueError("binary terminal result mismatch")
                if row["generator_calls"] != int(row["status"] == "ok"):
                    raise ValueError("binary abstention generated an answer")
            elif arm == "candidate_verifier":
                steps = row["candidate_steps"]
                if len(steps) != len(calls) or len(steps) != row["generator_calls"] or not 1 <= len(steps) <= 2:
                    raise ValueError("candidate generation/verification counts mismatch")
                if row["generator_input_tokens"] != sum(s["input_tokens"] for s in steps):
                    raise ValueError("rejected candidate input tokens were omitted")
                for index, (step, call) in enumerate(zip(steps, calls, strict=True)):
                    if step["candidate"] != call["payload"]["state"]["candidate_answer"] or step["evidence_ids"] != list(known)[:2 if index == 0 else 5]:
                        raise ValueError("verifier candidate or evidence mismatch")
                    if [p["chunk_id"] for p in call["payload"]["state"]["passages"]] != step["evidence_ids"]:
                        raise ValueError("verifier request differs from candidate generation evidence")
                if (row["status"] == "ok") != calls[-1]["supported"]:
                    raise ValueError("verifier terminal result mismatch")
            else:
                rankings = row["passage_support_ranking"]
                if len(calls) != len(pool) or len(rankings) != len(pool):
                    raise ValueError("reranker did not read each frozen passage")
                for index, (item, call) in enumerate(zip(rankings, calls, strict=True)):
                    if item != {"original_rank": index, "chunk_id": pool[index].chunk.chunk_id, "p_supported": call["p_supported"]}:
                        raise ValueError("reranker score/rank mismatch")
                    if [p["chunk_id"] for p in call["payload"]["state"]["passages"]] != [pool[index].chunk.chunk_id]:
                        raise ValueError("reranker scored passages jointly")
                best = sorted(range(len(pool)), key=lambda i: (-rankings[i]["p_supported"], i))[:2]
                if row["evidence_ids"] != [pool[i].chunk.chunk_id for i in sorted(best)] or row["generator_calls"] != 1:
                    raise ValueError("reranker did not follow deterministic top-2 selection")
            if arm in ARMS[2:]:
                for control in ARMS[:2]:
                    base = rows[qid, control]
                    pair = paired[arm][control]
                    pair["gained_correct"] += int(row["exact_match"] > base["exact_match"])
                    pair["lost_correct"] += int(row["exact_match"] < base["exact_match"])
                    if row["status"] == "abstained":
                        pair["abstained_on_control_correct" if base["exact_match"] else "abstained_on_control_wrong"] += 1
                if row["exact_match"] != rows[qid, "fixed_top5"]["exact_match"]:
                    cases.append({"question_id": qid, "question": question["QuestionText"], "arm": arm,
                                  "dataset_gold": question["Answer"]["Value"], "prediction": row["prediction"],
                                  "fixed_top5_prediction": rows[qid, "fixed_top5"]["prediction"],
                                  "em": row["exact_match"], "fixed_top5_em": rows[qid, "fixed_top5"]["exact_match"]})
    diagnostics = read_jsonl(run_dir / "diagnostics.jsonl")
    if len(diagnostics) != 12 or len({r["id"] for r in diagnostics}) != 12:
        raise ValueError("exactly 12 unique synthetic diagnostic records required")
    expected_diagnostics = {d["id"]: d for d in DIAGNOSTICS}
    for row in diagnostics:
        expected = expected_diagnostics[row["id"]]
        if row["fingerprint"] != fp or any(row[k] != v for k, v in expected.items()):
            raise ValueError("synthetic diagnostic changed")
        known = {"passage#0": {"chunk_id": "passage#0", "title": "", "text": expected["passage"]}}
        audit_call(row["call"], expected["question"], known, False)
        if row["correct"] != (row["call"]["supported"] == expected["expected_supported"]):
            raise ValueError("synthetic diagnostic accuracy mismatch")
    old5 = {r["question_id"]: r for r in read_jsonl(original_dir / "predictions.jsonl") if r["policy"] == "fixed"}
    old2 = {r["question_id"]: r for r in read_jsonl(top2_dir / "predictions.jsonl") if r["trial"] == "test_1_original" and r["arm"] == "fixed_top2"}
    replication = {arm: [qid for qid in ids if rows[qid, arm]["prediction"] != previous[qid]["prediction"] or rows[qid, arm]["prompt"] != previous[qid]["prompt"]]
                   for arm, previous in (("fixed_top2", old2), ("fixed_top5", old5))}
    confusion = {name: sum(row["expected_supported"] == expected and row["call"]["supported"] == actual for row in diagnostics)
                 for name, expected, actual in (("true_positive", True, True), ("true_negative", False, False),
                                                ("false_positive", False, True), ("false_negative", True, False))}
    result = {"status": "verified", "qa_rows": 150, "synthetic_records": 12, "unique_qa_questions": 30,
              "official_metrics_recomputed": True, "inference_payloads_verified": True, "budgets_and_selection_verified": True,
              "paired_vs_controls": paired, "cases_vs_fixed_top5": cases, "control_replication_changed_ids": replication,
              "synthetic_diagnostic": {"correct": sum(r["correct"] for r in diagnostics), "total": 12, "confusion": confusion,
                                       "note": "Hand-authored fictional support/missing-fact checks, not TriviaQA test accuracy."},
              "artifact_sha256": {name: sha256_file(run_dir / name) for name in ("protocol.json", "predictions.jsonl", "diagnostics.jsonl", "summary.json")},
              "limitations": "Small already exposed development set; multiple predeclared explorations, no independent confirmation or calibrated RAG probability claim."}
    atomic_write_json(run_dir / "analysis.json", result)
    return result
