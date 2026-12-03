"""Three predeclared development tests: fixed top-2 versus Kev option orders."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import importlib.metadata
import json
from pathlib import Path
import statistics
import sys

from .bm25 import ScoredChunk
from .config import GenerationConfig
from .data import load_split
from .decision_controller import ACTIONS, KevController, Query
from .decision_pipeline import DecisionBudget, run_policy
from .decision_study import run_lock
from .evidence import Chunk
from .metrics import aggregate_official, score_prediction
from .provenance import (append_jsonl, atomic_write_json, ensure_run_identity,
                         read_jsonl, sha256_file, stable_hash)


ARMS = ("fixed_top2", "kev")
FIXED_BUDGET = DecisionBudget(initial_k=2, max_k=2, increment=3, max_decisions=2)
KEV_BUDGET = DecisionBudget()


@dataclass(frozen=True)
class Trial:
    name: str
    option_order: tuple[str, ...]
    reverse_questions: bool
    arm_order: tuple[str, ...]


TRIALS = (
    Trial("test_1_original", ACTIONS, False, ARMS),
    Trial("test_2_retrieve_first", ("retrieve_more", "abstain", "answer"), True, tuple(reversed(ARMS))),
    Trial("test_3_abstain_first", ("abstain", "answer", "retrieve_more"), False, ARMS),
)


class OrderedKevController(KevController):
    def __init__(self, order: tuple[str, ...], base_url: str, timeout: float = 60.0):
        if len(order) != len(ACTIONS) or set(order) != set(ACTIONS):
            raise ValueError("option order must be a permutation of all three actions")
        super().__init__(base_url, timeout)
        self.order = order

    def payload(self, observation) -> dict:
        payload = super().payload(observation)
        criteria = payload["questions"]["action"]["criteria"]
        payload["questions"]["action"]["criteria"] = {
            action: criteria[action] for action in self.order if action in criteria
        }
        return payload


def load_rows(path: Path, fingerprint: str, ids: set[str]) -> dict:
    rows = {}
    trials = {t.name: t for t in TRIALS}
    for row in read_jsonl(path, repair_tail=True):
        if (row.get("fingerprint") != fingerprint or row.get("question_id") not in ids
                or row.get("trial") not in trials or row.get("arm") not in ARMS
                or row.get("status") not in {"ok", "abstained", "error"}
                or not isinstance(row.get("prediction"), str)):
            raise ValueError("saved ablation row violates the frozen run identity")
        expected = list(trials[row["trial"]].option_order) if row["arm"] == "kev" else None
        if row.get("option_order") != expected:
            raise ValueError("saved ablation row has another option order")
        key = (row["trial"], row["question_id"], row["arm"])
        if key in rows and rows[key]["status"] != "error":
            raise ValueError("duplicate completed trial/question/arm")
        rows[key] = row
    return rows


def summarize(questions: list[dict], rows: dict, fingerprint: str) -> dict:
    ids = [q["QuestionId"] for q in questions]
    tests = {}
    for trial in TRIALS:
        arms = {}
        for arm in ARMS:
            selected = [rows[trial.name, qid, arm] for qid in ids if (trial.name, qid, arm) in rows]
            valid = [r for r in selected if r["status"] != "error"]
            scores = aggregate_official(questions, {
                qid: rows.get((trial.name, qid, arm), {}).get("prediction", "") for qid in ids
            })
            costs = {}
            for name in ("seconds", "generation_seconds", "controller_seconds", "chunks_inspected",
                         "chunks_used", "generator_input_tokens", "controller_input_tokens", "expansions"):
                values = [r[name] for r in valid]
                costs[f"mean_{name}"] = statistics.mean(values) if values else None
            arms[arm] = {
                "exact_match": scores["exact_match"], "f1": scores["f1"],
                "completed": len(valid), "pending": len(ids) - len(selected),
                "errors": sum(r["status"] == "error" for r in selected),
                "abstentions": sum(r["status"] == "abstained" for r in valid),
                "answer_rate": sum(r["status"] == "ok" for r in valid) / len(ids),
                "retrieval_expansions": sum(r["expansions"] for r in valid), **costs,
            }
        tests[trial.name] = {"option_order": list(trial.option_order), "arms": arms,
                             "delta_kev_minus_fixed_top2": {
                                 metric: arms["kev"][metric] - arms["fixed_top2"][metric]
                                 for metric in ("exact_match", "f1")}}
    complete = all(t["arms"][arm]["completed"] == len(ids) for t in tests.values() for arm in ARMS)
    return {
        "status": "complete" if complete else "partial", "development_only": True,
        "unique_questions": len(ids), "tests": tests, "fingerprint": fingerprint,
        "mean_across_tests": {
            arm: {metric: statistics.mean(t["arms"][arm][metric] for t in tests.values())
                  for metric in ("exact_match", "f1")} for arm in ARMS
        },
        "interpretation": "Three option-order tests on the same 30 questions; not 90 independent questions, not training seeds or new held-out evidence. All questions including abstentions are scored. Partial metrics use empty predictions for unfinished rows.",
        "cost_note": "Independent generation for each trial/arm, no cross-arm result cache. Latencies exclude startup and frozen shared pool preparation. Counterbalanced traversal/order is diagnostic, not a throughput benchmark. Controller and generator tokenizers differ.",
    }


def execute_trials(questions, pools, generator, generation, run_dir: Path,
                   fingerprint: str, controller_factory) -> dict:
    path = run_dir / "predictions.jsonl"
    rows = load_rows(path, fingerprint, {q["QuestionId"] for q in questions})
    for trial in TRIALS:
        controller = controller_factory(trial.option_order)
        ordered = list(reversed(questions)) if trial.reverse_questions else questions
        print(json.dumps({"event": "test_started", "test": trial.name,
                          "option_order": trial.option_order, "arm_order": trial.arm_order}), flush=True)
        for index, question in enumerate(ordered, 1):
            qid = question["QuestionId"]
            query = Query(qid, question["QuestionText"])
            for arm in trial.arm_order:
                key = (trial.name, qid, arm)
                if key in rows and rows[key]["status"] != "error":
                    continue
                try:
                    result = run_policy(query, pools[qid], generator, generation,
                                        FIXED_BUDGET if arm == "fixed_top2" else KEV_BUDGET,
                                        None if arm == "fixed_top2" else controller)
                    for trace in result["traces"]:
                        if arm == "kev":
                            trace["request_option_order"] = [a for a in trial.option_order if a in trace["legal_actions"]]
                except Exception as exc:
                    result = {"status": "error", "prediction": "", "error": f"{type(exc).__name__}: {exc}"}
                em, f1 = score_prediction(question, result["prediction"])
                row = {"fingerprint": fingerprint, "trial": trial.name, "question_id": qid,
                       "arm": arm, "option_order": list(trial.option_order) if arm == "kev" else None,
                       **result, "exact_match": em, "f1": f1}
                append_jsonl(path, row)
                rows[key] = row
                atomic_write_json(run_dir / "summary.json", summarize(questions, rows, fingerprint))
                print(json.dumps({"test": trial.name, "question": index, "question_id": qid,
                                  "arm": arm, "status": row["status"], "em": em,
                                  "expansions": row.get("expansions")}), flush=True)
                if row["status"] == "error":
                    raise RuntimeError(f"trial row saved for retry: {row['error']}")
        print(json.dumps({"event": "test_complete", "test": trial.name,
                          "result": summarize(questions, rows, fingerprint)["tests"][trial.name]}), flush=True)
    return summarize(questions, rows, fingerprint)


def frozen_inputs(original_dir: Path, split_dir: Path):
    original = json.loads((original_dir / "protocol.json").read_text())
    fingerprint = original.pop("fingerprint")
    if stable_hash(original) != fingerprint or not original.get("development_only"):
        raise ValueError("invalid original development protocol")
    ids = original["question_ids"]
    if len(ids) != 30:
        raise ValueError("this ablation requires the original 30 questions")
    questions = load_split(split_dir, "validation")[:30]
    if ids != [q["QuestionId"] for q in questions] or stable_hash([q["Answer"] for q in questions]) != original["labels_sha256"]:
        raise ValueError("original development IDs or labels changed")
    pool = json.loads((original_dir / "evidence_pool.json").read_text())
    if stable_hash(pool) != original["evidence_sha256"] or [p["question_id"] for p in pool] != ids:
        raise ValueError("original evidence pool changed")
    names = {f.name for f in fields(Chunk)}
    pools = {}
    for item, question in zip(pool, questions, strict=True):
        if item["question"] != question["QuestionText"]:
            raise ValueError("question text changed")
        pools[item["question_id"]] = [
            ScoredChunk(Chunk(**{k: v for k, v in c["chunk"].items() if k in names}), c["score"])
            for c in item["chunks"]
        ]
    package = Path(__file__).parent
    for name, digest in original["implementation"].items():
        if sha256_file(package / name) != digest:
            raise ValueError(f"original inference implementation changed: {name}")
    return questions, pools, original, fingerprint


def run_ablation(*, original_dir: Path, split_dir: Path, run_dir: Path, runtime_dir: Path,
                 generator_factory, kev_url: str, timeout: float = 60.0) -> dict:
    questions, pools, original, old_fp = frozen_inputs(original_dir, split_dir)
    server = KevController(kev_url, timeout).metadata()
    if server != original["kev_server"]:
        raise ValueError("Kev server differs from the original pinned backend/model")
    for filename, original_key in (("model.json", "kev_model"), ("setup.json", "kev_source")):
        if json.loads((runtime_dir / filename).read_text()) != original[original_key]:
            raise ValueError(f"runtime {filename} differs from the original run")
    if sha256_file(runtime_dir / "environment.txt") != original["environment"]["kev_environment_sha256"]:
        raise ValueError("Kev dependency environment changed")
    generation = GenerationConfig(**original["generation"])
    with run_lock(run_dir):
        generator = generator_factory(generation)
        if generator.provenance() != original["generator"]:
            raise ValueError("generator differs from the original frozen local model/decoding")
        protocol = {
            "version": "kev-fixed-top2-three-tests-v1", "development_only": True,
            "question_ids": original["question_ids"], "trials": [asdict(t) for t in TRIALS],
            "fixed_budget": asdict(FIXED_BUDGET), "kev_budget": asdict(KEV_BUDGET),
            "original_fingerprint": old_fp, "original_protocol": original,
            "original_protocol_sha256": sha256_file(original_dir / "protocol.json"),
            "original_evidence_sha256": sha256_file(original_dir / "evidence_pool.json"),
            "implementation_sha256": sha256_file(Path(__file__)),
            "generator": generator.provenance(), "kev_server": server,
            "python": sys.version,
            "packages": {name: importlib.metadata.version(name) for name in ("mlx", "mlx-lm", "psutil")},
            "controller_timeout_seconds": timeout,
            "selection_note": "All three tests declared before inference; same 30 exposed questions; report every test without selecting a winner.",
        }
        fingerprint = stable_hash(protocol)
        ensure_run_identity(run_dir, fingerprint, protocol)
        atomic_write_json(run_dir / "protocol.json", {**protocol, "fingerprint": fingerprint})
        return execute_trials(questions, pools, generator, generation, run_dir, fingerprint,
                              lambda order: OrderedKevController(order, kev_url, timeout))


def audit_ablation(run_dir: Path, original_dir: Path, split_dir: Path) -> dict:
    questions, pools, original, old_fp = frozen_inputs(original_dir, split_dir)
    protocol = json.loads((run_dir / "protocol.json").read_text())
    fingerprint = protocol.pop("fingerprint")
    if stable_hash(protocol) != fingerprint or protocol["original_fingerprint"] != old_fp:
        raise ValueError("ablation fingerprint mismatch")
    if protocol["original_protocol_sha256"] != sha256_file(original_dir / "protocol.json") or protocol["original_evidence_sha256"] != sha256_file(original_dir / "evidence_pool.json"):
        raise ValueError("source files no longer match the ablation protocol")
    if stable_hash(protocol["trials"]) != stable_hash([asdict(t) for t in TRIALS]):
        raise ValueError("predeclared test orders changed")
    ids = original["question_ids"]
    rows = load_rows(run_dir / "predictions.jsonl", fingerprint, set(ids))
    if len(rows) != 180 or any(r["status"] == "error" for r in rows.values()):
        raise ValueError("all 180 trial/question/arm rows must complete")
    actual = summarize(questions, rows, fingerprint)
    if actual != json.loads((run_dir / "summary.json").read_text()) or actual["status"] != "complete":
        raise ValueError("stored summary differs from official full-denominator recomputation")
    transitions, changes = {}, []
    for trial in TRIALS:
        pair = {"both_correct": 0, "both_wrong": 0, "kev_only_correct": 0, "fixed_only_correct": 0,
                "same_two_chunk_answer_prompts": 0}
        for q in questions:
            qid = q["QuestionId"]
            f, k = rows[trial.name, qid, "fixed_top2"], rows[trial.name, qid, "kev"]
            for arm, row in (("fixed_top2", f), ("kev", k)):
                em, f1 = score_prediction(q, row["prediction"])
                if (em, f1) != (row["exact_match"], row["f1"]):
                    raise ValueError("per-question official score mismatch")
                cap = 2 if arm == "fixed_top2" else 5
                if row["chunks_inspected"] > cap or len(row["traces"]) > 2:
                    raise ValueError("budget exceeded")
                if len(row["evidence_ids"]) != len(set(row["evidence_ids"])):
                    raise ValueError("duplicate evidence")
                if row["status"] == "abstained" and (row["prediction"] or row["generator_input_tokens"]):
                    raise ValueError("abstention generated an answer")
                for trace in row["traces"]:
                    if arm == "kev":
                        legal = trace["legal_actions"]
                        if trace["action"] not in legal or trace["request_option_order"] != [a for a in trial.option_order if a in legal]:
                            raise ValueError("illegal action or wrong applied option order")
                        if set(trace["state"]) != {"question", "evidence", "action_history", "remaining_chunks", "remaining_decisions"}:
                            raise ValueError("unexpected controller state fields")
            if f["exact_match"] and k["exact_match"]: pair["both_correct"] += 1
            elif f["exact_match"]: pair["fixed_only_correct"] += 1
            elif k["exact_match"]: pair["kev_only_correct"] += 1
            else: pair["both_wrong"] += 1
            if k["status"] == "ok" and k["expansions"] == 0:
                if f["prompt"] != k["prompt"]:
                    raise ValueError("same two-chunk evidence produced different rendered prompts")
                pair["same_two_chunk_answer_prompts"] += 1
        transitions[trial.name] = pair
    for qid in ids:
        fixed = [rows[t.name, qid, "fixed_top2"]["prediction"] for t in TRIALS]
        kev = [rows[t.name, qid, "kev"] for t in TRIALS]
        decisions = [[step["action"] for step in row["traces"]] for row in kev]
        if len(set(fixed)) > 1 or len({tuple(d) for d in decisions}) > 1 or len({r["prediction"] for r in kev}) > 1:
            changes.append({"question_id": qid, "fixed_predictions": fixed,
                            "kev_predictions": [r["prediction"] for r in kev], "kev_action_sequences": decisions})
    old_rows = {r["question_id"]: r for r in read_jsonl(original_dir / "predictions.jsonl") if r["policy"] == "kev"}
    replication_changed = [qid for qid in ids if (
        rows[TRIALS[0].name, qid, "kev"]["prediction"] != old_rows[qid]["prediction"] or
        [t["action"] for t in rows[TRIALS[0].name, qid, "kev"]["traces"]] != [t["action"] for t in old_rows[qid]["traces"]]
    )]
    result = {
        "status": "verified", "rows": 180, "unique_questions": 30, "tests": 3,
        "official_scores_recomputed": True, "protocol_and_source_verified": True,
        "paired_transitions": transitions, "across_test_changes": changes,
        "fixed_changed_questions": sum(len(set(c["fixed_predictions"])) > 1 for c in changes),
        "kev_action_changed_questions": sum(len({tuple(x) for x in c["kev_action_sequences"]}) > 1 for c in changes),
        "kev_prediction_changed_questions": sum(len(set(c["kev_predictions"])) > 1 for c in changes),
        "original_kev_replication_changed_ids": replication_changed,
        "artifact_sha256": {name: sha256_file(run_dir / name) for name in ("protocol.json", "predictions.jsonl", "summary.json")},
        "limitations": "30 repeated development questions, not independent test samples. Option order and traversal/order vary; no best-permutation selection or generalization claim.",
    }
    atomic_write_json(run_dir / "analysis.json", result)
    return result
