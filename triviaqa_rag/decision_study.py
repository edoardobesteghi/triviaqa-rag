"""Resumable development-only comparison of fixed, rule and real Kev RAG."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import importlib.metadata
import json
from pathlib import Path
import platform
import statistics
import sys
import time

from .bm25 import BM25Index
from .config import CONCISE_PROMPT_VERSION, ChunkConfig, GenerationConfig
from .data import load_evidence, load_split
from .decision_controller import CONTROLLER_VERSION, KevController, Query, RuleController
from .decision_pipeline import DecisionBudget, run_policy
from .evidence import chunk_documents
from .metrics import aggregate_official, score_prediction
from .provenance import (append_jsonl, atomic_write_json, ensure_run_identity,
                         read_jsonl, sha256_file, stable_hash)


POLICIES = ("fixed", "rule", "kev")


@contextmanager
def run_lock(run_dir: Path):
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another process already owns this Kev run") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def load_completed(path: Path, fingerprint: str, ids: set[str]) -> dict[tuple[str, str], dict]:
    rows = {}
    for row in read_jsonl(path, repair_tail=True):
        if (row.get("fingerprint") != fingerprint or row.get("question_id") not in ids
                or row.get("policy") not in POLICIES or row.get("status") not in {"ok", "abstained", "error"}
                or not isinstance(row.get("prediction"), str)):
            raise ValueError("saved decision row does not match the frozen experiment")
        key = (row["question_id"], row["policy"])
        if key in rows and rows[key]["status"] != "error":
            raise ValueError("duplicate completed question/policy row")
        rows[key] = row
    return rows


def summarize(questions: list[dict], rows: dict, fingerprint: str) -> dict:
    ids = [q["QuestionId"] for q in questions]
    metrics = {}
    for policy in POLICIES:
        found = [rows[qid, policy] for qid in ids if (qid, policy) in rows]
        predictions = {qid: rows.get((qid, policy), {}).get("prediction", "") for qid in ids}
        scores = aggregate_official(questions, predictions)
        valid = [r for r in found if r["status"] != "error"]
        costs = {}
        for name in ("seconds", "controller_seconds", "generation_seconds", "chunks_inspected",
                     "chunks_used", "expansions", "generator_input_tokens", "generator_output_tokens",
                     "controller_input_tokens"):
            values = [r[name] for r in valid]
            costs[f"mean_{name}"] = statistics.mean(values) if values else None
            costs[f"total_{name}"] = sum(values)
        metrics[policy] = {
            "exact_match": scores["exact_match"], "f1": scores["f1"],
            "questions": len(ids), "completed": len(valid),
            "errors": sum(r["status"] == "error" for r in found),
            "pending": len(ids) - len(found),
            "answer_rate": sum(r["status"] == "ok" for r in valid) / len(ids),
            "abstentions": sum(r["status"] == "abstained" for r in valid), **costs,
        }
    complete = all(m["completed"] == len(ids) for m in metrics.values())
    return {
        "status": "complete" if complete else "partial", "development_only": True,
        "fingerprint": fingerprint, "conditions": metrics,
        "denominator_note": "All frozen questions, including empty abstentions/errors/pending; partial metrics are provisional.",
        "cost_note": "One common BM25 ranking per question. Expansions reveal more pre-ranked chunks; they do not save ranking compute. Latencies include local HTTP and generation, exclude startup and common preparation; no cross-policy generation cache.",
        "memory_note": "Generator process RSS/MLX peak is per-process cumulative; separate server memory is in runtime_observation.json, not total machine peak.",
        "limitations": ["30-question development comparison by default, not a held-out test or significance claim",
                        "One deterministic local generator, not the Qwen3 QLoRA comparison",
                        "No RAG-domain calibration or controller fine-tuning",
                        "Fixed policy order; latency is descriptive and not a controlled throughput benchmark"],
    }


def execute_rows(questions, pools, generator, generation, budget, controller, run_dir, fingerprint):
    path = run_dir / "predictions.jsonl"
    rows = load_completed(path, fingerprint, {q["QuestionId"] for q in questions})
    controllers = {"fixed": None, "rule": RuleController(), "kev": controller}
    for number, question in enumerate(questions, 1):
        query = Query(question["QuestionId"], question["QuestionText"])
        for policy in POLICIES:
            key = (query.question_id, policy)
            if key in rows and rows[key]["status"] != "error":
                continue
            try:
                result = run_policy(query, pools[query.question_id], generator, generation,
                                    budget, controllers[policy])
            except Exception as exc:
                result = {"prediction": "", "status": "error", "error": f"{type(exc).__name__}: {exc}"}
            em, f1 = score_prediction(question, result["prediction"])
            row = {"fingerprint": fingerprint, "question_id": query.question_id, "policy": policy,
                   **result, "exact_match": em, "f1": f1}
            append_jsonl(path, row)
            rows[key] = row
            atomic_write_json(run_dir / "summary.json", summarize(questions, rows, fingerprint))
            print(json.dumps({"question": number, "total": len(questions), "policy": policy,
                              "status": row["status"], "prediction": row["prediction"],
                              "chunks": row.get("chunks_used"), "em": em}), flush=True)
            if result["status"] == "error":
                raise RuntimeError(f"{policy} failed; row saved, resume will retry: {result['error']}")
    return summarize(questions, rows, fingerprint)


def run_development(*, split_dir: Path, evidence_dir: Path, model_path: Path,
                    runtime_dir: Path, run_dir: Path, limit: int, budget: DecisionBudget,
                    generation: GenerationConfig, kev_url: str, timeout: float,
                    generator_factory) -> dict:
    if not 1 <= limit <= 100:
        raise ValueError("Kev development uses the previously exposed validation[0:100] only")
    budget.validate()
    questions = load_split(split_dir, "validation")[:limit]
    if len(questions) != limit or len({q["QuestionId"] for q in questions}) != limit:
        raise ValueError("validation subset is incomplete or has duplicate IDs")
    controller = KevController(kev_url, timeout)
    server = controller.metadata()
    model_pin = json.loads((runtime_dir / "model.json").read_text())
    source_pin = json.loads((runtime_dir / "setup.json").read_text())
    expected_run = f"{model_pin['model']}@{model_pin['revision']}"
    if server.get("run") != expected_run or server.get("backend") != "mlx" or server.get("truncate_states") is not False:
        raise ValueError("Kev server must match the pinned local MLX model with no state truncation")
    pools, pool_manifest = {}, []
    chunk_config = ChunkConfig()
    for q in questions:
        # Copy only inference fields, never pass a full QA row into retrieval/decisions.
        refs = {"EntityPages": q["EntityPages"], "SearchResults": q.get("SearchResults", [])}
        documents, missing = load_evidence(evidence_dir, refs)
        if missing:
            raise ValueError(f"missing development evidence for {q['QuestionId']}: {missing}")
        ranked = BM25Index(chunk_documents(documents, chunk_config)).search(q["QuestionText"], budget.max_k)
        pools[q["QuestionId"]] = ranked
        pool_manifest.append({"question_id": q["QuestionId"], "question": q["QuestionText"],
                              "chunks": [{"chunk": v.chunk.provenance(), "score": v.score} for v in ranked]})
    with run_lock(run_dir):
        generator = generator_factory()
        package = Path(__file__).parent
        source_names = ("decision_controller.py", "decision_pipeline.py", "decision_study.py",
                        "config.py", "prompts.py", "bm25.py", "evidence.py", "generator.py", "metrics.py")
        protocol = {
            "version": "kev-development-v1", "development_only": True,
            "selection": f"validation[0:{limit}], previously exposed; no outcome-based filtering",
            "question_ids": [q["QuestionId"] for q in questions], "policies": list(POLICIES),
            "budget": asdict(budget), "chunk": asdict(chunk_config),
            "generation": asdict(generation), "prompt_version": CONCISE_PROMPT_VERSION,
            "generator": generator.provenance(), "evidence_sha256": stable_hash(pool_manifest),
            "labels_sha256": stable_hash([q["Answer"] for q in questions]),
            "kev_model": model_pin, "kev_source": source_pin, "kev_server": server,
            "controller_version": CONTROLLER_VERSION, "controller_timeout": timeout,
            "rule": {"minimum_shared_terms": 2, "coverage_threshold": 0.6, "tuned": False},
            "implementation": {name: sha256_file(package / name) for name in source_names},
            "scorer_sha256": sha256_file(package / "vendor/triviaqa/evaluation/triviaqa_evaluation.py"),
            "environment": {"python": sys.version, "platform": platform.platform(),
                            "packages": {name: importlib.metadata.version(name) for name in ("mlx", "mlx-lm", "psutil")},
                            "kev_environment_sha256": sha256_file(runtime_dir / "environment.txt")},
            "cost_protocol": "One common BM25 rank per question; each policy gets an independent generation; fixed order fixed/rule/kev.",
        }
        fingerprint = stable_hash(protocol)
        ensure_run_identity(run_dir, fingerprint, protocol)
        atomic_write_json(run_dir / "evidence_pool.json", pool_manifest)
        atomic_write_json(run_dir / "protocol.json", {**protocol, "fingerprint": fingerprint})
        try:
            summary = execute_rows(questions, pools, generator, generation, budget, controller, run_dir, fingerprint)
        finally:
            # Process snapshots are observations, not a simultaneous total peak.
            import psutil

            processes = []
            for proc in psutil.process_iter(["pid", "cmdline", "memory_info"]):
                try:
                    command = proc.info["cmdline"] or []
                    if "kev.serve" in command:
                        processes.append({"pid": proc.pid, "rss_bytes": proc.info["memory_info"].rss})
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            atomic_write_json(run_dir / "runtime_observation.json", {
                "kev_processes": processes, "generator_rss_bytes": psutil.Process().memory_info().rss,
                "observed_unix_time": time.time(), "not_a_combined_peak": True,
            })
        atomic_write_json(run_dir / "summary.json", summary)
        return summary
