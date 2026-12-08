"""Replay the archived baseline with an oracle restricted to normalized aliases."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from triviaqa_rag.provenance import atomic_write_json, read_jsonl, sha256_file, text_hash, tree_hash


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_jsonl(path, sha):
    require(sha256_file(path) == sha, f"Archive hash mismatch: {path.name}")
    return read_jsonl(path)


def replay(assets, archive, output, plan_only):
    from triviaqa_rag.data import load_evidence
    from triviaqa_rag.evidence import chunk_documents
    from triviaqa_rag.final_evaluation import (
        FinalEvaluationProtocol,
        LocalTokenizerAdapter,
        fit_shared_messages,
        _release_generator,
    )
    from triviaqa_rag.generator import MLXGenerator, clean_prediction
    from triviaqa_rag.metrics import chunk_has_answer, question_gold, retrieval_aliases, score_prediction
    from triviaqa_rag.model_preparation import artifact_tree_sha256
    from triviaqa_rag.prompts import build_messages

    frozen_path = ROOT / "docs/protocols/final-evaluation.frozen.json"
    hashes = json.loads((ROOT / "docs/analysis/final-test-318/artifact-hashes.json").read_text())
    require(sha256_file(frozen_path) == hashes["protocol"], "Frozen protocol changed")
    frozen = json.loads(frozen_path.read_text())
    assets_meta = frozen["assets"]
    protocol = FinalEvaluationProtocol.from_dict(frozen["protocol"])
    protocol.validate()
    question_rows = checked_jsonl(
        assets / "data/processed/splits/test.jsonl", assets_meta["dataset"]["test_split_sha256"]
    )
    questions = {q["QuestionId"]: q for q in question_rows}
    require(len(questions) == len(question_rows) == protocol.test_limit == 318, "Incomplete test split")
    evidence = assets / "data/processed/final-test/evidence/wikipedia"
    require(
        tree_hash([p for p in evidence.rglob("*") if p.is_file()], root=evidence)
        == assets_meta["dataset"]["evidence_tree_sha256"],
        "Evidence tree changed",
    )
    scorer = ROOT / "triviaqa_rag/vendor/triviaqa/evaluation/triviaqa_evaluation.py"
    require(sha256_file(scorer) == assets_meta["scorer"]["sha256"], "Scorer changed")

    models = protocol.models
    paths = [assets / m.local_path.relative_to(ROOT) for m in models]
    for spec, path in zip(models, paths, strict=True):
        require(artifact_tree_sha256(path) == spec.artifact_tree_sha256, f"Model changed: {spec.model_id}")
    tokenizers = [LocalTokenizerAdapter.from_directory(path) for path in paths]
    archived = checked_jsonl(archive / "context_plan.jsonl", hashes["context_plan"])
    old_plans = {r["question_id"]: r for r in archived if r["condition"] == "oracle"}
    require(set(old_plans) == set(questions), "Archived plan is incomplete")

    rows = []
    plans = {}
    for qid, question in questions.items():
        old = old_plans[qid]
        docs, missing = load_evidence(evidence, question)
        require(not missing, f"Missing evidence for {qid}")
        chunks = chunk_documents(docs, protocol.chunk)
        broader = [c for c in chunks if chunk_has_answer(c, question_gold(question))]
        strict = [c for c in broader if chunk_has_answer(c, retrieval_aliases(question))]
        historical = broader[:old["included_chunk_count"]]
        require(len(broader) == old["candidate_chunk_count"], f"Historical candidate mismatch for {qid}")
        require([c.chunk_id for c in historical] == old["context_chunk_ids"], f"Historical context mismatch for {qid}")
        messages = build_messages(question["QuestionText"], "oracle", historical, prompt_version=protocol.prompt_version)
        require(messages == old["messages"], f"Historical message mismatch: {qid}")
        for spec, tokenizer in zip(models, tokenizers, strict=True):
            archived_prompt = old["model_prompts"][spec.model_id]
            prompt = tokenizer.render_messages(messages)
            require(
                prompt == archived_prompt["prompt"] and text_hash(prompt) == archived_prompt["prompt_sha256"]
                and tokenizer.count_tokens(prompt) == archived_prompt["token_count"]
                and tokenizer.chat_template_sha256 == archived_prompt["chat_template_sha256"],
                f"Historical tokenizer mismatch: {qid}, {spec.model_id}",
            )
        # The archived fitter already established the largest jointly fitting prefix
        # when the strict and historical candidate sequences are identical.
        if len(broader) != len(strict):
            fitted = fit_shared_messages(question["QuestionText"], "oracle", strict, tokenizers, protocol.generation)
            included = fitted.included
            new_messages = fitted.messages
            prompts = fitted.prompts
            counts = fitted.token_counts
        else:
            included = historical
            new_messages = messages
            prompts = [old["model_prompts"][m.model_id]["prompt"] for m in models]
            counts = [old["model_prompts"][m.model_id]["token_count"] for m in models]
        changed_models = [m.model_id for m, p in zip(models, prompts, strict=True)
                          if p != old["model_prompts"][m.model_id]["prompt"]]
        rows.append({
            "question_id": qid, "historical_candidates": len(broader),
            "strict_candidates": len(strict), "historical_included": len(historical),
            "strict_included": len(included),
            "historical_chunk_ids": old["context_chunk_ids"],
            "strict_chunk_ids": [c.chunk_id for c in included], "changed_models": changed_models,
        })
        plans[qid] = (new_messages, prompts, counts)
    summary = {
        "questions": len(questions), "historical_candidate_questions": sum(r["historical_candidates"] > 0 for r in rows),
        "strict_candidate_questions": sum(r["strict_candidates"] > 0 for r in rows),
        "historical_supplied_questions": sum(r["historical_included"] > 0 for r in rows),
        "strict_supplied_questions": sum(r["strict_included"] > 0 for r in rows),
        "candidate_lists_changed": sum(r["historical_candidates"] != r["strict_candidates"] for r in rows),
        "supplied_contexts_changed": sum(r["historical_chunk_ids"] != r["strict_chunk_ids"] for r in rows),
        "changed_model_prompts": sum(len(r["changed_models"]) for r in rows),
        "status": "plan_only",
    }
    print(json.dumps(summary), flush=True)
    output.mkdir(parents=True, exist_ok=True)
    changed_contexts = [r for r in rows if r["historical_candidates"] != r["strict_candidates"]]
    atomic_write_json(output / "context-comparison.json", changed_contexts)
    summary["context_comparison_sha256"] = sha256_file(output / "context-comparison.json")
    atomic_write_json(output / "summary.json", summary)
    if plan_only:
        return

    predictions = []
    for i, (spec, path) in enumerate(zip(models, paths, strict=True)):
        previous = checked_jsonl(archive / "results" / spec.model_id / "oracle.jsonl",
                                 hashes["results"][spec.model_id + "/oracle"])
        by_id = {r["question_id"]: r for r in previous}
        require(len(previous) == len(by_id) == 318 and set(by_id) == set(questions),
                f"Historical prediction coverage mismatch: {spec.model_id}")
        generator = None
        try:
            for qid, question in questions.items():
                old_row = by_id[qid]
                old_prompt = old_plans[qid]["model_prompts"][spec.model_id]
                require(old_row["prompt_sha256"] == old_prompt["prompt_sha256"] and not old_row["error"],
                        f"Historical prediction invalid: {qid}, {spec.model_id}")
                require(old_row["prediction"] == clean_prediction(old_row["raw_generated_text"]),
                        f"Historical cleaning mismatch: {qid}, {spec.model_id}")
                prior = score_prediction(question, old_row["prediction"])
                require(prior == (old_row["official"]["exact_match"], old_row["official"]["f1"]),
                        f"Historical score mismatch: {qid}, {spec.model_id}")
                messages, prompts, counts = plans[qid]
                prompt = prompts[i]
                changed = prompt != old_prompt["prompt"]
                if changed:
                    if generator is None:
                        generator = MLXGenerator(path, protocol.generation, spec.repo_id, spec.revision)
                    require(generator.render_messages(messages) == prompt and generator.count_tokens(prompt) == counts[i],
                            f"Runtime prompt differs: {qid}, {spec.model_id}")
                    raw = generator.generate_raw(prompt)
                    prediction = clean_prediction(raw)
                    print(spec.model_id, qid, "regenerated", flush=True)
                else:
                    prediction = old_row["prediction"]
                score = score_prediction(question, prediction)
                predictions.append({
                    "model_id": spec.model_id, "question_id": qid,
                    "new_generation": changed, "historical_prompt_sha256": old_prompt["prompt_sha256"],
                    "strict_prompt_sha256": text_hash(prompt), "strict_input_tokens": counts[i],
                    "historical_exact_match": prior[0], "historical_f1": prior[1],
                    "exact_match": score[0], "f1": score[1],
                    "historical_prediction": old_row["prediction"],
                    "prediction": prediction,
                })
        finally:
            _release_generator(generator)

    require(len(predictions) == 636, "Incomplete strict-oracle evaluation")
    scores = {}
    for spec in models:
        group = [r for r in predictions if r["model_id"] == spec.model_id]
        scores[spec.model_id] = {
            "questions": len(group), "new_generations": sum(r["new_generation"] for r in group),
            **{metric: 100 * sum(r[metric] for r in group) / len(group)
               for metric in ("historical_exact_match", "historical_f1", "exact_match", "f1")},
        }
    with (output / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    summary.update(status="complete", scores=scores, scores_sha256=sha256_file(output / "scores.csv"),
                   frozen_protocol_sha256=hashes["protocol"], historical_context_plan_sha256=hashes["context_plan"])
    atomic_write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def audit_saved(output):
    from triviaqa_rag.metrics import score_prediction

    frozen = json.loads((ROOT / "docs/protocols/final-evaluation.frozen.json").read_text())
    scorer = ROOT / "triviaqa_rag/vendor/triviaqa/evaluation/triviaqa_evaluation.py"
    require(sha256_file(scorer) == frozen["assets"]["scorer"]["sha256"], "Official scorer changed")
    bundle = ROOT / "output/colab-main-5000/triviaqa_colab_main_5000_bundle.zip"
    require(sha256_file(bundle) == "aa968a7adabe9f60e0d26aa14a92e096eabc23a4001536bdade2351ca6d1716b",
            "Course-test answer bundle changed")
    with zipfile.ZipFile(bundle) as archive:
        answers = [json.loads(line) for line in archive.read("course_test_answers.jsonl").splitlines()]
    questions = {
        r["question_id"]: {"QuestionId": r["question_id"], "Answer": r["answer_object"]}
        for r in answers
    }
    require(len(questions) == len(answers) == 318, "Incomplete answer bundle")

    summary = json.loads((output / "summary.json").read_text())
    require(summary["status"] == "complete", "Completed scores are required")
    require(sha256_file(ROOT / "docs/protocols/final-evaluation.frozen.json")
            == summary["frozen_protocol_sha256"], "Frozen protocol changed")
    require(sha256_file(output / "scores.csv") == summary["scores_sha256"], "Score table changed")
    comparison = output / "context-comparison.json"
    require(sha256_file(comparison) == summary["context_comparison_sha256"], "Context comparison changed")
    changes = json.loads(comparison.read_text())
    require(len(changes) == summary["candidate_lists_changed"], "Candidate change count differs")
    expected_changes = {
        (model, row["question_id"]) for row in changes for model in row["changed_models"]
    }
    require(len(expected_changes) == summary["changed_model_prompts"], "Prompt change count differs")
    with (output / "scores.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keys = {(r["model_id"], r["question_id"]) for r in rows}
    require(len(keys) == len(rows) == 636, "Duplicate or incomplete score rows")
    qids = {r["question_id"] for r in rows}
    require(qids == set(questions), "Wrong set of questions")
    actual_changes = set()
    for row in rows:
        prior = row["historical_prompt_sha256"]
        strict = row["strict_prompt_sha256"]
        changed = row["new_generation"] == "True"
        require(changed == (prior != strict), "Prompt hash and generation disagree")
        if changed:
            actual_changes.add((row["model_id"], row["question_id"]))
        else:
            require(row["prediction"] == row["historical_prediction"], "Reused prediction differs")
            for metric in ("exact_match", "f1"):
                require(row[metric] == row[f"historical_{metric}"], "Reused prompt score differs")
        require(0 < int(row["strict_input_tokens"]) <= 3072, "Invalid token budget")
        for field in ("exact_match", "historical_exact_match"):
            require(float(row[field]) in (0.0, 1.0), "Invalid EM score")
        for field in ("f1", "historical_f1"):
            require(0 <= float(row[field]) <= 1, "Invalid F1 score")
        for prefix in ("", "historical_"):
            actual = score_prediction(questions[row["question_id"]], row[prefix + "prediction"])
            expected = float(row[prefix + "exact_match"]), float(row[prefix + "f1"])
            require(actual == expected, f"Official score differs for {row['question_id']}, {row['model_id']}")
    require(actual_changes == expected_changes, "Changed prompt list differs")
    for model, expected in summary["scores"].items():
        group = [row for row in rows if row["model_id"] == model]
        require({r["question_id"] for r in group} == qids and len(group) == 318,
                f"Incomplete coverage for {model}")
        require(sum(row["new_generation"] == "True" for row in group) == expected["new_generations"],
                f"Generation count differs for {model}")
        for metric in ("exact_match", "f1", "historical_exact_match", "historical_f1"):
            actual = 100 * sum(float(row[metric]) for row in group) / len(group)
            require(abs(actual - expected[metric]) < 1e-8, f"{model}: {metric} differs")
    print("Verified 636 score rows, 318 questions, official rescoring, and 26 changed prompt hashes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", type=Path, default=ROOT,
                        help="Checkout containing the verified test split, evidence and model directories")
    parser.add_argument("--archive", type=Path, help="Original audited baseline run")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--plan-only", action="store_true", help="Verify prompt changes without loading MLX models")
    parser.add_argument("--audit-saved", action="store_true", help="Check published score aggregation without loading models")
    args = parser.parse_args()
    if args.audit_saved:
        audit_saved(args.output)
        return
    if args.archive is None:
        parser.error("--archive is required for a new replay")
    require(not args.output.exists() or not any(args.output.iterdir()), "Use a fresh output directory")
    replay(args.assets_root.resolve(), args.archive.resolve(), args.output.resolve(), args.plan_only)


if __name__ == "__main__":
    main()
