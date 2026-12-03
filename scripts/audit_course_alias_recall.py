"""Replay the Qwen3 retrieval metrics using only the course's NormalizedAliases."""

import json
import sys
from collections import Counter
from dataclasses import fields
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from triviaqa_rag.colab_finetuning import Chunk, answer_aliases, chunk_has_alias
from triviaqa_rag.metrics import score_prediction


def by_id(rows):
    records = {}
    for row in rows:
        key = row["question_id"]
        if key in records:
            raise ValueError(f"duplicate question ID: {key}")
        records[key] = row
    return records


def chunks(passages):
    return [Chunk(**{f.name: p[f.name] for f in fields(Chunk)}) for p in passages]


def analyze():
    bundle = ROOT / "output/colab-main-5000/triviaqa_colab_main_5000_bundle.zip"
    with ZipFile(bundle) as archive:
        with archive.open("course_test_answers.jsonl") as stream:
            answers = by_id(map(json.loads, stream))
        with archive.open("course_test_retrieval.jsonl") as stream:
            retrieval = by_id(map(json.loads, stream))
    if len(answers) != 318 or answers.keys() != retrieval.keys():
        raise ValueError("incomplete course-test coverage")

    strict_hits = Counter()
    accepted_hits = Counter()
    rag_present = set()
    for qid, row in retrieval.items():
        answer = answers[qid]["answer_object"]
        strict = answer["NormalizedAliases"]
        accepted = answer_aliases({"Answer": answer})
        ranked = chunks(row["retrieved_passages"])
        if [c.chunk_id for c in ranked] != row["retrieved_chunk_ids"]:
            raise ValueError(f"ranked passages disagree with saved IDs: {qid}")
        for k in (1, 5, 10):
            strict_hits[k] += any(chunk_has_alias(c, strict) for c in ranked[:k])
            old_hit = any(chunk_has_alias(c, accepted) for c in ranked[:k])
            if old_hit != row["recall"][str(k)]:
                raise ValueError(f"archived Recall@{k} disagrees for {qid}")
            accepted_hits[k] += old_hit
        supplied = chunks(row["contexts"]["rag"]["contexts"])
        if any(chunk_has_alias(c, strict) for c in supplied):
            rag_present.add(qid)

    scores = {}
    root = ROOT / "results/colab-main-2026-11-08/main-audit/raw/predictions/course_test"
    for version in ("base", "pilot_1k", "main_5k"):
        with (root / version / "rag.jsonl").open() as stream:
            predictions = by_id(map(json.loads, stream))
        if predictions.keys() != answers.keys():
            raise ValueError(f"incomplete RAG predictions for {version}")
        groups = {"present": [], "absent": []}
        for qid, row in predictions.items():
            if row["error"] or row["version"] != version or row["condition"] != "rag":
                raise ValueError(f"unexpected prediction for {qid}")
            question = {"Answer": answers[qid]["answer_object"]}
            key = "present" if qid in rag_present else "absent"
            groups[key].append(score_prediction(question, row["prediction"]))
        scores[version] = {
            group: {"n": len(pairs), "EM": 100 * mean(em for em, _ in pairs),
                    "F1": 100 * mean(f1 for _, f1 in pairs)}
            for group, pairs in groups.items()
        }
    return {"questions": len(answers), "normalized_alias_hits": dict(strict_hits),
            "accepted_string_hits": dict(accepted_hits), "strict_rag_scores": scores}


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2))
