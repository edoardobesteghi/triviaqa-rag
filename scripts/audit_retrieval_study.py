#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from triviaqa_rag.data import load_evidence
from triviaqa_rag.evidence import Chunk, chunk_documents
from triviaqa_rag.metrics import aggregate_official, chunk_has_answer
from triviaqa_rag.provenance import (
    atomic_write_json,
    read_jsonl,
    sha256_file,
    text_hash,
)
from triviaqa_rag.retrieval_study import (
    BASELINE_POLICY,
    POLICIES,
    RETRIEVAL_STUDY_EVIDENCE_DIR,
    RETRIEVAL_STUDY_EVIDENCE_MANIFEST,
    RETRIEVAL_STUDY_RUN_NAME,
    RetrievalStudyConfig,
    _implementation_hash,
    rank_chunks,
    select_candidate_policy,
    select_validation_slices,
    validate_frozen_selection,
)
from triviaqa_rag.runner import DataPaths


def _chunk_from_row(value: dict) -> Chunk:
    fields = {
        key: item
        for key, item in value.items()
        if key not in {"chunk_id", "score", "rank", "scoring_text_sha256"}
    }
    return Chunk(**fields)


def _ranking_audit(
    question: dict,
    policy: str,
    row: dict,
    paths: DataPaths,
    config: RetrievalStudyConfig,
) -> None:
    documents, _missing = load_evidence(paths.evidence_dir, question)
    chunks = chunk_documents(documents, config.chunk)
    expected = rank_chunks(
        policy,
        question["QuestionText"],
        chunks,
        config.retrieval_k,
    )
    observed_ids = [item["chunk_id"] for item in row["retrieved_chunks"]]
    expected_ids = [item.chunk.chunk_id for item in expected]
    if observed_ids != expected_ids:
        raise ValueError(
            f"ranking mismatch for {question['QuestionId']} under {policy}"
        )
    for observed, expected_item in zip(
        row["retrieved_chunks"],
        expected,
        strict=True,
    ):
        if observed["score"] != expected_item.score:
            raise ValueError(
                f"score mismatch for {question['QuestionId']} under {policy}"
            )


def _write_holdout_index_map(
    run_dir: Path,
    holdout: list[dict],
    rows_by_policy: dict[str, list[dict]],
) -> dict:
    rows_by_question = {
        policy: {row["question_id"]: row for row in rows}
        for policy, rows in rows_by_policy.items()
    }
    mapping = []
    for position, question in enumerate(holdout):
        qid = question["QuestionId"]
        mapping.append(
            {
                "question_id": qid,
                "holdout_position": position,
                "absolute_validation_index": 200 + position,
                "observed_validation_index_by_policy": {
                    policy: rows_by_question[policy][qid]["validation_index"]
                    for policy in rows_by_policy
                },
            }
        )
    payload = {
        "schema_version": 1,
        "source": "QuestionId mapped against validation[200:400]",
        "raw_rows_modified": False,
        "absolute_validation_index": (
            "0-based position in the full validation split; holdout starts at 200"
        ),
        "rows": mapping,
    }
    atomic_write_json(run_dir / "corrected_holdout_index_by_question.json", payload)
    csv_path = run_dir / "corrected_holdout_index_by_question.csv"
    temporary = csv_path.with_suffix(".csv.tmp")
    fields = ["question_id", "holdout_position", "absolute_validation_index"]
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {field: row[field] for field in fields}
            for row in mapping
        )
    os.replace(temporary, csv_path)
    return payload


def audit(run_dir: Path) -> dict:
    config = RetrievalStudyConfig()
    selection_path = run_dir / "selection_frozen.json"
    fixture_paths = DataPaths(
        split_dir=PROJECT_ROOT / "data/processed/splits",
        evidence_dir=RETRIEVAL_STUDY_EVIDENCE_DIR,
        evidence_manifest=RETRIEVAL_STUDY_EVIDENCE_MANIFEST,
        archive_path=PROJECT_ROOT / "data/raw/triviaqa-rc.tar.gz",
    )
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    fingerprint = manifest["fingerprint"]
    recorded_implementation_hash = manifest["fingerprint_inputs"][
        "implementation_sha256"
    ]
    current_implementation_hash = _implementation_hash()
    selection = validate_frozen_selection(
        selection_path,
        run_fingerprint=fingerprint,
        config=config,
    )
    if select_candidate_policy(selection["development_summaries"]) != selection[
        "selected_policy"
    ]:
        raise ValueError("frozen policy does not reproduce from development metrics")
    development, holdout = select_validation_slices(
        fixture_paths.split_dir,
        config,
    )
    development_by_id = {
        question["QuestionId"]: question for question in development
    }
    holdout_by_id = {question["QuestionId"]: question for question in holdout}
    development_rows = read_jsonl(run_dir / "development/retrieval.jsonl")
    if len(development_rows) != 600:
        raise ValueError("expected 600 development retrieval rows")
    development_keys = {
        (row["question_id"], row["policy"]) for row in development_rows
    }
    expected_development_keys = {
        (question["QuestionId"], policy)
        for question in development
        for policy in POLICIES
    }
    if development_keys != expected_development_keys:
        raise ValueError("development question/policy keys are not exact")
    development_positions = {
        question["QuestionId"]: index
        for index, question in enumerate(development)
    }
    for row in development_rows:
        if row["validation_index"] != development_positions[row["question_id"]]:
            raise ValueError(
                f"development validation index mismatch for {row['question_id']}"
            )
        _ranking_audit(
            development_by_id[row["question_id"]],
            row["policy"],
            row,
            fixture_paths,
            config,
        )

    selected_policy = selection["selected_policy"]
    active_policies = (BASELINE_POLICY, selected_policy)
    rows_by_policy = {
        policy: read_jsonl(run_dir / "results" / f"{policy}.jsonl")
        for policy in active_policies
    }
    unexpected_results = [
        path.name
        for path in (run_dir / "results").glob("*.jsonl")
        if path.stem not in active_policies
    ]
    if unexpected_results:
        raise ValueError(
            f"unexpected holdout policy files: {sorted(unexpected_results)}"
        )
    for policy, rows in rows_by_policy.items():
        if len(rows) != 200:
            raise ValueError(f"{policy} has {len(rows)} holdout rows, expected 200")
        if {row["question_id"] for row in rows} != set(holdout_by_id):
            raise ValueError(f"{policy} holdout ids are not exact")

    holdout_positions = {
        question["QuestionId"]: index
        for index, question in enumerate(holdout)
    }
    observed_index_modes = {}
    for policy, rows in rows_by_policy.items():
        relative = True
        absolute = True
        for row in rows:
            position = holdout_positions[row["question_id"]]
            relative = relative and row["validation_index"] == position
            absolute = absolute and row["validation_index"] == 200 + position
        if relative and absolute:
            raise ValueError("relative and absolute holdout index ranges are ambiguous")
        if not relative and not absolute:
            raise ValueError(
                f"{policy} validation indices match neither holdout position nor "
                "absolute validation position"
            )
        observed_index_modes[policy] = (
            "holdout_relative_0_199" if relative else "absolute_validation_200_399"
        )
    if len(set(observed_index_modes.values())) != 1:
        raise ValueError("holdout index semantics differ across policies")
    observed_index_mode = next(iter(observed_index_modes.values()))
    historical_index_defect = observed_index_mode == "holdout_relative_0_199"
    corrected_index_map = _write_holdout_index_map(
        run_dir,
        holdout,
        rows_by_policy,
    )

    context_checks = 0
    prompt_cache_hits = 0
    prompt_hashes: dict[str, tuple[str, str]] = {}
    for policy, rows in rows_by_policy.items():
        for row in rows:
            question = holdout_by_id[row["question_id"]]
            _ranking_audit(question, policy, row, fixture_paths, config)
            if text_hash(row["prompt"]) != row["prompt_sha256"]:
                raise ValueError(f"prompt hash mismatch for {row['question_id']}")
            retrieved_ids = [
                item["chunk_id"] for item in row["retrieved_chunks"][: config.rag_k]
            ]
            if row["context_chunk_ids"] != retrieved_ids[: len(row["context_chunk_ids"])]:
                raise ValueError(
                    f"context is not a prefix of top-5 for {row['question_id']}"
                )
            top5 = [
                _chunk_from_row(item)
                for item in row["retrieved_chunks"][: config.rag_k]
            ]
            included = [
                _chunk_from_row(item) for item in row["context_chunks"]
            ]
            aliases = question["Answer"]["NormalizedAliases"]
            top5_alias = any(chunk_has_answer(chunk, aliases) for chunk in top5)
            included_alias = any(chunk_has_answer(chunk, aliases) for chunk in included)
            if row["top5_alias_available"] != top5_alias:
                raise ValueError(f"top-5 alias mismatch for {row['question_id']}")
            if row["supplied_context_alias_available"] != included_alias:
                raise ValueError(
                    f"supplied-context alias mismatch for {row['question_id']}"
                )
            source = prompt_hashes.get(row["prompt_sha256"])
            if source is not None:
                prompt_cache_hits += 1
                if (
                    not row["generation"]["cache_hit"]
                    or row["generation"]["generation_source_question_id"]
                    != source[0]
                    or row["generation"]["generation_source_policy"] != source[1]
                ):
                    raise ValueError(
                        f"cache provenance mismatch for {row['question_id']}"
                    )
            elif row["generation"]["cache_hit"]:
                raise ValueError(
                    f"cache hit without prior exact prompt for {row['question_id']}"
                )
            else:
                prompt_hashes[row["prompt_sha256"]] = (
                    row["question_id"],
                    policy,
                )
            context_checks += 1

    for policy, rows in rows_by_policy.items():
        predictions = {row["question_id"]: row["prediction"] for row in rows}
        observed = aggregate_official(holdout, predictions)
        summary_policy = next(
            item
            for item in json.loads(
                (run_dir / "summary.json").read_text(encoding="utf-8")
            )["holdout_policy_summaries"]
            if item["policy"] == policy
        )
        if observed != summary_policy["official_scorer"]:
            raise ValueError(f"official metrics do not reproduce for {policy}")

    history = read_jsonl(run_dir / "execution_history.jsonl")
    generation_calls = sum(
        int(entry["model_generate_calls"]) for entry in history
    )
    generation_failures = sum(
        int(entry["generation_failures"]) for entry in history
    )
    logical_outputs = sum(len(rows) for rows in rows_by_policy.values())
    if generation_calls + prompt_cache_hits != logical_outputs:
        raise ValueError("generation calls and cache hits do not cover logical outputs")

    result = {
        "status": (
            "passed_with_documented_historical_index_defect"
            if historical_index_defect
            else "passed"
        ),
        "run_name": RETRIEVAL_STUDY_RUN_NAME,
        "run_fingerprint": fingerprint,
        "selection_fingerprint": selection["selection_fingerprint"],
        "development_question_count": len(development),
        "development_retrieval_rows": len(development_rows),
        "holdout_question_count": len(holdout),
        "logical_rag_outputs": logical_outputs,
        "generation_calls": generation_calls,
        "prompt_cache_hits": prompt_cache_hits,
        "generation_failures": generation_failures,
        "context_checks": context_checks,
        "ranking_replays": len(development_rows) + logical_outputs,
        "selected_policy": selected_policy,
        "validation_index_audit": {
            "question_id_to_split_position_verified": True,
            "observed_holdout_index_mode": observed_index_mode,
            "expected_absolute_holdout_indices": [200, 399],
            "historical_metadata_defect": historical_index_defect,
            "raw_rows_modified": False,
            "correction": (
                "Use corrected_holdout_index_by_question.json/csv; map each "
                "QuestionId to validation[200:400]. Raw run history is preserved."
                if historical_index_defect
                else "No historical index defect detected."
            ),
            "corrected_map_rows": len(corrected_index_map["rows"]),
        },
        "implementation_fingerprint": {
            "run_manifest_sha256": recorded_implementation_hash,
            "current_code_sha256": current_implementation_hash,
            "match": recorded_implementation_hash == current_implementation_hash,
            "raw_run_fingerprint_preserved": True,
        },
        "result_sha256": {
            policy: sha256_file(run_dir / "results" / f"{policy}.jsonl")
            for policy in active_policies
        },
        "development_rows_sha256": sha256_file(
            run_dir / "development/retrieval.jsonl"
        ),
        "selection_sha256": sha256_file(selection_path),
        "summary_sha256": sha256_file(run_dir / "summary.json"),
    }
    atomic_write_json(run_dir / "audit.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=PROJECT_ROOT
        / "outputs/runs"
        / RETRIEVAL_STUDY_RUN_NAME,
    )
    args = parser.parse_args()
    result = audit(args.run_dir)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
