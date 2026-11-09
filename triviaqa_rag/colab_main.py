"""Prepare the bounded 10k-row TriviaQA main experiment."""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

from triviaqa_rag.colab_finetuning import (
    ARCHIVE_BYTES,
    ARCHIVE_SHA256,
    BUNDLE_SCHEMA_VERSION,
    MAX_NEW_TOKENS,
    PACKAGE_PINS,
    PROMPT_EVIDENCE_HEADER,
    PROMPT_SYSTEM,
    PROMPT_VERSION,
    RAG_K,
    SEQUENCE_BUDGET,
    ColabPreparationError,
    _copy_scorer,
    _copy_tokenizer,
    _fit_training_arm,
    _write_deterministic_zip,
    answer_aliases,
    BM25Index,
    build_messages,
    chunk_documents,
    chunk_has_alias,
    documents_for_question,
    evidence_refs,
    fit_chunks_by_words,
    prompt_token_count,
    read_jsonl,
    select_training_questions,
    sha256_file,
    stable_hash,
    write_jsonl,
)
from triviaqa_rag.colab_finetuning import atomic_write_json


MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
TRAIN_LIMIT = 10_000
TRAIN_SEED = 42
RESERVE_START = 1_400
RESERVE_LIMIT = 1_000
GRADIENT_ACCUMULATION = 8
MAX_STEPS = 1_250
SAVE_EVERY = 5
BOOTSTRAP_SEED = 20_261_108
BOOTSTRAP_RESAMPLES = 2_000
CONDITIONS = ("closed_book", "rag", "oracle")
EXPOSURE_ROOTS = (
    "outputs/runs",
    "outputs/diagnostics",
    "output/colab",
    "results",
)
PORTABLE_FILES = (
    "scripts/colab_qlora_main.py",
    "triviaqa_rag/colab_main_analysis.py",
    "scripts/colab_qlora_resume.py",
)
QUESTION_ID = re.compile(r"^[a-z]+_\d+$")


class MainPreparationError(ColabPreparationError):
    """Raised when main experiment data violates the frozen contract."""


def normalize_question_text(value: str) -> str:
    return " ".join(
        unicodedata.normalize("NFKC", value).casefold().split()
    )


def _collect_question_ids(value: object, output: set[str]) -> None:
    if isinstance(value, dict):
        for child in value.values():
            _collect_question_ids(child, output)
    elif isinstance(value, list):
        for child in value:
            _collect_question_ids(child, output)
    elif isinstance(value, str) and QUESTION_ID.fullmatch(value):
        output.add(value)


def _artifact_question_ids(path: Path) -> set[str]:
    found: set[str] = set()
    if path.suffix == ".jsonl":
        for row in read_jsonl(path):
            _collect_question_ids(row, found)
    elif path.suffix == ".json":
        _collect_question_ids(json.loads(path.read_text(encoding="utf-8")), found)
    elif path.suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.reader(handle):
                for value in row:
                    _collect_question_ids(value.strip(), found)
    return found


def audit_artifact_exposure(
    project_root: Path,
    validation: list[dict],
    test: list[dict],
) -> dict:
    validation_ids = {row["QuestionId"] for row in validation}
    test_ids = {row["QuestionId"] for row in test}
    known = validation_ids | test_ids
    artifacts = []
    exposed_validation: set[str] = set()
    exposed_test: set[str] = set()
    for relative_root in EXPOSURE_ROOTS:
        root = project_root / relative_root
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix not in {".json", ".jsonl", ".csv"}:
                continue
            ids = _artifact_question_ids(path)
            observed = ids & known
            if not observed:
                continue
            validation_hits = sorted(observed & validation_ids)
            test_hits = sorted(observed & test_ids)
            exposed_validation.update(validation_hits)
            exposed_test.update(test_hits)
            artifacts.append(
                {
                    "path": path.relative_to(project_root).as_posix(),
                    "sha256": sha256_file(path),
                    "validation_question_ids": validation_hits,
                    "test_question_ids": test_hits,
                }
            )
    return {
        "scan_roots": list(EXPOSURE_ROOTS),
        "raw_split_files_treated_as_exposure": False,
        "artifact_count": len(artifacts),
        "validation_exposure_count": len(exposed_validation),
        "test_exposure_count": len(exposed_test),
        "validation_exposure_ids": sorted(exposed_validation),
        "test_exposure_ids": sorted(exposed_test),
        "artifacts": artifacts,
    }


def select_main_splits(
    training: list[dict],
    validation: list[dict],
    test: list[dict],
    exposure: dict,
) -> dict:
    for name, rows in (
        ("training", training),
        ("validation", validation),
        ("test", test),
    ):
        ids = [row.get("QuestionId") for row in rows]
        if any(not isinstance(value, str) or not value for value in ids):
            raise MainPreparationError(f"{name} has a missing question id")
        if len(ids) != len(set(ids)):
            raise MainPreparationError(f"{name} has duplicate question ids")
    training_ids = {row["QuestionId"] for row in training}
    validation_ids = {row["QuestionId"] for row in validation}
    test_ids = {row["QuestionId"] for row in test}
    if training_ids & validation_ids or training_ids & test_ids or validation_ids & test_ids:
        raise MainPreparationError("official split question IDs overlap")
    selected_training = select_training_questions(training, TRAIN_LIMIT, TRAIN_SEED)
    training_texts = {
        normalize_question_text(row["QuestionText"]) for row in selected_training
    }
    exposed = set(exposure["validation_exposure_ids"])
    accepted = []
    excluded = []
    for position in range(RESERVE_START, len(validation)):
        question = validation[position]
        reason = None
        if question["QuestionId"] in exposed:
            reason = "observed_in_local_artifacts"
        elif question["QuestionId"] in training_ids:
            reason = "training_question_id"
        elif normalize_question_text(question["QuestionText"]) in training_texts:
            reason = "normalized_training_text_duplicate"
        if reason:
            excluded.append(
                {
                    "source_position": position,
                    "question_id": question["QuestionId"],
                    "reason": reason,
                }
            )
        else:
            accepted.append(
                {
                    "source_position": position,
                    "question_id": question["QuestionId"],
                }
            )
            if len(accepted) == RESERVE_LIMIT:
                break
    if len(accepted) != RESERVE_LIMIT:
        raise MainPreparationError(
            f"only {len(accepted)} eligible validation questions after position "
            f"{RESERVE_START}; {RESERVE_LIMIT} required"
        )
    reserve_ids = {row["question_id"] for row in accepted}
    if reserve_ids & set(exposure["validation_exposure_ids"]):
        raise MainPreparationError("reserve overlaps locally observed development IDs")
    selected_train_ids = [row["QuestionId"] for row in selected_training]
    reserve_questions = [validation[row["source_position"]] for row in accepted]
    reserve_texts = {
        normalize_question_text(row["QuestionText"]) for row in reserve_questions
    }
    duplicate_texts = sorted(training_texts & reserve_texts)
    if duplicate_texts:
        raise MainPreparationError(
            f"reserve overlaps normalized training questions: {duplicate_texts[:5]}"
        )
    return {
        "training": selected_training,
        "training_ids": selected_train_ids,
        "reserve": reserve_questions,
        "reserve_entries": accepted,
        "reserve_ids": [row["question_id"] for row in accepted],
        "excluded": excluded,
        "exclusion_counts": dict(Counter(row["reason"] for row in excluded)),
        "training_text_duplicate_count": 0,
        "test_ids": sorted(test_ids),
    }


def evidence_filename_sets(
    training: list[dict],
    reserve: list[dict],
    test: list[dict],
) -> dict:
    def filenames(rows: list[dict]) -> set[str]:
        return {
            reference["Filename"]
            for row in rows
            for reference in evidence_refs(row)
        }
    train_files = filenames(training)
    reserve_files = filenames(reserve)
    test_files = filenames(test)
    return {
        "training_document_count": len(train_files),
        "reserve_document_count": len(reserve_files),
        "test_document_count": len(test_files),
        "training_reserve_shared_documents": len(train_files & reserve_files),
        "training_test_shared_documents": len(train_files & test_files),
        "reserve_test_shared_documents": len(reserve_files & test_files),
        "shared_document_policy": (
            "Shared Wikipedia documents are expected and retained; "
            "question IDs and source splits remain separate."
        ),
    }


def _fit_prompt(
    messages_factory,
    candidates: list,
    tokenizer,
    max_input_tokens: int,
) -> tuple[list[dict], list, list[str]]:
    selected, _word_dropped = fit_chunks_by_words(candidates)
    while selected:
        messages = messages_factory(selected)
        if prompt_token_count(tokenizer, messages) <= max_input_tokens:
            break
        selected.pop()
    messages = messages_factory(selected)
    input_tokens = prompt_token_count(tokenizer, messages)
    if input_tokens > max_input_tokens:
        raise MainPreparationError(
            f"prompt requires {input_tokens} tokens with no evidence, above "
            f"{max_input_tokens}"
        )
    selected_ids = {chunk.chunk_id for chunk in selected}
    dropped = [
        chunk.chunk_id for chunk in candidates if chunk.chunk_id not in selected_ids
    ]
    return messages, selected, dropped, input_tokens


def build_evaluation_prompts(
    question: dict,
    source_index: int,
    source_split: str,
    document_text: dict[str, str],
    tokenizer,
) -> tuple[list[dict], dict]:
    documents = documents_for_question(question, document_text)
    chunks = chunk_documents(documents)
    if not chunks:
        raise MainPreparationError(
            f"{question['QuestionId']} has no question-associated evidence"
        )
    ranked = BM25Index(chunks).search(question["QuestionText"], len(chunks))
    ranked_chunks = [item.chunk for item in ranked]
    aliases = answer_aliases(question)
    positions = [
        index
        for index, chunk in enumerate(ranked_chunks, start=1)
        if chunk_has_alias(chunk, aliases)
    ]
    first_hit = positions[0] if positions else None
    recall = {
        str(k): bool(first_hit is not None and first_hit <= k)
        for k in (1, 5, 10)
    }
    prompt_rows = []
    condition_context = {}
    for condition in CONDITIONS:
        if condition == "closed_book":
            candidates = []
            factory = lambda selected: [
                {"role": "system", "content": PROMPT_SYSTEM},
                {
                    "role": "user",
                    "content": f"Question: {question['QuestionText']}\n\nAnswer:",
                },
            ]
            uses_gold = False
        elif condition == "rag":
            candidates = ranked_chunks[:RAG_K]
            factory = lambda selected: build_messages(
                question["QuestionText"],
                selected,
            )
            uses_gold = False
        else:
            candidates = [
                chunk for chunk in ranked_chunks if chunk_has_alias(chunk, aliases)
            ][:RAG_K]
            factory = lambda selected: build_messages(
                question["QuestionText"],
                selected,
            )
            uses_gold = True
        messages, selected, dropped, input_tokens = _fit_prompt(
            factory,
            candidates,
            tokenizer,
            SEQUENCE_BUDGET - MAX_NEW_TOKENS,
        )
        rendered_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        selected_ids = {chunk.chunk_id for chunk in selected}
        row = {
            "question_id": question["QuestionId"],
            "source_split": source_split,
            "source_index": source_index,
            "condition": condition,
            "messages": messages,
            "rendered_prompt": rendered_prompt,
            "condition_uses_gold_for_context": uses_gold,
            "retrieved_chunk_ids": [
                chunk.chunk_id for chunk in ranked_chunks[:10]
            ],
            "supplied_chunk_ids": [chunk.chunk_id for chunk in selected],
            "dropped_for_budget": dropped,
            "input_tokens": input_tokens,
            "input_token_limit": SEQUENCE_BUDGET - MAX_NEW_TOKENS,
            "prompt_sha256": stable_hash(messages),
            "rendered_prompt_sha256": stable_hash(rendered_prompt),
            "supplied_alias_present": any(
                chunk_has_alias(chunk, aliases) for chunk in selected
            ),
            "oracle_available": bool(
                any(chunk_has_alias(chunk, aliases) for chunk in ranked_chunks)
            )
            if condition == "oracle"
            else None,
        }
        prompt_rows.append(row)
        condition_context[condition] = {
            "supplied_chunk_ids": [chunk.chunk_id for chunk in selected],
            "contexts": [chunk.as_record() for chunk in selected],
            "dropped_chunk_ids": dropped,
            "input_tokens": input_tokens,
        }
    diagnostic = {
        "question_id": question["QuestionId"],
        "source_split": source_split,
        "source_index": source_index,
        "retrieved_chunk_ids": [
            chunk.chunk_id for chunk in ranked_chunks[:10]
        ],
        "retrieved_passages": [
            {
                **item.chunk.as_record(),
                "rank": rank,
                "score": item.score,
                "lexical_alias_hit": chunk_has_alias(item.chunk, aliases),
            }
            for rank, item in enumerate(ranked[:10], start=1)
        ],
        "alias_hit_positions": positions,
        "recall": recall,
        "supplied_alias_present": {
            condition: row["supplied_alias_present"]
            for condition, row in zip(CONDITIONS, prompt_rows, strict=True)
        },
        "oracle_available": prompt_rows[2]["oracle_available"],
        "contexts": condition_context,
        "support_status": "weak lexical alias screen; not human-verified",
    }
    return prompt_rows, diagnostic


def build_main_training_example(
    question: dict,
    source_index: int,
    document_text: dict[str, str],
    tokenizer,
) -> dict:
    documents = documents_for_question(question, document_text)
    chunks = chunk_documents(documents)
    if not chunks:
        raise MainPreparationError(
            f"{question['QuestionId']} has no question-associated evidence"
        )
    aliases = answer_aliases(question)
    ranked = BM25Index(chunks).search(question["QuestionText"], len(chunks))
    candidates = [item.chunk for item in ranked[:RAG_K]]
    messages, encoded, dropped, status = _fit_training_arm(
        question["QuestionText"],
        question["Answer"]["Value"],
        candidates,
        tokenizer,
        SEQUENCE_BUDGET,
    )
    supplied_ids = {
        chunk.chunk_id for chunk in candidates if chunk.chunk_id not in set(dropped)
    }
    supplied = [chunk for chunk in candidates if chunk.chunk_id in supplied_ids]
    return {
        "question_id": question["QuestionId"],
        "source_split": "train",
        "source_index": source_index,
        "question": question["QuestionText"],
        "target": question["Answer"]["Value"],
        "accepted_answers": aliases,
        "arm": "natural_noisy",
        "messages": messages,
        "contexts": [chunk.as_record() for chunk in supplied],
        "supplied_chunk_ids": [chunk.chunk_id for chunk in supplied],
        "input_tokens": len(encoded["input_ids"]),
        "answer_label_tokens": sum(label != -100 for label in encoded["labels"]),
        "fit_status": status,
        "lexical_alias_support": any(
            chunk_has_alias(chunk, aliases) for chunk in supplied
        ),
        "dropped_for_budget": dropped,
        "support_status": "weak lexical alias screen; not human-verified",
        "construction_policy": (
            "top-five BM25 chunks from the question-associated Wikipedia "
            "documents; retrieval query uses question text only"
        ),
    }


def _answer_rows(questions: list[dict], split: str) -> list[dict]:
    return [
        {
            "question_id": question["QuestionId"],
            "source_split": split,
            "accepted_answers": answer_aliases(question),
            "answer_object": question["Answer"],
        }
        for question in questions
    ]


def _prompt_fingerprint(rows: list[dict]) -> str:
    return stable_hash(
        [
            {
                "question_id": row["question_id"],
                "condition": row["condition"],
                "prompt_sha256": row["prompt_sha256"],
            }
            for row in rows
        ]
    )


def build_main_bundle(
    *,
    project_root: Path,
    archive_path: Path,
    split_dir: Path,
    tokenizer_dir: Path,
    output_root: Path,
    overwrite: bool = False,
) -> dict:
    split_manifest_path = split_dir.parent / "split_manifest.json"
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    if split_manifest.get("archive", {}).get("sha256") != ARCHIVE_SHA256:
        raise MainPreparationError("archive checksum differs from split contract")
    if archive_path.stat().st_size != ARCHIVE_BYTES:
        raise MainPreparationError("archive byte count differs from contract")
    if sha256_file(archive_path) != ARCHIVE_SHA256:
        raise MainPreparationError("archive SHA-256 differs from contract")
    for split, expected in {"train": 53_988, "validation": 7_900, "test": 318}.items():
        path = split_dir / f"{split}.jsonl"
        metadata = split_manifest["split_files"][split]
        if metadata["count"] != expected or metadata["sha256"] != sha256_file(path):
            raise MainPreparationError(f"{split} split hash/count changed")
    training = read_jsonl(split_dir / "train.jsonl")
    validation = read_jsonl(split_dir / "validation.jsonl")
    course_test = read_jsonl(split_dir / "test.jsonl")
    exposure = audit_artifact_exposure(project_root, validation, course_test)
    selected = select_main_splits(training, validation, course_test, exposure)
    documents = evidence_filename_sets(
        selected["training"],
        selected["reserve"],
        course_test,
    )
    frozen_split = {
        "schema_version": 1,
        "purpose": "main-10k-natural-noisy",
        "seed": TRAIN_SEED,
        "training_limit": TRAIN_LIMIT,
        "reserve_offset": RESERVE_START,
        "reserve_limit": RESERVE_LIMIT,
        "normalization": "NFKC, casefold, collapse Unicode whitespace",
        "training_ids": selected["training_ids"],
        "reserve_entries": selected["reserve_entries"],
        "reserve_ids": selected["reserve_ids"],
        "excluded_before_reserve_complete": selected["excluded"],
        "exclusion_counts": selected["exclusion_counts"],
        "training_ids_sha256": stable_hash(selected["training_ids"]),
        "reserve_ids_sha256": stable_hash(selected["reserve_ids"]),
        "course_test_ids_sha256": stable_hash(selected["test_ids"]),
        "shared_documents": documents,
        "exposure_audit": exposure,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    bundle_dir = output_root / "triviaqa_colab_main_bundle"
    zip_path = output_root / "triviaqa_colab_main_bundle.zip"
    if bundle_dir.exists() and any(bundle_dir.iterdir()) and not overwrite:
        raise MainPreparationError(f"bundle directory already exists: {bundle_dir}")
    staging = Path(tempfile.mkdtemp(prefix="triviaqa-colab-main-", dir=output_root))
    try:
        split_dir_staging = staging / "frozen"
        split_dir_staging.mkdir()
        atomic_write_json(split_dir_staging / "exposure_audit.json", exposure)
        atomic_write_json(split_dir_staging / "frozen_split.json", frozen_split)

        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_dir,
            trust_remote_code=False,
            use_fast=True,
        )
        if tokenizer.eos_token_id is None:
            raise MainPreparationError("tokenizer has no EOS token")
        all_questions = selected["training"] + selected["reserve"] + course_test
        from triviaqa_rag.colab_finetuning import load_selected_documents

        document_text = load_selected_documents(archive_path, all_questions)
        train_index = {
            row["QuestionId"]: index for index, row in enumerate(training)
        }
        train_rows = [
            build_main_training_example(
                question,
                7_900 + train_index[question["QuestionId"]],
                document_text,
                tokenizer,
            )
            for question in selected["training"]
        ]
        reserve_prompts = []
        reserve_retrieval = []
        for entry, question in zip(
            selected["reserve_entries"],
            selected["reserve"],
            strict=True,
        ):
            prompt_rows, diagnostic = build_evaluation_prompts(
                question,
                entry["source_position"],
                "validation",
                document_text,
                tokenizer,
            )
            reserve_prompts.extend(prompt_rows)
            reserve_retrieval.append(diagnostic)
        test_prompts = []
        test_retrieval = []
        for source_index, question in enumerate(course_test):
            prompt_rows, diagnostic = build_evaluation_prompts(
                question,
                source_index,
                "test",
                document_text,
                tokenizer,
            )
            for row in prompt_rows:
                row["historically_inspected"] = True
            test_prompts.extend(prompt_rows)
            test_retrieval.append(diagnostic)
        write_jsonl(staging / "train_examples.jsonl", train_rows)
        write_jsonl(staging / "reserve_prompts.jsonl", reserve_prompts)
        write_jsonl(staging / "reserve_answers.jsonl", _answer_rows(selected["reserve"], "validation"))
        write_jsonl(staging / "reserve_retrieval.jsonl", reserve_retrieval)
        write_jsonl(staging / "course_test_prompts.jsonl", test_prompts)
        write_jsonl(staging / "course_test_answers.jsonl", _answer_rows(course_test, "test"))
        write_jsonl(staging / "course_test_retrieval.jsonl", test_retrieval)
        shutil.copy2(project_root / "triviaqa_rag/colab_finetuning.py", staging / "colab_finetuning.py")
        for relative in PORTABLE_FILES:
            source = project_root / relative
            if not source.is_file():
                raise MainPreparationError(f"portable script missing: {relative}")
            shutil.copy2(source, staging / source.name)
        scorer_files = _copy_scorer(project_root, staging / "scorer")
        tokenizer_files = _copy_tokenizer(tokenizer_dir, staging / "tokenizer")
        reserve_prompt_fingerprint = _prompt_fingerprint(reserve_prompts)
        test_prompt_fingerprint = _prompt_fingerprint(test_prompts)
        protocol = {
            "schema_version": 1,
            "protocol_version": "triviaqa-qwen3-main-10k-v1",
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "training": {
                "arm": "natural_noisy",
                "rows": len(train_rows),
                "seed": TRAIN_SEED,
                "epochs": 1,
                "microbatch_size": 1,
                "gradient_accumulation": GRADIENT_ACCUMULATION,
                "max_steps": MAX_STEPS,
                "save_every": SAVE_EVERY,
                "learning_rate": 2e-4,
                "lora_rank": 16,
                "lora_alpha": 32,
                "lora_dropout": 0.05,
                "quantization": "nf4_double_quant",
                "fp16": True,
            },
            "package_pins": PACKAGE_PINS,
            "prompt": {
                "version": PROMPT_VERSION,
                "system": PROMPT_SYSTEM,
                "evidence_header": PROMPT_EVIDENCE_HEADER,
                "closed_book_evidence_header": False,
                "oracle_gold_supplied_to_context": True,
            },
            "evaluation": {
                "conditions": list(CONDITIONS),
                "primary_condition": "rag",
                "primary_questions": len(selected["reserve"]),
                "maximum_new_tokens": MAX_NEW_TOKENS,
                "decoding": "greedy",
                "bootstrap_seed": BOOTSTRAP_SEED,
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                "course_test_questions": len(course_test),
                "course_test_status": "historically inspected; separate secondary evaluation",
            },
            "data_boundary": {
                "training": "stable seed-42 sample of original training split",
                "primary_reserve": (
                    "first 1,000 eligible validation positions from >=1400, "
                    "excluding local artifact exposure and normalized training duplicates"
                ),
                "development_exposure": "inventory frozen before prompt generation",
                "pretraining_contamination": "unknown",
                "confirmation_reserve_accessed": False,
            },
            "scorer": {
                "repo": "https://github.com/mandarjoshi90/triviaqa",
                "revision": "51b53595131828a00a1fed09cca9c87f512090e2",
                "file": "evaluation/triviaqa_evaluation.py",
                "sha256": "51785a3bc2e02a8f1ebf9db3aa18834c6a5daa5089ee5d435c99e0babf4be682",
            },
            "tokenizer": {
                "repo_id": MODEL_ID,
                "revision": MODEL_REVISION,
                "files": tokenizer_files,
            },
        }
        source_summary = {
            "archive_path_name": archive_path.name,
            "archive_bytes": ARCHIVE_BYTES,
            "archive_sha256": ARCHIVE_SHA256,
            "split_manifest_sha256": sha256_file(split_manifest_path),
            "train_file_sha256": sha256_file(split_dir / "train.jsonl"),
            "validation_file_sha256": sha256_file(split_dir / "validation.jsonl"),
            "test_file_sha256": sha256_file(split_dir / "test.jsonl"),
            "shared_documents": documents,
        }
        data_summary = {
            "training_questions": len(train_rows),
            "training_context_present": sum(bool(row["contexts"]) for row in train_rows),
            "training_lexical_alias_support": sum(row["lexical_alias_support"] for row in train_rows),
            "training_dropped_for_budget": sum(bool(row["dropped_for_budget"]) for row in train_rows),
            "training_input_tokens_min": min(row["input_tokens"] for row in train_rows),
            "training_input_tokens_max": max(row["input_tokens"] for row in train_rows),
            "training_answer_label_tokens_min": min(row["answer_label_tokens"] for row in train_rows),
            "training_answer_label_tokens_max": max(row["answer_label_tokens"] for row in train_rows),
            "reserve_questions": len(selected["reserve"]),
            "reserve_excluded_before_complete": len(selected["excluded"]),
            "reserve_exclusion_counts": selected["exclusion_counts"],
            "reserve_prompt_rows": len(reserve_prompts),
            "reserve_prompt_tokens_min": min(row["input_tokens"] for row in reserve_prompts),
            "reserve_prompt_tokens_max": max(row["input_tokens"] for row in reserve_prompts),
            "reserve_oracle_available": sum(row["oracle_available"] is True for row in reserve_prompts if row["condition"] == "oracle"),
            "reserve_alias_recall_at_1": sum(row["recall"]["1"] for row in reserve_retrieval) / len(reserve_retrieval),
            "reserve_alias_recall_at_5": sum(row["recall"]["5"] for row in reserve_retrieval) / len(reserve_retrieval),
            "reserve_alias_recall_at_10": sum(row["recall"]["10"] for row in reserve_retrieval) / len(reserve_retrieval),
            "course_test_questions": len(course_test),
            "course_test_prompt_rows": len(test_prompts),
        }
        atomic_write_json(staging / "protocol.json", protocol)
        atomic_write_json(staging / "source_summary.json", source_summary)
        atomic_write_json(staging / "data_summary.json", data_summary)
        atomic_write_json(staging / "scorer/files.json", scorer_files)
        manifest_files = {
            item.relative_to(staging).as_posix(): sha256_file(item)
            for item in sorted(staging.rglob("*"))
            if item.is_file()
        }
        manifest = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "protocol_version": protocol["protocol_version"],
            "created_for": "Qwen3 TriviaQA main 10k natural-noisy experiment",
            "files": manifest_files,
            "portable_files": [Path(path).name for path in PORTABLE_FILES],
            "counts": {
                "training": len(train_rows),
                "primary_reserve": len(selected["reserve"]),
                "course_test": len(course_test),
            },
            "hashes": {
                "training_ids": stable_hash(selected["training_ids"]),
                "reserve_ids": stable_hash(selected["reserve_ids"]),
                "reserve_prompts": reserve_prompt_fingerprint,
                "course_test_ids": stable_hash(selected["test_ids"]),
                "course_test_prompts": test_prompt_fingerprint,
                "protocol": sha256_file(staging / "protocol.json"),
            },
        }
        atomic_write_json(staging / "manifest.json", manifest)
        if bundle_dir.exists():
            shutil.rmtree(bundle_dir)
        os.replace(staging, bundle_dir)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    zip_sha = _write_deterministic_zip(bundle_dir, zip_path)
    for relative in (
        "protocol.json",
        "source_summary.json",
        "data_summary.json",
        "frozen/exposure_audit.json",
        "frozen/frozen_split.json",
    ):
        source = bundle_dir / relative
        destination = output_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    result = {
        "status": "complete",
        "bundle_directory": str(bundle_dir),
        "bundle_zip": str(zip_path),
        "bundle_zip_bytes": zip_path.stat().st_size,
        "bundle_zip_sha256": zip_sha,
        "training_questions": len(selected["training"]),
        "primary_reserve_questions": len(selected["reserve"]),
        "course_test_questions": len(course_test),
        "training_ids_sha256": stable_hash(selected["training_ids"]),
        "reserve_ids_sha256": stable_hash(selected["reserve_ids"]),
        "exposed_validation_ids": exposure["validation_exposure_count"],
        "training_text_duplicate_count": selected["training_text_duplicate_count"],
    }
    atomic_write_json(output_root / "preparation_summary.json", result)
    return result
