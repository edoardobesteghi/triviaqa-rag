"""Prepare the approved 5,000-example main TriviaQA experiment."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from triviaqa_rag.colab_finetuning import (
    ARCHIVE_BYTES,
    ARCHIVE_SHA256,
    BUNDLE_SCHEMA_VERSION,
    PACKAGE_PINS,
    SEQUENCE_BUDGET,
    ColabPreparationError,
    Chunk,
    SequenceBudgetError,
    _copy_scorer,
    _copy_tokenizer,
    _write_deterministic_zip,
    answer_aliases,
    BM25Index,
    build_answer_only_tokenization,
    build_messages,
    chunk_documents,
    chunk_has_alias,
    documents_for_question,
    load_selected_documents,
    read_jsonl,
    selection_key,
    sha256_file,
    stable_hash,
    write_jsonl,
)
from triviaqa_rag.colab_finetuning import atomic_write_json
from triviaqa_rag.colab_main import (
    CONDITIONS,
    build_evaluation_prompts,
    normalize_question_text,
)


MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
PROTOCOL_VERSION = "triviaqa-qwen3-main-5000-v1"
RUN_NAME = "qwen3-4b-instruct-2507-nf4-fp16-main-5k-balanced-evidence-v1"
TRAIN_LIMIT = 5_000
TRAIN_SEED = 42
GRADIENT_ACCUMULATION = 8
MAX_STEPS = 625
SAVE_EVERY = 5
COURSE_TEST_QUESTIONS = 318
MAX_DISTRACTORS = 4
PORTABLE_FILES = (
    "scripts/colab_qlora_main.py",
    "triviaqa_rag/colab_main_analysis.py",
    "scripts/colab_qlora_resume.py",
)


class Main5000PreparationError(ColabPreparationError):
    """Raised when the 5k experiment violates its frozen data contract."""


class EvidenceConstructionError(Main5000PreparationError):
    """Raised when a candidate cannot supply required fitted evidence."""


def _validate_question_ids(rows: list[dict], label: str) -> list[str]:
    ids = [row.get("QuestionId") for row in rows]
    if any(not isinstance(qid, str) or not qid for qid in ids):
        raise Main5000PreparationError(f"{label} has a missing question id")
    if len(ids) != len(set(ids)):
        raise Main5000PreparationError(f"{label} has duplicate question ids")
    return ids


def rank_training_candidates(
    training: list[dict],
    course_test: list[dict],
    *,
    seed: int = TRAIN_SEED,
) -> tuple[list[dict], list[dict], dict]:
    """Rank original-train questions and reject test/text duplicates."""
    _validate_question_ids(training, "training split")
    _validate_question_ids(course_test, "course test")
    test_ids = {row["QuestionId"] for row in course_test}
    test_texts = {
        normalize_question_text(row["QuestionText"]) for row in course_test
    }
    ranked = sorted(
        training,
        key=lambda row: (selection_key(row["QuestionId"], seed), row["QuestionId"]),
    )
    accepted = []
    rejected = []
    seen_training_texts: set[str] = set()
    for training_rank, question in enumerate(ranked, start=1):
        normalized = normalize_question_text(question["QuestionText"])
        if question["QuestionId"] in test_ids:
            reason = "course_test_question_id"
        elif normalized in test_texts:
            reason = "course_test_question_text"
        elif normalized in seen_training_texts:
            reason = "normalized_training_duplicate"
        else:
            reason = None
        if reason is not None:
            rejected.append(
                {
                    "question_id": question["QuestionId"],
                    "training_rank": training_rank,
                    "reason": reason,
                }
            )
            continue
        seen_training_texts.add(normalized)
        accepted.append(
            {
                "question": question,
                "training_rank": training_rank,
                "normalized_text": normalized,
            }
        )
    return accepted, rejected, {
        "training_candidates": len(training),
        "course_test_questions": len(course_test),
        "preliminary_accepted": len(accepted),
        "preliminary_rejected": len(rejected),
        "preliminary_rejection_counts": dict(
            Counter(row["reason"] for row in rejected)
        ),
    }


def _distinct_evidence(
    ranked: list,
    aliases: list[str],
) -> tuple[list, list] | None:
    support = None
    distractors = []
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    for bm25_rank, item in enumerate(ranked, start=1):
        chunk = item.chunk
        if chunk.chunk_id in seen_ids:
            continue
        normalized_text = normalize_question_text(chunk.text)
        if normalized_text in seen_texts:
            continue
        seen_ids.add(chunk.chunk_id)
        seen_texts.add(normalized_text)
        aliases_present = chunk_has_alias(chunk, aliases)
        record = {
            "chunk": chunk,
            "rank": bm25_rank,
            "score": item.score,
            "lexical_alias_hit": aliases_present,
        }
        if support is None and aliases_present:
            support = record
        elif not aliases_present and len(distractors) < MAX_DISTRACTORS:
            distractors.append(record)
        if support is not None and len(distractors) == MAX_DISTRACTORS:
            break
    if support is None:
        return None
    return [support], distractors


def _support_position(question_id: str, seed: int, count: int) -> int:
    code = stable_hash(
        {
            "question_id": question_id,
            "seed": seed,
            "purpose": "balanced-support-position",
        }
    )
    return int(code[:16], 16) % count


def build_supported_training_example(
    question: dict,
    source_index: int,
    document_text: dict[str, str],
    tokenizer,
    *,
    seed: int = TRAIN_SEED,
    max_length: int = SEQUENCE_BUDGET,
) -> dict:
    """Build one prompt with a lexical support and ranked distractors."""
    documents = documents_for_question(question, document_text)
    chunks = chunk_documents(documents)
    if not chunks:
        raise EvidenceConstructionError("no original passage chunks")
    aliases = answer_aliases(question)
    ranked = BM25Index(chunks).search(question["QuestionText"], len(chunks))
    selected = _distinct_evidence(ranked, aliases)
    if selected is None:
        raise EvidenceConstructionError("no lexical-alias support passage")
    support_items, distractor_items = selected
    if not distractor_items:
        raise EvidenceConstructionError("no distinct alias-negative distractor")
    support = support_items[0]

    fitted = None
    for count in range(len(distractor_items), 0, -1):
        chosen_distractors = distractor_items[:count]
        contexts = [
            *(("distractor", item) for item in chosen_distractors),
            ("support", support),
        ]
        position = _support_position(
            question["QuestionId"],
            seed,
            len(contexts),
        )
        support_pair = contexts.pop(-1)
        contexts.insert(position, support_pair)
        messages = build_messages(
            question["QuestionText"],
            [item["chunk"] for _role, item in contexts],
        )
        try:
            encoded = build_answer_only_tokenization(
                tokenizer,
                messages,
                question["Answer"]["Value"],
                max_length=max_length,
            )
        except SequenceBudgetError:
            continue
        fitted = (chosen_distractors, contexts, messages, encoded, position)
        break
    if fitted is None:
        raise EvidenceConstructionError(
            "support plus one distractor does not fit the token budget"
        )

    chosen_distractors, contexts, messages, encoded, position = fitted
    context_records = []
    for role, item in contexts:
        record = {
            **item["chunk"].as_record(),
            "role": role,
            "bm25_rank": item["rank"],
            "bm25_score": item["score"],
            "lexical_alias_hit": item["lexical_alias_hit"],
        }
        if role == "support" and not record["lexical_alias_hit"]:
            raise EvidenceConstructionError("support passage lost alias support")
        if role == "distractor" and record["lexical_alias_hit"]:
            raise EvidenceConstructionError("distractor contains a lexical alias")
        context_records.append(record)
    if len({row["chunk_id"] for row in context_records}) != len(context_records):
        raise EvidenceConstructionError("duplicate selected passage IDs")
    if len({normalize_question_text(row["text"]) for row in context_records}) != len(
        context_records
    ):
        raise EvidenceConstructionError("duplicate selected passage text")
    if sum(row["role"] == "support" for row in context_records) != 1:
        raise EvidenceConstructionError("training prompt lacks exactly one support")
    if sum(row["role"] == "distractor" for row in context_records) < 1:
        raise EvidenceConstructionError("training prompt lacks a fitted distractor")
    return {
        "question_id": question["QuestionId"],
        "source_split": "train",
        "source_index": source_index,
        "question": question["QuestionText"],
        "target": question["Answer"]["Value"],
        "accepted_answers": aliases,
        "arm": "gold_support_with_bm25_distractors",
        "messages": messages,
        "contexts": context_records,
        "support_position": position + 1,
        "support_chunk_id": support["chunk"].chunk_id,
        "distractor_count": len(chosen_distractors),
        "available_distractor_count": len(distractor_items),
        "bm25_ranked_chunks": len(ranked),
        "input_tokens": len(encoded["input_ids"]),
        "answer_label_tokens": sum(
            label != -100 for label in encoded["labels"]
        ),
        "prompt_sha256": stable_hash(messages),
        "fit_status": "exact_fit_with_support_and_distractor",
        "construction_policy": (
            "training-only: choose the highest-ranked lexical-alias support, "
            "then up to four deduplicated alias-negative BM25 distractors; "
            "preserve support and drop lowest-priority distractors to fit"
        ),
        "support_status": "weak lexical alias screen; not human-verified",
    }


def _answer_rows(questions: list[dict]) -> list[dict]:
    return [
        {
            "question_id": question["QuestionId"],
            "source_split": "test",
            "accepted_answers": answer_aliases(question),
            "answer_object": question["Answer"],
        }
        for question in questions
    ]


def _chunk_from_record(record: dict) -> Chunk:
    return Chunk(
        filename=record["filename"],
        title=record["title"],
        doc_source=record["doc_source"],
        doc_index=record["doc_index"],
        chunk_index=record["chunk_index"],
        start_word=record["start_word"],
        end_word=record["end_word"],
        text=record["text"],
    )


def _prompt_fingerprint(rows: list[dict]) -> str:
    return stable_hash(
        [
            {
                "question_id": row["question_id"],
                "condition": row["condition"],
                "prompt_sha256": row["prompt_sha256"],
                "rendered_prompt_sha256": row["rendered_prompt_sha256"],
            }
            for row in rows
        ]
    )


def _build_training_rows(
    *,
    archive_path: Path,
    candidates: list[dict],
    source_index_by_id: dict[str, int],
    course_test: list[dict],
    tokenizer,
) -> tuple[list[dict], list[dict], dict]:
    accepted = []
    rejected = []
    document_cache: dict[str, str] = {}
    cursor = 0
    examined = 0
    batch_size = 6_500
    while len(accepted) < TRAIN_LIMIT and cursor < len(candidates):
        batch = candidates[cursor : cursor + batch_size]
        cursor += len(batch)
        questions = [item["question"] for item in batch]
        document_cache.update(
            load_selected_documents(archive_path, questions + course_test)
        )
        for item in batch:
            examined += 1
            question = item["question"]
            try:
                example = build_supported_training_example(
                    question,
                    source_index_by_id[question["QuestionId"]],
                    document_cache,
                    tokenizer,
                )
            except EvidenceConstructionError as exc:
                rejected.append(
                    {
                        "question_id": question["QuestionId"],
                        "training_rank": item["training_rank"],
                        "reason": f"evidence_construction:{exc}",
                    }
                )
                continue
            accepted.append(example)
            if len(accepted) == TRAIN_LIMIT:
                break
    if len(accepted) != TRAIN_LIMIT:
        raise Main5000PreparationError(
            f"only {len(accepted)} supported training examples after "
            f"{cursor} ranked candidates; {TRAIN_LIMIT} required"
        )
    stats = {
        "loaded_candidate_pool": cursor,
        "candidates_examined": examined,
        "evidence_rejected": len(rejected),
        "evidence_rejection_counts": dict(
            Counter(row["reason"] for row in rejected)
        ),
    }
    return accepted, rejected, {"document_text": document_cache, **stats}


def build_main_5000_bundle(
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
        raise Main5000PreparationError("archive checksum differs from split contract")
    if archive_path.stat().st_size != ARCHIVE_BYTES:
        raise Main5000PreparationError("archive byte count differs from contract")
    if sha256_file(archive_path) != ARCHIVE_SHA256:
        raise Main5000PreparationError("archive SHA-256 differs from contract")
    for split, expected in {"train": 53_988, "validation": 7_900, "test": 318}.items():
        path = split_dir / f"{split}.jsonl"
        metadata = split_manifest["split_files"][split]
        if metadata["count"] != expected or metadata["sha256"] != sha256_file(path):
            raise Main5000PreparationError(f"{split} split hash/count changed")
    training = read_jsonl(split_dir / "train.jsonl")
    course_test = read_jsonl(split_dir / "test.jsonl")
    training_ids = _validate_question_ids(training, "training split")
    _validate_question_ids(course_test, "course test")
    candidates, preliminary_rejections, candidate_stats = rank_training_candidates(
        training,
        course_test,
    )
    source_index_by_id = {
        qid: index + 7_900 for index, qid in enumerate(training_ids)
    }

    output_root.mkdir(parents=True, exist_ok=True)
    bundle_dir = output_root / "triviaqa_colab_main_5000_bundle"
    zip_path = output_root / "triviaqa_colab_main_5000_bundle.zip"
    if bundle_dir.exists() and any(bundle_dir.iterdir()) and not overwrite:
        raise Main5000PreparationError(
            f"bundle directory already exists: {bundle_dir}"
        )
    staging = Path(tempfile.mkdtemp(prefix="triviaqa-main-5000-", dir=output_root))
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_dir,
            trust_remote_code=False,
            use_fast=True,
        )
        if tokenizer.eos_token_id is None:
            raise Main5000PreparationError("tokenizer has no EOS token")
        train_rows, evidence_rejections, build_stats = _build_training_rows(
            archive_path=archive_path,
            candidates=candidates,
            source_index_by_id=source_index_by_id,
            course_test=course_test,
            tokenizer=tokenizer,
        )
        document_text = build_stats.pop("document_text")
        for row in train_rows:
            contexts = row["contexts"]
            aliases = row["accepted_answers"]
            support = [item for item in contexts if item["role"] == "support"]
            distractors = [item for item in contexts if item["role"] == "distractor"]
            if (
                len(support) != 1
                or not chunk_has_alias(_chunk_from_record(support[0]), aliases)
                or not 1 <= len(distractors) <= MAX_DISTRACTORS
                or any(
                    chunk_has_alias(_chunk_from_record(item), aliases)
                    for item in distractors
                )
            ):
                raise Main5000PreparationError(
                    f"serialized evidence validation failed: {row['question_id']}"
                )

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
                row["evaluation_versions"] = ["base", "pilot_1k", "main_5k"]
            test_prompts.extend(prompt_rows)
            test_retrieval.append(diagnostic)
        if len(test_prompts) != COURSE_TEST_QUESTIONS * len(CONDITIONS):
            raise Main5000PreparationError("course-test prompt matrix size mismatch")

        write_jsonl(staging / "train_examples.jsonl", train_rows)
        write_jsonl(staging / "course_test_prompts.jsonl", test_prompts)
        write_jsonl(staging / "course_test_answers.jsonl", _answer_rows(course_test))
        write_jsonl(staging / "course_test_retrieval.jsonl", test_retrieval)
        shutil.copy2(
            project_root / "triviaqa_rag/colab_finetuning.py",
            staging / "colab_finetuning.py",
        )
        for relative in PORTABLE_FILES:
            source = project_root / relative
            if not source.is_file():
                raise Main5000PreparationError(f"portable script missing: {relative}")
            shutil.copy2(source, staging / source.name)
        scorer_files = _copy_scorer(project_root, staging / "scorer")
        tokenizer_files = _copy_tokenizer(tokenizer_dir, staging / "tokenizer")

        train_ids = [row["question_id"] for row in train_rows]
        test_ids = [row["QuestionId"] for row in course_test]
        train_texts = {
            normalize_question_text(row["question"]) for row in train_rows
        }
        test_texts = {
            normalize_question_text(row["QuestionText"]) for row in course_test
        }
        if set(train_ids) & set(test_ids) or train_texts & test_texts:
            raise Main5000PreparationError("training and course test overlap")
        support_positions = Counter(row["support_position"] for row in train_rows)
        distractor_counts = Counter(row["distractor_count"] for row in train_rows)
        context_rejections = preliminary_rejections + evidence_rejections
        frozen_selection = {
            "schema_version": 1,
            "protocol_version": PROTOCOL_VERSION,
            "seed": TRAIN_SEED,
            "training_limit": TRAIN_LIMIT,
            "gradient_accumulation": GRADIENT_ACCUMULATION,
            "max_steps": MAX_STEPS,
            "training_ids": train_ids,
            "training_source_indices": [
                row["source_index"] for row in train_rows
            ],
            "training_ids_sha256": stable_hash(train_ids),
            "course_test_ids": test_ids,
            "course_test_ids_sha256": stable_hash(test_ids),
            "candidate_counts": candidate_stats,
            "construction_stats": build_stats,
            "rejections": context_rejections,
            "rejection_counts": dict(
                Counter(row["reason"] for row in context_rejections)
            ),
            "support_position_distribution": {
                str(key): value for key, value in sorted(support_positions.items())
            },
            "distractor_count_distribution": {
                str(key): value for key, value in sorted(distractor_counts.items())
            },
            "description": (
                "lexical support and distractor construction uses original "
                "passages only; training-only support selection uses aliases"
            ),
        }
        data_summary = {
            "training_questions": len(train_rows),
            "training_source_documents": len(
                {
                    context["filename"]
                    for row in train_rows
                    for context in row["contexts"]
                }
            ),
            "support_position_distribution": frozen_selection[
                "support_position_distribution"
            ],
            "distractor_count_distribution": frozen_selection[
                "distractor_count_distribution"
            ],
            "input_tokens_min": min(row["input_tokens"] for row in train_rows),
            "input_tokens_max": max(row["input_tokens"] for row in train_rows),
            "answer_label_tokens_min": min(
                row["answer_label_tokens"] for row in train_rows
            ),
            "answer_label_tokens_max": max(
                row["answer_label_tokens"] for row in train_rows
            ),
            "course_test_questions": len(course_test),
            "course_test_prompt_rows": len(test_prompts),
            "course_test_conditions": list(CONDITIONS),
            "evaluation_versions": ["base", "pilot_1k", "main_5k"],
            "expected_evaluation_rows": 318 * 3 * 3,
        }
        protocol = {
            "schema_version": 1,
            "protocol_version": PROTOCOL_VERSION,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "training": {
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
                "lora_target_modules": [
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
                "quantization": "nf4_double_quant",
                "fp16": True,
                "schedule": "constant",
                "optimizer": "adamw_torch",
                "sequence_budget": SEQUENCE_BUDGET,
            },
            "training_context": {
                "name": "gold_support_with_bm25_distractors",
                "max_distractors": MAX_DISTRACTORS,
                "minimum_support": 1,
                "minimum_distractors": 1,
                "support_selection": (
                    "training-only highest-ranked normalized official-alias hit"
                ),
                "support_position": (
                    "deterministic from question ID and seed after token fitting"
                ),
                "distractor_policy": (
                    "highest-ranked distinct alias-negative BM25 chunks; "
                    "drop lowest-priority distractors first for token fit"
                ),
                "interpretation": (
                    "lexical alias presence is not human-verified sufficiency "
                    "or irrelevance; this is not RAFT rationale training"
                ),
            },
            "package_pins": PACKAGE_PINS,
            "evaluation": {
                "conditions": list(CONDITIONS),
                "versions": ["base", "pilot_1k", "main_5k"],
                "questions": COURSE_TEST_QUESTIONS,
                "maximum_new_tokens": 24,
                "decoding": "greedy",
                "bootstrap_seed": 20_261_108,
                "bootstrap_resamples": 2_000,
                "course_test_status": (
                    "historically inspected and reused; not untouched confirmation"
                ),
                "rag": "query-only BM25 top5; aliases are not used to select passages",
                "oracle": "explicitly gold-alias-guided context",
                "comparison_confound": (
                    "pilot_1k uses natural top5 BM25 contexts while main_5k "
                    "uses gold-support/distractor construction; the comparison "
                    "does not isolate training-set size"
                ),
            },
            "data_boundary": {
                "training": "original training split only",
                "course_test": "verified-wikipedia-dev, 318 questions in order",
                "validation_reserve_accessed": False,
                "pretraining_contamination": "unknown",
            },
            "historical_pilot": {
                "run_name": "qwen3-4b-instruct-2507-nf4-fp16-pilot-v1",
                "run_fingerprint": (
                    "d8da302fe29fee5db17835dc4f68195662ca06960b51f16378e249af015bf17f"
                ),
                "adapter_config_sha256": (
                    "41579ad71d6a8f3e8084ca6147db14ee5294005802b665a33488b44dfe98d33b"
                ),
                "adapter_model_sha256": (
                    "a78ea5a8eb1d67ca29df65fae0c41910c97e26212e45b79b72a5466ef7e4b503"
                ),
                "training_context": "historical natural top5 BM25 contexts",
            },
            "scorer": {
                "repo": "https://github.com/mandarjoshi90/triviaqa",
                "revision": "51b53595131828a00a1fed09cca9c87f512090e2",
                "file": "evaluation/triviaqa_evaluation.py",
                "sha256": (
                    "51785a3bc2e02a8f1ebf9db3aa18834c6a5daa5089ee5d435c99e0babf4be682"
                ),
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
        }
        atomic_write_json(staging / "protocol.json", protocol)
        atomic_write_json(staging / "source_summary.json", source_summary)
        atomic_write_json(staging / "data_summary.json", data_summary)
        atomic_write_json(staging / "frozen_selection.json", frozen_selection)
        atomic_write_json(staging / "scorer/files.json", scorer_files)
        manifest_files = {
            item.relative_to(staging).as_posix(): sha256_file(item)
            for item in sorted(staging.rglob("*"))
            if item.is_file()
        }
        manifest = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "protocol_version": PROTOCOL_VERSION,
            "created_for": "Qwen3 TriviaQA approved main 5k experiment",
            "files": manifest_files,
            "portable_files": [Path(path).name for path in PORTABLE_FILES],
            "counts": {
                "training": len(train_rows),
                "course_test": len(course_test),
            },
            "hashes": {
                "training_ids": stable_hash(train_ids),
                "training_prompts": stable_hash(
                    [row["prompt_sha256"] for row in train_rows]
                ),
                "course_test_ids": stable_hash(test_ids),
                "course_test_prompts": _prompt_fingerprint(test_prompts),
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
        "frozen_selection.json",
    ):
        source = bundle_dir / relative
        destination = output_root / relative
        shutil.copy2(source, destination)
    result = {
        "status": "complete",
        "bundle_directory": str(bundle_dir),
        "bundle_zip": str(zip_path),
        "bundle_zip_bytes": zip_path.stat().st_size,
        "bundle_zip_sha256": zip_sha,
        "training_questions": len(train_rows),
        "course_test_questions": len(course_test),
        "training_ids_sha256": stable_hash(
            [row["question_id"] for row in train_rows]
        ),
        "course_test_ids_sha256": stable_hash(
            [row["QuestionId"] for row in course_test]
        ),
        "candidate_counts": candidate_stats,
        "construction_stats": build_stats,
    }
    atomic_write_json(output_root / "preparation_summary.json", result)
    return result
