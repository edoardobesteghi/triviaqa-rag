#!/usr/bin/env python3
"""Run the approved 5k-row TriviaQA QLoRA experiment."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
for import_root in (SCRIPT_DIR, SCRIPT_DIR.parent, SCRIPT_DIR / "scorer"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

try:
    from colab_finetuning import (
        atomic_write_json,
        build_answer_only_tokenization,
        clean_prediction,
        read_jsonl,
        sha256_file,
        stable_hash,
        verify_manifest_files,
    )
    from colab_main_analysis import (
        CONDITIONS,
        analyze_main_results,
    )
    from colab_qlora_resume import (
        append_jsonl,
        assert_training_runtime,
        build_trainer,
        checkpoint_diagnostics,
        collect_package_versions,
        copy_file_atomic,
        LEARNING_RATE,
        LORA_ALPHA,
        LORA_DROPOUT,
        LORA_RANK,
        load_quantized_adapter_model,
        MAX_NEW_TOKENS,
        prepare_run_config,
        quarantine_rejected,
        read_jsonl_repair_tail,
        resolve_model_config,
        save_and_verify_adapter,
        SEED,
        SEQUENCE_BUDGET,
        select_checkpoint,
        utc_now,
        verify_complete_run,
        verify_persistent_run_dir,
        write_run_state,
    )
except ImportError:
    from triviaqa_rag.colab_finetuning import (
        atomic_write_json,
        build_answer_only_tokenization,
        clean_prediction,
        read_jsonl,
        sha256_file,
        stable_hash,
        verify_manifest_files,
    )
    from triviaqa_rag.colab_main_analysis import (
        CONDITIONS,
        analyze_main_results,
    )
    from scripts.colab_qlora_resume import (
        append_jsonl,
        assert_training_runtime,
        build_trainer,
        checkpoint_diagnostics,
        collect_package_versions,
        copy_file_atomic,
        LEARNING_RATE,
        LORA_ALPHA,
        LORA_DROPOUT,
        LORA_RANK,
        load_quantized_adapter_model,
        MAX_NEW_TOKENS,
        prepare_run_config,
        quarantine_rejected,
        read_jsonl_repair_tail,
        resolve_model_config,
        save_and_verify_adapter,
        SEED,
        SEQUENCE_BUDGET,
        select_checkpoint,
        utc_now,
        verify_complete_run,
        verify_persistent_run_dir,
        write_run_state,
    )


MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
MAIN_RUN_NAME = "qwen3-4b-instruct-2507-nf4-fp16-main-5k-balanced-evidence-v1"
PROTOCOL_VERSION = "triviaqa-qwen3-main-5000-v1"
TRAIN_ROWS = 5_000
MAX_STEPS = 625
EVAL_QUESTIONS = 318
GRADIENT_ACCUMULATION = 8
SAVE_EVERY = 5
BOOTSTRAP_RESAMPLES = 2_000
BOOTSTRAP_SEED = 20_261_108
EVAL_VERSIONS = ("base", "pilot_1k", "main_5k")
PAIR_VERSIONS = {
    "base_vs_pilot_1k": ("base", "pilot_1k"),
    "base_vs_main_5k": ("base", "main_5k"),
    "pilot_vs_main_5k": ("pilot_1k", "main_5k"),
}
PILOT_RUN_NAME = "qwen3-4b-instruct-2507-nf4-fp16-pilot-v1"
PILOT_RUN_FINGERPRINT = (
    "d8da302fe29fee5db17835dc4f68195662ca06960b51f16378e249af015bf17f"
)
PILOT_ADAPTER_CONFIG_SHA256 = (
    "41579ad71d6a8f3e8084ca6147db14ee5294005802b665a33488b44dfe98d33b"
)
PILOT_ADAPTER_MODEL_SHA256 = (
    "a78ea5a8eb1d67ca29df65fae0c41910c97e26212e45b79b72a5466ef7e4b503"
)
LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
COMPLETE_FILES = (
    "run_config.json",
    "input/triviaqa_colab_main_bundle.zip",
    "metrics/training.json",
    "course_test_analysis.json",
    "course_test_comparison.json",
    "course_test_metrics.csv",
    "course_test_paired.csv",
    *(
        f"metrics/course_test_{version}.json"
        for version in EVAL_VERSIONS
    ),
    "adapter/adapter_config.json",
    "adapter/adapter_model.safetensors",
    "adapter_manifest.json",
    f"checkpoints/checkpoint-{MAX_STEPS}/COMPLETE.json",
    f"checkpoints/checkpoint-{MAX_STEPS}/amp_progress.json",
    f"checkpoints/checkpoint-{MAX_STEPS}/checkpoint_manifest.json",
    f"checkpoints/checkpoint-{MAX_STEPS}/trainer_state.json",
    *(
        f"predictions/course_test/{version}/{condition}.jsonl"
        for version in EVAL_VERSIONS
        for condition in CONDITIONS
    ),
)


class MainRunError(RuntimeError):
    """Raised when the persisted main run no longer matches its inputs."""


def require(value: bool, message: str) -> None:
    if not value:
        raise MainRunError(message)


def load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"{path} is not a JSON object")
    return value


def prompt_matrix(path: Path, expected_split: str) -> list[dict]:
    rows = read_jsonl(path)
    grouped: dict[str, dict[str, dict]] = {}
    for row in rows:
        require(row.get("source_split") == expected_split, f"wrong split in {path}")
        require(row.get("condition") in CONDITIONS, f"unsupported condition in {path}")
        require(
            isinstance(row.get("rendered_prompt"), str) and row["rendered_prompt"],
            f"rendered prompt missing in {path}",
        )
        require(
            row.get("rendered_prompt_sha256") == stable_hash(row["rendered_prompt"]),
            f"rendered prompt hash mismatch in {path}",
        )
        qid = row["question_id"]
        condition = row["condition"]
        grouped.setdefault(qid, {})
        require(condition not in grouped[qid], f"duplicate prompt row: {qid} {condition}")
        grouped[qid][condition] = row
    for qid, conditions in grouped.items():
        require(set(conditions) == set(CONDITIONS), f"condition matrix incomplete: {qid}")
    ordered = sorted(rows, key=lambda row: (row["source_index"], CONDITIONS.index(row["condition"])))
    return ordered


def validate_bundle(bundle_dir: Path, bundle_zip: Path) -> dict:
    manifest = verify_manifest_files(bundle_dir)
    protocol = load_json(bundle_dir / "protocol.json")
    counts = manifest.get("counts")
    require(
        counts == {
            "training": TRAIN_ROWS,
            "course_test": 318,
        },
        "main bundle counts changed",
    )
    require(manifest.get("portable_files") == [
        "colab_qlora_main.py",
        "colab_main_analysis.py",
        "colab_qlora_resume.py",
    ], "main portable-file inventory changed")
    require(protocol["model_id"] == MODEL_ID, "bundle model mismatch")
    require(protocol["model_revision"] == MODEL_REVISION, "bundle revision mismatch")
    require(protocol["protocol_version"] == PROTOCOL_VERSION, "bundle protocol mismatch")
    require(protocol["training"]["rows"] == TRAIN_ROWS, "bundle training count mismatch")
    require(protocol["training"]["max_steps"] == MAX_STEPS, "bundle max_steps mismatch")
    require(protocol["evaluation"]["questions"] == EVAL_QUESTIONS, "test count mismatch")
    require(protocol["evaluation"]["conditions"] == list(CONDITIONS), "condition contract changed")
    require(
        protocol["evaluation"]["versions"] == list(EVAL_VERSIONS),
        "evaluation version contract changed",
    )
    training = read_jsonl(bundle_dir / "train_examples.jsonl")
    require(len(training) == TRAIN_ROWS, "training row count mismatch")
    require(len({row["question_id"] for row in training}) == TRAIN_ROWS, "training IDs not unique")
    for row in training:
        contexts = row.get("contexts")
        require(isinstance(contexts, list) and contexts, "training evidence missing")
        support_positions = [
            index
            for index, context in enumerate(contexts, start=1)
            if context.get("role") == "support"
        ]
        require(len(support_positions) == 1, "training support count changed")
        require(
            support_positions[0] == row.get("support_position"),
            "training support position changed",
        )
        require(
            1
            <= sum(context.get("role") == "distractor" for context in contexts)
            <= 4,
            "training distractor count changed",
        )
        require(
            len({context.get("chunk_id") for context in contexts}) == len(contexts),
            "training evidence IDs are not unique",
        )
        require(
            row.get("prompt_sha256") == stable_hash(row["messages"]),
            "training prompt hash changed",
        )
    return {
        "manifest": manifest,
        "protocol": protocol,
        "training": training,
        "zip_sha256": sha256_file(bundle_zip),
    }


def load_course_test_data(bundle_dir: Path) -> dict:
    prompts = prompt_matrix(bundle_dir / "course_test_prompts.jsonl", "test")
    answers = read_jsonl(bundle_dir / "course_test_answers.jsonl")
    retrieval = read_jsonl(bundle_dir / "course_test_retrieval.jsonl")
    require(len(prompts) == 318 * 3, "course-test prompt matrix size mismatch")
    require(len(answers) == 318, "course-test answer count mismatch")
    require(len(retrieval) == 318, "course-test retrieval count mismatch")
    return {"prompts": prompts, "answers": answers, "retrieval": retrieval}


def main_inputs(
    *,
    bundle: dict,
    model_config_sha256: str,
    package_versions: dict[str, str],
) -> dict:
    protocol = bundle["protocol"]
    return {
        "schema_version": 1,
        "run_name": MAIN_RUN_NAME,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_config_sha256": model_config_sha256,
        "bundle_sha256": bundle["zip_sha256"],
        "protocol_sha256": bundle["manifest"]["hashes"]["protocol"],
        "train_ids_sha256": bundle["manifest"]["hashes"]["training_ids"],
        "prompt_set_sha256": bundle["manifest"]["hashes"]["course_test_prompts"],
        "package_versions": package_versions,
        "arm": "gold_support_with_bm25_distractors",
        "seed": SEED,
        "settings": {
            "profile": "main_5k",
            "run_name": MAIN_RUN_NAME,
            "train_examples": TRAIN_ROWS,
            "selected_train_examples": TRAIN_ROWS,
            "eval_questions": EVAL_QUESTIONS,
            "gradient_accumulation": GRADIENT_ACCUMULATION,
            "microbatch_size": 1,
            "max_steps": MAX_STEPS,
            "save_every": SAVE_EVERY,
            "minimum_successful_updates": 1,
            "sequence_budget": SEQUENCE_BUDGET,
            "learning_rate": LEARNING_RATE,
            "lora_rank": LORA_RANK,
            "lora_alpha": LORA_ALPHA,
            "lora_dropout": LORA_DROPOUT,
            "lora_target_modules": list(LORA_TARGET_MODULES),
            "optimizer": "adamw_torch",
            "scheduler": "constant",
            "fp16": True,
            "quantization": "nf4_double_quant",
            "greedy_decoding": True,
            "max_new_tokens": MAX_NEW_TOKENS,
            "save_only_model": False,
            "ignore_data_skip": False,
            "native_save_total_limit": None,
            "fresh_adapter_from_base": True,
            "conditions": list(CONDITIONS),
            "evaluation_versions": list(EVAL_VERSIONS),
            "course_test_questions": EVAL_QUESTIONS,
            "training_context": "gold_support_with_bm25_distractors",
            "pilot_run_fingerprint": PILOT_RUN_FINGERPRINT,
            "pilot_adapter_config_sha256": PILOT_ADAPTER_CONFIG_SHA256,
            "pilot_adapter_model_sha256": PILOT_ADAPTER_MODEL_SHA256,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        },
    }


def tokenized_training_rows(bundle: dict, tokenizer) -> list[dict]:
    features = []
    for source in bundle["training"]:
        contexts = source.get("contexts")
        require(isinstance(contexts, list) and contexts, "training evidence missing")
        support_positions = [
            index
            for index, context in enumerate(contexts, start=1)
            if context.get("role") == "support"
        ]
        require(len(support_positions) == 1, "training support count changed")
        require(
            support_positions[0] == source.get("support_position"),
            "training support position changed",
        )
        require(
            1
            <= sum(context.get("role") == "distractor" for context in contexts)
            <= 4,
            "training distractor count changed",
        )
        require(
            source.get("prompt_sha256") == stable_hash(source["messages"]),
            f"training prompt hash changed: {source['question_id']}",
        )
        encoded = build_answer_only_tokenization(
            tokenizer,
            source["messages"],
            source["target"],
            max_length=SEQUENCE_BUDGET,
        )
        require(
            len(encoded["input_ids"]) == source["input_tokens"],
            f"training token count changed: {source['question_id']}",
        )
        require(
            sum(label != -100 for label in encoded["labels"])
            == source["answer_label_tokens"],
            f"training answer-label count changed: {source['question_id']}",
        )
        features.append(
            {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
                "labels": encoded["labels"],
            }
        )
    return features


def validate_final_training_progress(progress: dict) -> dict:
    successful = progress.get("successful_updates")
    skipped = progress.get("skipped_updates")
    require(
        type(successful) is int
        and type(skipped) is int
        and successful >= 1
        and skipped >= 0
        and successful + skipped == MAX_STEPS,
        "final checkpoint does not record the fixed progress contract",
    )
    return progress


def validate_prediction_rows(
    rows: list[dict],
    *,
    version: str,
    prompts: list[dict],
    fingerprint: str,
) -> dict[tuple[str, str], dict]:
    expected = {
        (row["question_id"], row["condition"]): row for row in prompts
    }
    completed = {}
    for row in rows:
        key = (row.get("question_id"), row.get("condition"))
        require(key in expected, f"{version} unexpected prediction row: {key}")
        require(key not in completed, f"{version} duplicate prediction row: {key}")
        require(row.get("version") == version, f"{version} label mismatch: {key}")
        require(
            row.get("run_fingerprint") == fingerprint,
            f"{version} stale or missing run fingerprint: {key}",
        )
        require(row.get("error") is None, f"{version} prediction has error: {key}")
        require(
            row.get("prompt_sha256") == expected[key]["prompt_sha256"],
            f"{version} prompt hash mismatch: {key}",
        )
        completed[key] = row
    return completed


def read_predictions(
    path: Path,
    version: str,
    prompts: list[dict],
    fingerprint: str,
) -> dict[tuple[str, str], dict]:
    return validate_prediction_rows(
        read_jsonl_repair_tail(path),
        version=version,
        prompts=prompts,
        fingerprint=fingerprint,
    )


def load_verified_adapter(model, adapter_dir: Path) -> None:
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    loaded = load_file(adapter_dir / "adapter_model.safetensors")
    set_peft_model_state_dict(model, loaded)
    current = get_peft_model_state_dict(model)
    require(bool(current), "loaded PEFT adapter state is empty")
    require(
        set(loaded) == set(current),
        "loaded PEFT adapter keys do not match the model",
    )
    require(
        all(torch.equal(loaded[key], current[key].detach().cpu()) for key in loaded),
        "loaded PEFT adapter tensors do not match the model state",
    )


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_version(
    *,
    model,
    tokenizer,
    version: str,
    adapter_dir: Path | None,
    label: str,
    namespace: str,
    prompts: list[dict],
    run_dir: Path,
    fingerprint: str,
) -> list[dict]:
    import torch

    expected = {
        (row["question_id"], row["condition"]): row for row in prompts
    }
    completed = {}
    for condition in CONDITIONS:
        condition_prompts = [row for row in prompts if row["condition"] == condition]
        path = run_dir / "predictions" / namespace / version / f"{condition}.jsonl"
        completed.update(
            read_predictions(
                path,
                version,
                condition_prompts,
                fingerprint,
            )
        )
    progress_path = run_dir / f"evaluation_progress_{namespace}_{version}.json"
    started = time.perf_counter()
    initial_successes = len(completed)
    model.eval()
    model.config.use_cache = True
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if version == "base":
        context = model.disable_adapter()
    else:
        require(adapter_dir is not None, f"{version} adapter path is missing")
        require(
            (adapter_dir / "adapter_model.safetensors").is_file(),
            f"{version} adapter weights are missing",
        )
        load_verified_adapter(model, adapter_dir)
        context = nullcontext()
    if torch.cuda.is_available() and hasattr(torch.cuda, "reset_peak_memory_stats"):
        torch.cuda.reset_peak_memory_stats()
    with context, torch.inference_mode():
        for index, prompt in enumerate(prompts, start=1):
            key = (prompt["question_id"], prompt["condition"])
            if key in completed:
                continue
            rendered = prompt.get("rendered_prompt")
            require(
                isinstance(rendered, str) and rendered,
                f"{label} rendered prompt missing: {key}",
            )
            require(
                prompt.get("rendered_prompt_sha256") == stable_hash(rendered),
                f"{label} rendered prompt hash mismatch: {key}",
            )
            encoded = tokenizer(
                rendered,
                return_tensors="pt",
                add_special_tokens=False,
            )
            require(
                encoded["input_ids"].shape[-1] == prompt["input_tokens"],
                f"{label} input token count changed: {key}",
            )
            encoded = {name: value.to("cuda") for name, value in encoded.items()}
            question_started = time.perf_counter()
            try:
                generated = model.generate(
                    **encoded,
                    do_sample=False,
                    max_new_tokens=MAX_NEW_TOKENS,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            except Exception as exc:
                append_jsonl(
                    run_dir / f"evaluation_errors_{version}.jsonl",
                    {
                        "question_id": prompt["question_id"],
                        "condition": prompt["condition"],
                        "version": version,
                        "prompt_sha256": prompt["prompt_sha256"],
                        "error": str(exc),
                        "at_utc": utc_now(),
                    },
                )
                raise
            input_tokens = int(encoded["input_ids"].shape[-1])
            raw = tokenizer.decode(
                generated[0, input_tokens:],
                skip_special_tokens=True,
            )
            prediction = clean_prediction(raw)
            row = {
                "schema_version": 1,
                "question_id": prompt["question_id"],
                "source_index": prompt["source_index"],
                "condition": prompt["condition"],
                "version": version,
                "prediction": prediction,
                "prediction_raw": raw,
                "prompt_sha256": prompt["prompt_sha256"],
                "input_tokens": input_tokens,
                "generated_tokens": int(generated.shape[-1] - input_tokens),
                "seconds": time.perf_counter() - question_started,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "run_fingerprint": fingerprint,
                "error": None,
            }
            append_jsonl(
                run_dir
                / "predictions"
                / namespace
                / version
                / f"{prompt['condition']}.jsonl",
                row,
            )
            completed[key] = row
            elapsed = time.perf_counter() - started
            newly_completed = len(completed) - initial_successes
            rate = newly_completed / elapsed if elapsed else 0
            remaining = len(prompts) - len(completed)
            atomic_write_json(
                progress_path,
                {
                    "version": version,
                    "total": len(prompts),
                    "completed": len(completed),
                    "successful_this_session": newly_completed,
                    "rows_per_second_this_session": rate,
                    "eta_seconds": remaining / rate if rate else None,
                    "updated_at_utc": utc_now(),
                },
            )
            if index % 25 == 0:
                print(
                    json.dumps(
                        {
                            "evaluation": version,
                            "completed": len(completed),
                            "total": len(prompts),
                            "eta_seconds": remaining / rate if rate else None,
                        }
                    ),
                    flush=True,
                )
    completed = {}
    for condition in CONDITIONS:
        path = (
            run_dir
            / "predictions"
            / namespace
            / version
            / f"{condition}.jsonl"
        )
        if not path.is_file():
            raise MainRunError(f"missing predictions file: {path}")
        completed.update(
            read_predictions(
                path,
                version,
                [row for row in prompts if row["condition"] == condition],
                fingerprint,
            )
        )
    require(set(completed) == set(expected), f"{version} prediction matrix incomplete")
    return [completed[key] for key in expected]


def combine_course_test_analyses(
    *,
    analyses: dict[str, dict],
    retrieval_metrics: dict,
    fingerprint: str,
) -> dict:
    """Combine base versus adapters and pilot versus main without rescoring."""
    version_metrics = {
        "base": analyses["base_vs_pilot_1k"]["metrics"]["base"],
        "pilot_1k": analyses["base_vs_pilot_1k"]["metrics"]["adapted"],
        "main_5k": analyses["base_vs_main_5k"]["metrics"]["adapted"],
    }
    return {
        "schema_version": 1,
        "status": "complete",
        "run_fingerprint": fingerprint,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "arm": "gold_support_with_bm25_distractors",
        "questions": EVAL_QUESTIONS,
        "conditions": list(CONDITIONS),
        "versions": list(EVAL_VERSIONS),
        "version_metrics": version_metrics,
        "pairwise": analyses,
        "retrieval": retrieval_metrics,
        "evaluation_exposure": (
            "all 318 course-test questions were historically inspected; "
            "this is reused evaluation, not untouched confirmation"
        ),
        "comparison_confound": (
            "pilot_1k used historical natural top-five BM25 contexts; "
            "main_5k uses gold-selected support plus BM25 distractors, so "
            "the comparison does not isolate training-set size"
        ),
        "uncertainty_note": (
            "Question-level paired bootstrap intervals describe evaluation "
            "uncertainty for one saved model per version; they do not measure "
            "training-seed variability."
        ),
    }


def as_pair_role(rows: list[dict], role: str) -> list[dict]:
    """Analyze saved versions through the existing base/adapted pair API."""
    return [
        {**row, "source_version": row["version"], "version": role}
        for row in rows
    ]


def write_course_test_tables(
    run_dir: Path,
    *,
    analysis: dict,
    rows_by_version: dict[str, list[dict]],
) -> None:
    metric_rows = []
    for version in EVAL_VERSIONS:
        for condition in CONDITIONS:
            metric = analysis["version_metrics"][version][condition]
            costs = analysis["version_metrics"][version]["costs"][condition]
            metric_rows.append(
                {
                    "version": version,
                    "condition": condition,
                    "exact_match": metric["exact_match"],
                    "f1": metric["f1"],
                    "generation_seconds": costs["generation_seconds"],
                    "input_tokens": costs["input_tokens"],
                    "generated_tokens": costs["generated_tokens"],
                    "peak_allocated_gib_max": costs["peak_allocated_gib_max"],
                }
            )
    write_csv(
        run_dir / "course_test_metrics.csv",
        [
            "version",
            "condition",
            "exact_match",
            "f1",
            "generation_seconds",
            "input_tokens",
            "generated_tokens",
            "peak_allocated_gib_max",
        ],
        metric_rows,
    )
    indexed = {
        version: {
            (row["question_id"], row["condition"]): row
            for row in rows
        }
        for version, rows in rows_by_version.items()
    }
    paired_rows = []
    for pair_name, pair in analysis["pairwise"].items():
        left_name, right_name = PAIR_VERSIONS[pair_name]
        for condition in CONDITIONS:
            qids = sorted(
                qid
                for qid, row_condition in indexed[left_name]
                if row_condition == condition
            )
            for qid in qids:
                left_score = pair["metrics"]["base"][condition]["per_question"][qid]
                right_score = pair["metrics"]["adapted"][condition]["per_question"][qid]
                paired_rows.append(
                    {
                        "pair": pair_name,
                        "question_id": qid,
                        "condition": condition,
                        "left_version": left_name,
                        "right_version": right_name,
                        "left_prediction": indexed[left_name][(qid, condition)][
                            "prediction"
                        ],
                        "right_prediction": indexed[right_name][(qid, condition)][
                            "prediction"
                        ],
                        "left_em": left_score["exact_match"],
                        "right_em": right_score["exact_match"],
                        "left_f1": left_score["f1"],
                        "right_f1": right_score["f1"],
                        "transition": (
                            "both_correct"
                            if left_score["exact_match"]
                            and right_score["exact_match"]
                            else "gained"
                            if right_score["exact_match"]
                            else "lost"
                            if left_score["exact_match"]
                            else "both_incorrect"
                        ),
                    }
                )
    write_csv(
        run_dir / "course_test_paired.csv",
        [
            "pair",
            "question_id",
            "condition",
            "left_version",
            "right_version",
            "left_prediction",
            "right_prediction",
            "left_em",
            "right_em",
            "left_f1",
            "right_f1",
            "transition",
        ],
        paired_rows,
    )


def complete_marker(
    run_dir: Path,
    *,
    fingerprint: str,
    label: str,
    files: tuple[str, ...],
) -> dict:
    marker = {
        "status": "complete",
        "label": label,
        "fingerprint": fingerprint,
        "completed_at_utc": utc_now(),
        "files": {relative: sha256_file(run_dir / relative) for relative in files},
    }
    atomic_write_json(run_dir / f"{label.upper()}.json", marker)
    return marker


def verify_marker(path: Path, fingerprint: str) -> dict:
    marker = load_json(path)
    require(marker.get("status") == "complete", f"{path.name} is not complete")
    require(marker.get("fingerprint") == fingerprint, f"{path.name} fingerprint mismatch")
    files = marker.get("files")
    require(isinstance(files, dict) and files, f"{path.name} has no artifact inventory")
    root = path.parent
    for relative, expected in files.items():
        item = (root / relative).resolve()
        require(
            item.is_relative_to(root.resolve()) and item.is_file(),
            f"{path.name} artifact missing: {relative}",
        )
        require(
            sha256_file(item) == expected,
            f"{path.name} artifact changed: {relative}",
        )
    return marker


def verify_pilot_adapter(pilot_run_dir: Path) -> dict:
    """Fail before a main run write if the historical adapter is unusable."""
    config_path = pilot_run_dir / "run_config.json"
    adapter_dir = pilot_run_dir / "adapter"
    adapter_config = adapter_dir / "adapter_config.json"
    adapter_model = adapter_dir / "adapter_model.safetensors"
    missing = [
        str(path)
        for path in (config_path, adapter_config, adapter_model)
        if not path.is_file()
    ]
    if missing:
        raise MainRunError(
            "historical pilot adapter is missing: " + ", ".join(missing)
        )
    require(
        sha256_file(adapter_config) == PILOT_ADAPTER_CONFIG_SHA256,
        "historical pilot adapter config hash changed",
    )
    require(
        sha256_file(adapter_model) == PILOT_ADAPTER_MODEL_SHA256,
        "historical pilot adapter model hash changed",
    )
    config = load_json(adapter_config)
    require(
        config.get("base_model_name_or_path") == MODEL_ID,
        "historical pilot base model changed",
    )
    require(config.get("r") == LORA_RANK, "historical pilot LoRA rank changed")
    require(config.get("lora_alpha") == LORA_ALPHA, "historical pilot LoRA alpha changed")
    require(
        config.get("lora_dropout") == LORA_DROPOUT,
        "historical pilot LoRA dropout changed",
    )
    require(
        set(config.get("target_modules") or []) == set(LORA_TARGET_MODULES),
        "historical pilot LoRA targets changed",
    )
    marker = verify_complete_run(pilot_run_dir, PILOT_RUN_FINGERPRINT)
    run_config = load_json(config_path)
    fingerprint_inputs = run_config.get("fingerprint_inputs") or {}
    settings = fingerprint_inputs.get("settings") or {}
    require(
        run_config.get("fingerprint") == PILOT_RUN_FINGERPRINT,
        "historical pilot fingerprint changed",
    )
    require(
        fingerprint_inputs.get("model_revision") == MODEL_REVISION,
        "historical pilot model revision changed",
    )
    require(
        settings.get("profile") == "pilot"
        and settings.get("selected_train_examples") == 1_000
        and settings.get("max_steps") == 125,
        "historical pilot run identity changed",
    )
    selected, rejected = select_checkpoint(
        pilot_run_dir / "checkpoints",
        fingerprint=PILOT_RUN_FINGERPRINT,
        require_scaler=True,
    )
    require(
        selected is not None and selected["step"] == 125,
        "historical pilot final checkpoint is unavailable",
    )
    return {
        "run_fingerprint": PILOT_RUN_FINGERPRINT,
        "adapter_config_sha256": sha256_file(adapter_config),
        "adapter_model_sha256": sha256_file(adapter_model),
        "final_checkpoint": selected["path"],
        "completed_at_utc": marker["completed_at_utc"],
        "rejected_checkpoints": [
            {"path": str(path), "reason": reason}
            for path, reason in rejected
        ],
    }


def verify_main_completion(
    run_dir: Path,
    *,
    fingerprint: str,
) -> dict:
    marker = verify_marker(run_dir / "MAIN_COMPLETE.json", fingerprint)
    missing_inventory = [
        relative for relative in COMPLETE_FILES if relative not in marker["files"]
    ]
    require(
        not missing_inventory,
        f"main completion inventory is incomplete: {missing_inventory}",
    )
    final, rejected = select_checkpoint(
        run_dir / "checkpoints",
        fingerprint=fingerprint,
        require_scaler=True,
    )
    require(
        final is not None and final["step"] == MAX_STEPS,
        f"completed main run lacks checkpoint step {MAX_STEPS}",
    )
    training = load_json(run_dir / "metrics/training.json")
    adapter = load_json(run_dir / "adapter_manifest.json")
    analysis = load_json(run_dir / "course_test_analysis.json")
    require(
        training.get("run_fingerprint") == fingerprint,
        "training metrics fingerprint mismatch",
    )
    require(
        training.get("global_steps") == MAX_STEPS,
        "training metrics step mismatch",
    )
    require(
        type(training.get("successful_updates")) is int
        and type(training.get("skipped_updates")) is int
        and training["successful_updates"] + training["skipped_updates"] == MAX_STEPS,
        "training metrics progress mismatch",
    )
    require(
        adapter.get("fingerprint") == fingerprint,
        "main adapter manifest fingerprint mismatch",
    )
    require(
        Path(adapter.get("source_checkpoint", "")).resolve()
        == Path(final["path"]).resolve(),
        "main adapter source checkpoint mismatch",
    )
    require(
        adapter.get("adapter_model_sha256")
        == sha256_file(run_dir / "adapter/adapter_model.safetensors"),
        "main adapter model hash linkage mismatch",
    )
    require(
        adapter.get("adapter_config_sha256")
        == sha256_file(run_dir / "adapter/adapter_config.json"),
        "main adapter config hash linkage mismatch",
    )
    require(
        analysis.get("run_fingerprint") == fingerprint,
        "course-test analysis fingerprint mismatch",
    )
    require(
        analysis.get("model_id") == MODEL_ID
        and analysis.get("model_revision") == MODEL_REVISION,
        "course-test analysis model mismatch",
    )
    require(
        analysis.get("arm") == "gold_support_with_bm25_distractors",
        "course-test analysis arm mismatch",
    )
    require(
        analysis.get("versions") == list(EVAL_VERSIONS),
        "course-test analysis version matrix mismatch",
    )
    prediction_rows = []
    for version in EVAL_VERSIONS:
        for condition in CONDITIONS:
            path = (
                run_dir
                / "predictions/course_test"
                / version
                / f"{condition}.jsonl"
            )
            rows = read_jsonl_repair_tail(path)
            require(len(rows) == EVAL_QUESTIONS, f"{version}/{condition} row count mismatch")
            require(
                len({row.get("question_id") for row in rows}) == EVAL_QUESTIONS,
                f"{version}/{condition} question IDs are not unique",
            )
            require(
                all(
                    row.get("version") == version
                    and row.get("condition") == condition
                    and row.get("run_fingerprint") == fingerprint
                    and row.get("error") is None
                    for row in rows
                ),
                f"{version}/{condition} prediction schema mismatch",
            )
            prediction_rows.extend(rows)
    require(
        len(prediction_rows) == EVAL_QUESTIONS * len(EVAL_VERSIONS) * len(CONDITIONS),
        "final comparison prediction count mismatch",
    )
    return {
        "status": "already_complete",
        "run_fingerprint": fingerprint,
        "completed_at_utc": marker["completed_at_utc"],
        "final_checkpoint": final["path"],
        "successful_updates": training["successful_updates"],
        "skipped_updates": training["skipped_updates"],
        "checkpoint_selection": checkpoint_diagnostics(
            final,
            rejected,
            "completed_main_5k",
        ),
    }


def run(args) -> dict:
    import torch

    run_dir = verify_persistent_run_dir(args.run_dir)
    bundle_dir = args.bundle_dir.resolve()
    bundle_zip = args.bundle_zip.resolve()
    bundle = validate_bundle(bundle_dir, bundle_zip)
    pilot = verify_pilot_adapter(run_dir.parent / PILOT_RUN_NAME)
    package_versions = collect_package_versions()
    _model_config, model_config_sha = resolve_model_config()
    inputs = main_inputs(
        bundle=bundle,
        model_config_sha256=model_config_sha,
        package_versions=package_versions,
    )
    inputs["protocol_sha256"] = sha256_file(bundle_dir / "protocol.json")
    _config, fingerprint = prepare_run_config(run_dir, inputs)
    cached_bundle = run_dir / "input/triviaqa_colab_main_bundle.zip"
    if cached_bundle.exists() and sha256_file(cached_bundle) != bundle["zip_sha256"]:
        raise MainRunError("cached main bundle changed")
    if not cached_bundle.exists():
        copy_file_atomic(bundle_zip, cached_bundle)
    metadata_dir = run_dir / "bundle_metadata"
    for name in ("protocol.json", "source_summary.json", "data_summary.json"):
        source = bundle_dir / name
        destination = metadata_dir / name
        if destination.exists():
            require(
                sha256_file(destination) == sha256_file(source),
                f"cached bundle metadata changed: {name}",
            )
        else:
            copy_file_atomic(source, destination)
    for name in ("frozen_selection.json",):
        source = bundle_dir / name
        destination = metadata_dir / name
        if destination.exists():
            require(
                sha256_file(destination) == sha256_file(source),
                f"cached frozen metadata changed: {name}",
            )
        else:
            copy_file_atomic(source, destination)
    complete_path = run_dir / "MAIN_COMPLETE.json"
    if complete_path.is_file():
        receipt = verify_main_completion(run_dir, fingerprint=fingerprint)
        receipt["pilot_adapter"] = pilot
        if args.receipt:
            atomic_write_json(args.receipt, receipt)
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return receipt

    write_run_state(
        run_dir,
        {
            "status": "training_or_resuming",
            "run_fingerprint": fingerprint,
            "attempted_boundaries": 0,
            "max_steps": MAX_STEPS,
        },
    )
    runtime = assert_training_runtime()
    tokenizer, model, _trainable = load_model_and_tokenizer(bundle_dir)
    settings = inputs["settings"]
    latest, rejected = select_checkpoint(
        run_dir / "checkpoints",
        fingerprint=fingerprint,
        require_scaler=True,
    )
    require(
        latest is None or latest["step"] <= MAX_STEPS,
        "checkpoint exceeds the fixed 625-boundary budget",
    )
    start_step = latest["step"] if latest else 0
    trainer = None
    resume_from = Path(latest["path"]) if latest else None
    end_step = start_step
    if latest is None or latest["step"] < MAX_STEPS:
        features = tokenized_training_rows(bundle, tokenizer)
        trainer, resume_from, latest, training_rejected = build_trainer(
            model,
            tokenizer,
            features,
            settings,
            run_dir,
            fingerprint,
            stop_after_step=None,
        )
        rejected.extend(training_rejected)
        write_run_state(
            run_dir,
            {
                "status": "training_or_resuming",
                "run_fingerprint": fingerprint,
                "attempted_boundaries": start_step,
                "max_steps": MAX_STEPS,
            },
        )
        atomic_write_json(
            run_dir / "checkpoint_recovery.json",
            checkpoint_diagnostics(
                latest,
                rejected,
                "resume_main_training" if latest else "start_main_step_0",
            ),
        )
        result = trainer.train(
            resume_from_checkpoint=str(resume_from) if resume_from else None
        )
        end_step = int(result.global_step)
    else:
        atomic_write_json(
            run_dir / "checkpoint_recovery.json",
            checkpoint_diagnostics(
                latest,
                rejected,
                "resume_final_evaluation",
            ),
        )
    final_checkpoint, final_rejected = select_checkpoint(
        run_dir / "checkpoints",
        fingerprint=fingerprint,
        require_scaler=True,
    )
    if final_checkpoint is None:
        raise MainRunError("training produced no verified checkpoint")
    quarantine_rejected(
        [*rejected, *final_rejected],
        run_dir / "rejected_checkpoints",
    )
    require(
        final_checkpoint["step"] == MAX_STEPS,
        "training did not reach the fixed 625 boundary",
    )
    progress = validate_final_training_progress(final_checkpoint["progress"])
    adapter = save_and_verify_adapter(model, final_checkpoint, run_dir, fingerprint)
    training_metrics = {
        "run_fingerprint": fingerprint,
        "global_steps": final_checkpoint["step"],
        "successful_updates": progress["successful_updates"],
        "skipped_updates": progress["skipped_updates"],
        "saved_steps": progress["saved_steps"],
        "adapter": adapter,
        "runtime": runtime,
        "start_step_this_process": start_step,
        "end_step_this_process": end_step,
        "pilot_adapter": pilot,
    }
    atomic_write_json(run_dir / "metrics/training.json", training_metrics)
    del trainer
    torch.cuda.empty_cache()
    write_run_state(
        run_dir,
        {
            "status": "course_test_evaluation",
            "run_fingerprint": fingerprint,
            "attempted_boundaries": final_checkpoint["step"],
            "successful_updates": progress["successful_updates"],
            "skipped_updates": progress["skipped_updates"],
        },
    )
    course = load_course_test_data(bundle_dir)
    adapter_dirs = {
        "base": None,
        "pilot_1k": run_dir.parent / PILOT_RUN_NAME / "adapter",
        "main_5k": run_dir / "adapter",
    }
    rows_by_version = {}
    for version in EVAL_VERSIONS:
        rows_by_version[version] = evaluate_version(
            model=model,
            tokenizer=tokenizer,
            version=version,
            adapter_dir=adapter_dirs[version],
            label=f"course-test {version}",
            namespace="course_test",
            prompts=course["prompts"],
            run_dir=run_dir,
            fingerprint=fingerprint,
        )
        write_run_state(
            run_dir,
            {
                "status": "course_test_evaluation",
                "run_fingerprint": fingerprint,
                "attempted_boundaries": final_checkpoint["step"],
                "evaluation_version_complete": version,
                "successful_updates": progress["successful_updates"],
                "skipped_updates": progress["skipped_updates"],
            },
        )
    pair_analyses = {}
    for pair_name, (left, right) in PAIR_VERSIONS.items():
        pair_analyses[pair_name] = analyze_main_results(
            base_rows=as_pair_role(rows_by_version[left], "base"),
            adapted_rows=as_pair_role(rows_by_version[right], "adapted"),
            answer_rows=course["answers"],
            prompt_rows=course["prompts"],
            retrieval_rows=course["retrieval"],
            bootstrap_seed=BOOTSTRAP_SEED,
            bootstrap_resamples=BOOTSTRAP_RESAMPLES,
            model_id=MODEL_ID,
            model_revision=MODEL_REVISION,
            run_fingerprint=fingerprint,
        )
    analysis = combine_course_test_analyses(
        analyses=pair_analyses,
        retrieval_metrics=pair_analyses["base_vs_pilot_1k"]["retrieval"],
        fingerprint=fingerprint,
    )
    for version, version_metrics in analysis["version_metrics"].items():
        atomic_write_json(
            run_dir / f"metrics/course_test_{version}.json",
            version_metrics,
        )
    write_course_test_tables(
        run_dir,
        analysis=analysis,
        rows_by_version=rows_by_version,
    )
    atomic_write_json(run_dir / "course_test_analysis.json", analysis)
    atomic_write_json(run_dir / "course_test_comparison.json", analysis)
    completion = complete_marker(
        run_dir,
        fingerprint=fingerprint,
        label="MAIN_COMPLETE",
        files=COMPLETE_FILES,
    )
    write_run_state(
        run_dir,
        {
            "status": "complete",
            "run_fingerprint": fingerprint,
            "attempted_boundaries": final_checkpoint["step"],
            "successful_updates": progress["successful_updates"],
            "skipped_updates": progress["skipped_updates"],
            "evaluation_versions": list(EVAL_VERSIONS),
        },
    )
    verified = verify_main_completion(run_dir, fingerprint=fingerprint)
    receipt = {
        "status": "complete",
        "run_dir": str(run_dir),
        "run_fingerprint": fingerprint,
        "attempted_boundaries": final_checkpoint["step"],
        "successful_updates": progress["successful_updates"],
        "skipped_updates": progress["skipped_updates"],
        "final_checkpoint": final_checkpoint["path"],
        "completed_at_utc": completion["completed_at_utc"],
        "questions": EVAL_QUESTIONS,
        "conditions": list(CONDITIONS),
        "versions": list(EVAL_VERSIONS),
        "pairwise_rag_deltas": {
            pair_name: pair["primary_endpoint"]
            for pair_name, pair in pair_analyses.items()
        },
        "pilot_adapter": pilot,
        "verification": verified,
    }
    if args.receipt:
        atomic_write_json(args.receipt, receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return receipt


def load_model_and_tokenizer(bundle_dir: Path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        bundle_dir / "tokenizer",
        trust_remote_code=False,
        use_fast=True,
    )
    if tokenizer.eos_token_id is None:
        raise MainRunError("tokenizer has no EOS token")
    model, trainable = load_quantized_adapter_model(tokenizer)
    return tokenizer, model, trainable


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--bundle-zip", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--receipt", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
