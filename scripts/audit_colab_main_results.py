#!/usr/bin/env python3
"""Audit one compact export from the approved main 5k Colab run."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_colab_results import (
    AuditError,
    csv_write,
    load_json,
    require,
    safe_relative,
    valid_sha256,
    validate_export_manifest,
)
from scripts.colab_qlora_main import (
    COMPLETE_FILES,
    EVAL_QUESTIONS,
    EVAL_VERSIONS,
    MAIN_RUN_NAME,
    MAX_STEPS,
    PAIR_VERSIONS,
    PILOT_ADAPTER_CONFIG_SHA256,
    PILOT_ADAPTER_MODEL_SHA256,
    PILOT_RUN_FINGERPRINT,
    PILOT_RUN_NAME,
    TRAIN_ROWS,
    as_pair_role,
    combine_course_test_analyses,
    load_course_test_data,
    main_inputs,
    validate_bundle,
    write_course_test_tables,
)
from triviaqa_rag.colab_finetuning import (
    PACKAGE_PINS,
    atomic_write_json,
    checkpoint_fingerprint,
    clean_prediction,
    read_jsonl,
    safe_extract_zip,
    sha256_file,
    stable_hash,
    verify_manifest_files,
)
from triviaqa_rag.colab_main_analysis import CONDITIONS, analyze_main_results
EXPECTED_SCORER_SHA256 = (
    "51785a3bc2e02a8f1ebf9db3aa18834c6a5daa5089ee5d435c99e0babf4be682"
)
EXPECTED_BUNDLE_BYTES = 17_623_782
EXPECTED_BUNDLE_SHA256 = (
    "aa968a7adabe9f60e0d26aa14a92e096eabc23a4001536bdade2351ca6d1716b"
)
EXPECTED_RUN_FINGERPRINT = (
    "d4340ea940683dcde8a39ae7492db3882c451aa6ec7b69f72a40db1c02b676c0"
)
EXPECTED_KAGGLE_MIGRATION = {
    "source_checkpoint_step": 590,
    "source_checkpoint_manifest_sha256": (
        "16f4b61a17e576a6708bb9852702584645f050027e5db92be1dcb6c87c665874"
    ),
}
EXPECTED_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
EXPECTED_MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
EXPECTED_RUNTIME = {
    "cuda": "13.0",
    "gpu": "Tesla T4",
    "torch": "2.14.1+cu130",
}
EXPECTED_LORA_TARGETS = {
    "down_proj",
    "gate_proj",
    "k_proj",
    "o_proj",
    "q_proj",
    "up_proj",
    "v_proj",
}
REQUIRED_BINARY_ATTESTATIONS = {
    "adapter_model.safetensors",
    "optimizer.pt",
    "rng_state.pth",
    "scaler.pt",
    "scheduler.pt",
    "training_args.bin",
}
REQUIRED_CHECKPOINT_JSON = {
    "COMPLETE.json",
    "adapter_config.json",
    "amp_progress.json",
    "checkpoint_manifest.json",
    "trainer_state.json",
}
REQUIRED_CHECKPOINT_INVENTORY = REQUIRED_CHECKPOINT_JSON - {
    "COMPLETE.json",
    "checkpoint_manifest.json",
}
OPTIONAL_CHECKPOINT_AUXILIARIES = {"README.md"}
REQUIRED_COMPACT_FILES = {
    "MAIN_COMPLETE.json",
    "adapter/adapter_config.json",
    "adapter_manifest.json",
    "bundle_metadata/data_summary.json",
    "bundle_metadata/frozen_selection.json",
    "bundle_metadata/protocol.json",
    "bundle_metadata/source_summary.json",
    "checkpoints/checkpoint-620/COMPLETE.json",
    "checkpoints/checkpoint-620/adapter_config.json",
    "checkpoints/checkpoint-620/amp_progress.json",
    "checkpoints/checkpoint-620/checkpoint_manifest.json",
    "checkpoints/checkpoint-620/trainer_state.json",
    "checkpoints/checkpoint-625/COMPLETE.json",
    "checkpoints/checkpoint-625/adapter_config.json",
    "checkpoints/checkpoint-625/amp_progress.json",
    "checkpoints/checkpoint-625/checkpoint_manifest.json",
    "checkpoints/checkpoint-625/trainer_state.json",
    "checkpoint_recovery.json",
    "course_test_analysis.json",
    "course_test_comparison.json",
    "course_test_metrics.csv",
    "course_test_paired.csv",
    "evaluation_progress_course_test_base.json",
    "evaluation_progress_course_test_pilot_1k.json",
    "evaluation_progress_course_test_main_5k.json",
    "export_manifest.json",
    "main_receipt.json",
    "live_progress.json",
    "metrics/course_test_base.json",
    "metrics/course_test_main_5k.json",
    "metrics/course_test_pilot_1k.json",
    "metrics/training.json",
    "run_config.json",
    "run_state.json",
}
REQUIRED_COMPACT_FILES.update(
    f"predictions/course_test/{version}/{condition}.jsonl"
    for version in EVAL_VERSIONS
    for condition in CONDITIONS
)


def nonnegative_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def validate_input_bundle(bundle_dir: Path, bundle_zip: Path) -> dict:
    require(
        bundle_zip.stat().st_size == EXPECTED_BUNDLE_BYTES,
        "main input bundle byte count mismatch",
    )
    require(
        sha256_file(bundle_zip) == EXPECTED_BUNDLE_SHA256,
        "main input bundle SHA-256 mismatch",
    )
    bundle = validate_bundle(bundle_dir, bundle_zip)
    bundled_scorer = (
        bundle_dir / "scorer/evaluation/triviaqa_evaluation.py"
    )
    project_scorer = (
        PROJECT_ROOT
        / "triviaqa_rag/vendor/triviaqa/evaluation/triviaqa_evaluation.py"
    )
    require(
        sha256_file(bundled_scorer)
        == sha256_file(project_scorer)
        == EXPECTED_SCORER_SHA256,
        "official scorer bytes differ from the accepted bundle",
    )
    require(
        len(bundle["training"]) == TRAIN_ROWS,
        "main input bundle training count mismatch",
    )
    course = load_course_test_data(bundle_dir)
    require(len(course["answers"]) == EVAL_QUESTIONS, "course-test count mismatch")
    prompt_ids = {row["question_id"] for row in course["prompts"]}
    answer_ids = [row["question_id"] for row in course["answers"]]
    retrieval_ids = [row["question_id"] for row in course["retrieval"]]
    require(
        len(set(answer_ids)) == EVAL_QUESTIONS
        and set(answer_ids) == prompt_ids,
        "course-test answer IDs mismatch",
    )
    require(
        len(set(retrieval_ids)) == EVAL_QUESTIONS
        and set(retrieval_ids) == prompt_ids,
        "course-test retrieval IDs mismatch",
    )
    return {**bundle, "course": course}


def validate_required_evidence(root: Path, *, migration_mode: bool = False) -> None:
    required = set(REQUIRED_COMPACT_FILES)
    if migration_mode:
        required.add("kaggle_migration.json")
    missing = [
        relative for relative in sorted(required)
        if not (root / relative).is_file()
    ]
    require(not missing, f"compact export omits required evidence: {missing}")
    unexpected = [
        relative
        for relative in (
            item.relative_to(root).as_posix()
            for item in root.rglob("*")
            if item.is_file()
        )
        if Path(relative).suffix not in {".json", ".jsonl", ".csv"}
    ]
    require(not unexpected, f"compact export contains unexpected binary files: {unexpected}")


def validate_metadata_copies(root: Path, bundle_dir: Path) -> None:
    for name in (
        "protocol.json",
        "source_summary.json",
        "data_summary.json",
        "frozen_selection.json",
    ):
        require(
            sha256_file(root / "bundle_metadata" / name)
            == sha256_file(bundle_dir / name),
            f"bundle metadata copy changed: {name}",
        )


def validate_run_config(
    root: Path,
    bundle: dict,
    bundle_dir: Path,
    bundle_zip: Path,
    *,
    expected_fingerprint: str,
) -> tuple[dict, str]:
    config = load_json(root / "run_config.json")
    inputs = config.get("fingerprint_inputs")
    require(isinstance(inputs, dict), "run config has no fingerprint inputs")
    expected_inputs = main_inputs(
        bundle=bundle,
        model_config_sha256=inputs.get("model_config_sha256"),
        package_versions=PACKAGE_PINS,
    )
    expected_inputs["protocol_sha256"] = sha256_file(bundle_dir / "protocol.json")
    require(config.get("schema_version") == 1, "run config schema mismatch")
    require(config.get("run_name") == MAIN_RUN_NAME, "main run name mismatch")
    require(config.get("profile") == "main_5k", "main run profile mismatch")
    require(inputs == expected_inputs, "main run fingerprint inputs changed")
    require(
        inputs["bundle_sha256"] == EXPECTED_BUNDLE_SHA256,
        "run config bundle SHA-256 mismatch",
    )
    require(
        inputs["model_id"] == EXPECTED_MODEL_ID
        and inputs["model_revision"] == EXPECTED_MODEL_REVISION,
        "run config model identity mismatch",
    )
    require(valid_sha256(inputs["model_config_sha256"]), "model config hash is malformed")
    fingerprint = checkpoint_fingerprint(inputs)
    require(fingerprint == expected_fingerprint, "main run fingerprint mismatch")
    require(config.get("fingerprint") == fingerprint, "run fingerprint does not recompute")
    settings = inputs["settings"]
    require(settings["train_examples"] == TRAIN_ROWS, "training row setting mismatch")
    require(settings["gradient_accumulation"] == 8, "gradient accumulation mismatch")
    require(settings["max_steps"] == MAX_STEPS, "max_steps mismatch")
    require(settings["course_test_questions"] == 318, "course-test setting mismatch")
    require(
        settings["evaluation_versions"] == list(EVAL_VERSIONS),
        "evaluation version setting mismatch",
    )
    require(
        settings["pilot_run_fingerprint"] == PILOT_RUN_FINGERPRINT
        and settings["pilot_adapter_config_sha256"] == PILOT_ADAPTER_CONFIG_SHA256
        and settings["pilot_adapter_model_sha256"] == PILOT_ADAPTER_MODEL_SHA256,
        "historical pilot settings mismatch",
    )
    require(
        set(settings["lora_target_modules"]) == EXPECTED_LORA_TARGETS,
        "LoRA target modules changed",
    )
    validate_metadata_copies(root, bundle_dir)
    return config, fingerprint


def validate_adapter_config(path: Path) -> dict:
    config = load_json(path)
    require(
        config.get("base_model_name_or_path") == EXPECTED_MODEL_ID,
        "adapter base model mismatch",
    )
    require(config.get("peft_type") == "LORA", "adapter type mismatch")
    require(config.get("peft_version") == PACKAGE_PINS["peft"], "PEFT version mismatch")
    require(config.get("task_type") == "CAUSAL_LM", "adapter task type mismatch")
    require(config.get("bias") == "none", "adapter bias setting changed")
    require(config.get("r") == 16, "LoRA rank mismatch")
    require(config.get("lora_alpha") == 32, "LoRA alpha mismatch")
    require(config.get("lora_dropout") == 0.05, "LoRA dropout mismatch")
    require(
        set(config.get("target_modules") or []) == EXPECTED_LORA_TARGETS,
        "LoRA target modules mismatch",
    )
    return config


def checkpoint_audit(root: Path, fingerprint: str) -> dict:
    directories = []
    for item in (root / "checkpoints").iterdir():
        if not item.is_dir() or not item.name.startswith("checkpoint-"):
            continue
        suffix = item.name.removeprefix("checkpoint-")
        require(suffix.isdigit(), f"invalid checkpoint directory: {item.name}")
        directories.append((int(suffix), item))
    directories.sort()
    require(
        [step for step, _path in directories] == [620, 625],
        "compact export does not retain the two expected latest checkpoints",
    )
    absent = []
    records = []
    for step, checkpoint in directories:
        missing_json = [
            name for name in REQUIRED_CHECKPOINT_JSON
            if not (checkpoint / name).is_file()
        ]
        require(not missing_json, f"{checkpoint.name} omits required JSON: {missing_json}")
        manifest = load_json(checkpoint / "checkpoint_manifest.json")
        marker = load_json(checkpoint / "COMPLETE.json")
        state = load_json(checkpoint / "trainer_state.json")
        progress = load_json(checkpoint / "amp_progress.json")
        require(
            manifest.get("fingerprint") == fingerprint
            and marker.get("fingerprint") == fingerprint,
            f"{checkpoint.name} fingerprint mismatch",
        )
        require(
            type(marker.get("step")) is int
            and type(manifest.get("step")) is int
            and type(state.get("global_step")) is int
            and marker.get("step") == step
            and manifest.get("step") == step
            and state.get("global_step") == step,
            f"{checkpoint.name} step fields disagree",
        )
        log_history = state.get("log_history")
        require(
            isinstance(log_history, list)
            and log_history
            and any(
                isinstance(entry, dict) and entry.get("step") == step
                for entry in log_history
            ),
            f"{checkpoint.name} trainer history lacks its step",
        )
        require(
            marker.get("manifest_sha256")
            == sha256_file(checkpoint / "checkpoint_manifest.json"),
            f"{checkpoint.name} manifest hash mismatch",
        )
        hashes = manifest.get("files")
        require(isinstance(hashes, dict), f"{checkpoint.name} lacks hash inventory")
        require(
            REQUIRED_BINARY_ATTESTATIONS | REQUIRED_CHECKPOINT_INVENTORY
            <= set(hashes),
            f"{checkpoint.name} omits native checkpoint inventory",
        )
        for relative, expected_hash in hashes.items():
            relative = safe_relative(relative)
            require(valid_sha256(expected_hash), f"{checkpoint.name} malformed hash: {relative}")
            item = checkpoint / relative
            if item.is_file():
                require(
                    sha256_file(item) == expected_hash,
                    f"{checkpoint.name} hash mismatch: {relative}",
                )
            elif relative in REQUIRED_BINARY_ATTESTATIONS:
                absent.append(
                    f"checkpoints/checkpoint-{step}/{relative}"
                )
            elif relative in OPTIONAL_CHECKPOINT_AUXILIARIES:
                continue
            else:
                raise AuditError(
                    f"{checkpoint.name} omits non-binary evidence: {relative}"
                )
        successful = progress.get("successful_updates")
        skipped = progress.get("skipped_updates")
        require(
            type(successful) is int
            and type(skipped) is int
            and successful >= 0
            and skipped >= 0
            and successful + skipped == step,
            f"{checkpoint.name} invalid success/skip accounting",
        )
        saved_steps = progress.get("saved_steps")
        require(
            isinstance(saved_steps, list)
            and step in saved_steps
            and all(type(value) is int and value > 0 for value in saved_steps),
            f"{checkpoint.name} invalid saved-step accounting",
        )
        records.append(
            {
                "step": step,
                "successful_updates": successful,
                "skipped_updates": skipped,
                "progress": progress,
                "manifest": manifest,
            }
        )
    final = records[-1]
    require(final["step"] == MAX_STEPS, "final checkpoint is not step 625")
    require(
        final["successful_updates"] > 0,
        "final training progress has no successful update",
    )
    return {
        "checkpoints": records,
        "final_step": final["step"],
        "successful_updates": final["successful_updates"],
        "skipped_updates": final["skipped_updates"],
        "absent_binary_files": sorted(absent),
    }


def validate_predictions(
    root: Path,
    prompts: list[dict],
    fingerprint: str,
) -> dict[str, list[dict]]:
    prompt_by_key = {
        (row["question_id"], row["condition"]): row for row in prompts
    }
    expected_ids = {
        row["question_id"] for row in prompts
    }
    require(len(expected_ids) == EVAL_QUESTIONS, "prompt matrix question count mismatch")
    rows_by_version = {}
    seen_keys = set()
    for version in EVAL_VERSIONS:
        version_rows = []
        for condition in CONDITIONS:
            expected_condition_ids = [
                row["question_id"]
                for row in prompts
                if row["condition"] == condition
            ]
            rows = read_jsonl(
                root
                / "predictions/course_test"
                / version
                / f"{condition}.jsonl"
            )
            require(
                len(rows) == EVAL_QUESTIONS,
                f"{version}/{condition} row count mismatch",
            )
            require(
                [row.get("question_id") for row in rows] == expected_condition_ids,
                f"{version}/{condition} question IDs/order changed",
            )
            for row in rows:
                qid = row["question_id"]
                result_key = (version, qid, condition)
                require(
                    result_key not in seen_keys,
                    f"duplicate result row: {version} {qid} {condition}",
                )
                seen_keys.add(result_key)
                prompt = prompt_by_key[(qid, condition)]
                require(
                    row.get("version") == version,
                    f"{version}/{condition} version label mismatch: {qid}",
                )
                require(
                    row.get("schema_version") == 1,
                    f"{version}/{condition} schema mismatch: {qid}",
                )
                require(
                    row.get("condition") == condition,
                    f"{version}/{condition} condition mismatch: {qid}",
                )
                require(
                    row.get("run_fingerprint") == fingerprint,
                    f"{version}/{condition} run fingerprint mismatch: {qid}",
                )
                require(row.get("error") is None, f"{version}/{condition} error: {qid}")
                require(
                    row.get("prompt_sha256") == prompt["prompt_sha256"],
                    f"{version}/{condition} prompt hash mismatch: {qid}",
                )
                require(
                    row.get("source_index") == prompt["source_index"],
                    f"{version}/{condition} source index mismatch: {qid}",
                )
                require(
                    row.get("rendered_prompt")
                    == prompt["rendered_prompt"]
                    if "rendered_prompt" in row
                    else True,
                    f"{version}/{condition} rendered prompt mismatch: {qid}",
                )
                require(
                    row.get("input_tokens") == prompt["input_tokens"],
                    f"{version}/{condition} input-token mismatch: {qid}",
                )
                require(
                    type(row.get("generated_tokens")) is int
                    and 0 <= row["generated_tokens"] <= 24,
                    f"{version}/{condition} generated-token count invalid: {qid}",
                )
                require(
                    isinstance(row.get("prediction"), str)
                    and isinstance(row.get("prediction_raw"), str),
                    f"{version}/{condition} prediction text missing: {qid}",
                )
                require(
                    clean_prediction(row["prediction_raw"]) == row["prediction"],
                    f"{version}/{condition} raw/clean prediction mismatch: {qid}",
                )
                require(
                    nonnegative_finite_number(row.get("seconds")),
                    f"{version}/{condition} timing invalid: {qid}",
                )
                require(
                    nonnegative_finite_number(row.get("peak_allocated_gib")),
                    f"{version}/{condition} peak memory invalid: {qid}",
                )
                version_rows.append(row)
        rows_by_version[version] = version_rows
    require(
        len(seen_keys) == EVAL_QUESTIONS * len(CONDITIONS) * len(EVAL_VERSIONS),
        "final result matrix is not 318 x 3 x 3",
    )
    return rows_by_version


def recompute_analysis(
    root: Path,
    course: dict,
    rows_by_version: dict[str, list[dict]],
    fingerprint: str,
) -> dict:
    pair_analyses = {}
    for pair_name, (left, right) in PAIR_VERSIONS.items():
        pair_analyses[pair_name] = analyze_main_results(
            base_rows=as_pair_role(rows_by_version[left], "base"),
            adapted_rows=as_pair_role(rows_by_version[right], "adapted"),
            answer_rows=course["answers"],
            prompt_rows=course["prompts"],
            retrieval_rows=course["retrieval"],
            bootstrap_seed=20_261_108,
            bootstrap_resamples=2_000,
            model_id=EXPECTED_MODEL_ID,
            model_revision=EXPECTED_MODEL_REVISION,
            run_fingerprint=fingerprint,
        )
    analysis = combine_course_test_analyses(
        analyses=pair_analyses,
        retrieval_metrics=pair_analyses["base_vs_pilot_1k"]["retrieval"],
        fingerprint=fingerprint,
    )
    assert_json_equal(
        analysis,
        load_json(root / "course_test_analysis.json"),
        "course_test_analysis.json",
    )
    assert_json_equal(
        analysis,
        load_json(root / "course_test_comparison.json"),
        "course_test_comparison.json",
    )
    for version in EVAL_VERSIONS:
        assert_json_equal(
            analysis["version_metrics"][version],
            load_json(root / f"metrics/course_test_{version}.json"),
            f"metrics/course_test_{version}.json",
        )
    return analysis


def validate_completion_and_adapters(
    root: Path,
    config: dict,
    fingerprint: str,
    checkpoints: dict,
) -> tuple[dict, dict]:
    marker = load_json(root / "MAIN_COMPLETE.json")
    require(marker.get("status") == "complete", "MAIN_COMPLETE status is not complete")
    require(marker.get("fingerprint") == fingerprint, "MAIN_COMPLETE fingerprint mismatch")
    inventory = marker.get("files")
    require(isinstance(inventory, dict), "MAIN_COMPLETE has no artifact inventory")
    require(
        set(inventory) == set(COMPLETE_FILES),
        "MAIN_COMPLETE inventory differs from the exact producer inventory",
    )
    absent_run_binaries = []
    for relative, expected_hash in inventory.items():
        require(isinstance(relative, str), "MAIN_COMPLETE key is not text")
        require(valid_sha256(expected_hash), f"malformed MAIN_COMPLETE hash: {relative}")
        item = root / safe_relative(relative)
        if item.is_file():
            require(
                sha256_file(item) == expected_hash,
                f"MAIN_COMPLETE hash mismatch: {relative}",
            )
        elif (
            relative == "adapter/adapter_model.safetensors"
            or relative == "input/triviaqa_colab_main_bundle.zip"
        ):
            absent_run_binaries.append(relative)
        else:
            raise AuditError(f"MAIN_COMPLETE omits non-binary evidence: {relative}")

    adapter = load_json(root / "adapter_manifest.json")
    final_manifest = checkpoints["checkpoints"][-1]["manifest"]
    require(adapter.get("fingerprint") == fingerprint, "adapter fingerprint mismatch")
    source = Path(str(adapter.get("source_checkpoint", "")))
    require(
        source.name == "checkpoint-625"
        and source.parent.name == "checkpoints"
        and source.parent.parent.name == config["run_name"],
        "main adapter source checkpoint mismatch",
    )
    require(
        adapter.get("adapter_model_sha256")
        == final_manifest["files"]["adapter_model.safetensors"]
        == inventory["adapter/adapter_model.safetensors"],
        "adapter model hashes disagree",
    )
    require(
        adapter.get("adapter_config_sha256")
        == final_manifest["files"]["adapter_config.json"]
        == sha256_file(root / "adapter/adapter_config.json")
        == inventory["adapter/adapter_config.json"],
        "adapter config hashes disagree",
    )
    require(
        inventory["input/triviaqa_colab_main_bundle.zip"] == EXPECTED_BUNDLE_SHA256,
        "MAIN_COMPLETE input bundle hash mismatch",
    )
    require(
        type(adapter.get("tensor_count")) is int and adapter["tensor_count"] > 0,
        "adapter tensor count is invalid",
    )
    return marker, {
        "adapter_manifest": adapter,
        "absent_binary_files": sorted(
            set(checkpoints["absent_binary_files"] + absent_run_binaries)
        ),
    }


def validate_pilot_identity(pilot: object) -> None:
    require(isinstance(pilot, dict), "historical pilot evidence is missing")
    require(
        pilot.get("run_fingerprint") == PILOT_RUN_FINGERPRINT
        and pilot.get("adapter_config_sha256") == PILOT_ADAPTER_CONFIG_SHA256
        and pilot.get("adapter_model_sha256") == PILOT_ADAPTER_MODEL_SHA256,
        "historical pilot identity mismatch",
    )
    pilot_checkpoint = Path(str(pilot.get("final_checkpoint", "")))
    require(
        pilot_checkpoint.name == "checkpoint-125"
        and pilot_checkpoint.parent.name == "checkpoints"
        and pilot_checkpoint.parent.parent.name == PILOT_RUN_NAME,
        "historical pilot checkpoint identity mismatch",
    )


def validate_main_receipt(
    root: Path,
    fingerprint: str,
    checkpoints: dict,
) -> dict:
    receipt = load_json(root / "main_receipt.json")
    require(
        receipt.get("status") in {"complete", "already_complete"},
        "main receipt has an unsupported status",
    )
    require(
        receipt.get("run_fingerprint") == fingerprint,
        "main receipt fingerprint mismatch",
    )
    require(
        receipt.get("successful_updates") == checkpoints["successful_updates"]
        and receipt.get("skipped_updates") == checkpoints["skipped_updates"],
        "main receipt progress mismatch",
    )
    require(
        isinstance(receipt.get("completed_at_utc"), str)
        and receipt["completed_at_utc"],
        "main receipt completion time is missing",
    )
    final_path = Path(str(receipt.get("final_checkpoint", "")))
    require(
        final_path.name == "checkpoint-625"
        and final_path.parent.name == "checkpoints",
        "main receipt final checkpoint mismatch",
    )
    validate_pilot_identity(receipt.get("pilot_adapter"))
    if receipt["status"] == "complete":
        require(
            receipt.get("attempted_boundaries") == MAX_STEPS
            and receipt.get("questions") == EVAL_QUESTIONS
            and receipt.get("conditions") == list(CONDITIONS)
            and receipt.get("versions") == list(EVAL_VERSIONS)
            and set(receipt.get("pairwise_rag_deltas", {}))
            == set(PAIR_VERSIONS),
            "first-complete receipt fields mismatch",
        )
        verification = receipt.get("verification")
        require(
            isinstance(verification, dict)
            and verification.get("status") == "already_complete"
            and verification.get("run_fingerprint") == fingerprint
            and verification.get("successful_updates")
            == checkpoints["successful_updates"]
            and verification.get("skipped_updates")
            == checkpoints["skipped_updates"],
            "first-complete receipt verification mismatch",
        )
    else:
        selection = receipt.get("checkpoint_selection")
        require(
            isinstance(selection, dict)
            and selection.get("selected_step") == MAX_STEPS
            and Path(str(selection.get("selected_path", ""))).name
            == "checkpoint-625",
            "already-complete receipt selection mismatch",
        )
    return receipt


def validate_training(
    root: Path,
    config: dict,
    fingerprint: str,
    checkpoints: dict,
    migration: dict | None = None,
) -> tuple[dict, dict]:
    training = load_json(root / "metrics/training.json")
    require(training.get("run_fingerprint") == fingerprint, "training fingerprint mismatch")
    require(
        training.get("global_steps") == MAX_STEPS,
        "training global_steps mismatch",
    )
    require(
        training.get("successful_updates") == checkpoints["successful_updates"]
        and training.get("skipped_updates") == checkpoints["skipped_updates"],
        "training progress differs from final checkpoint",
    )
    require(
        training["successful_updates"] + training["skipped_updates"] == MAX_STEPS,
        "training progress does not cover 625 boundaries",
    )
    require(training["successful_updates"] > 0, "no successful optimizer update")
    runtime = training.get("runtime")
    require(isinstance(runtime, dict), "training runtime is missing")
    if migration is None:
        for key, expected in EXPECTED_RUNTIME.items():
            require(runtime.get(key) == expected, f"runtime mismatch: {key}")
    else:
        actual_runtime = migration.get("actual_runtime")
        require(isinstance(actual_runtime, dict), "Kaggle migration runtime is missing")
        for key in (
            "compute_capability",
            "cuda",
            "gpu",
            "torch",
            "total_gib",
        ):
            require(
                actual_runtime.get(key) == runtime.get(key),
                f"Kaggle migration runtime differs from training metrics: {key}",
            )
        require(
            migration.get("single_visible_gpu") is True
            and actual_runtime.get("device_count") == 1,
            "Kaggle migration must use one visible GPU",
        )
        require(
            actual_runtime.get("compute_capability") == [7, 5]
            and isinstance(actual_runtime.get("gpu"), str)
            and "T4" in actual_runtime["gpu"],
            "Kaggle migration runtime is not the approved T4 profile",
        )
        require(
            nonnegative_finite_number(actual_runtime.get("free_gib"))
            and actual_runtime["free_gib"] > 0,
            "Kaggle migration free-memory measurement is invalid",
        )
    require(runtime.get("compute_capability") == [7, 5], "T4 capability mismatch")
    require(
        nonnegative_finite_number(runtime.get("total_gib"))
        and runtime["total_gib"] >= 12
        and nonnegative_finite_number(runtime.get("free_gib"))
        and runtime["free_gib"] > 0,
        "T4 memory identity is invalid",
    )
    validate_pilot_identity(training.get("pilot_adapter"))
    run_state = load_json(root / "run_state.json")
    require(
        run_state.get("status") == "complete"
        and run_state.get("run_fingerprint") == fingerprint
        and run_state.get("attempted_boundaries") == MAX_STEPS
        and run_state.get("successful_updates") == checkpoints["successful_updates"]
        and run_state.get("skipped_updates") == checkpoints["skipped_updates"]
        and run_state.get("evaluation_versions") == list(EVAL_VERSIONS),
        "run state is not the completed fixed main run",
    )
    validate_main_receipt(root, fingerprint, checkpoints)
    recovery = load_json(root / "checkpoint_recovery.json")
    selected_step = recovery.get("selected_step")
    selected_path_value = recovery.get("selected_path")
    require(
        recovery.get("action")
        in {
            "start_main_step_0",
            "resume_main_training",
            "resume_final_evaluation",
        },
        "checkpoint recovery action is unsupported",
    )
    require(
        selected_step is None
        or (
            type(selected_step) is int
            and 1 <= selected_step <= MAX_STEPS
            and isinstance(selected_path_value, str)
            and Path(selected_path_value).name == f"checkpoint-{selected_step}"
            and Path(selected_path_value).parent.name == "checkpoints"
        ),
        "checkpoint recovery selection is malformed",
    )
    require(
        isinstance(recovery.get("rejected"), list),
        "checkpoint recovery has malformed rejected-checkpoint diagnostics",
    )
    amp_events_path = root / "amp_events.jsonl"
    if amp_events_path.is_file():
        amp_events = read_jsonl(amp_events_path)
        require(
            len(amp_events) == checkpoints["skipped_updates"],
            "AMP event count differs from checkpoint progress",
        )
    else:
        require(
            checkpoints["skipped_updates"] == 0,
            "AMP skips are recorded without AMP event evidence",
        )
    return training, run_state


def validate_migration_record(root: Path, fingerprint: str) -> dict:
    migration = load_json(root / "kaggle_migration.json")
    require(
        migration.get("schema_version") == 1
        and migration.get("mode") == "kaggle_native_checkpoint_continuation",
        "Kaggle migration record schema mismatch",
    )
    require(
        migration.get("run_name") == MAIN_RUN_NAME
        and migration.get("run_fingerprint") == fingerprint,
        "Kaggle migration run identity mismatch",
    )
    require(
        migration.get("source_platform") == "Colab"
        and migration.get("target_platform") == "Kaggle",
        "Kaggle migration platform identity mismatch",
    )
    for key, expected in EXPECTED_KAGGLE_MIGRATION.items():
        require(
            migration.get(key) == expected,
            f"Kaggle migration anchor mismatch: {key}",
        )
    source_kind = migration.get("native_recovery_source_kind")
    require(
        source_kind in {"zip", "extracted_directory"},
        "Kaggle migration recovery source kind is malformed",
    )
    require(
        valid_sha256(migration.get("native_recovery_manifest_sha256")),
        "Kaggle migration recovery manifest hash is malformed",
    )
    recovery_zip_sha256 = migration.get("native_recovery_zip_sha256")
    require(
        (
            source_kind == "zip"
            and valid_sha256(recovery_zip_sha256)
        )
        or (
            source_kind == "extracted_directory"
            and recovery_zip_sha256 is None
        ),
        "Kaggle migration recovery ZIP identity is malformed",
    )
    require(
        migration.get("input_bundle_sha256") == EXPECTED_BUNDLE_SHA256,
        "Kaggle migration input ZIP mismatch",
    )
    require(
        migration.get("pilot_adapter_config_sha256")
        == PILOT_ADAPTER_CONFIG_SHA256
        and migration.get("pilot_adapter_model_sha256")
        == PILOT_ADAPTER_MODEL_SHA256,
        "Kaggle migration pilot adapter mismatch",
    )
    require(
        migration.get("package_pins") == PACKAGE_PINS,
        "Kaggle migration package pins mismatch",
    )
    require(
        migration.get("cross_environment_continuation") is True
        and migration.get("bitwise_equivalence_claimed") is False,
        "Kaggle migration claim boundary mismatch",
    )
    original = migration.get("original_runtime")
    require(
        isinstance(original, dict)
        and original.get("gpu") == "Tesla T4"
        and original.get("torch") == "2.14.1+cu130"
        and original.get("cuda") == "13.0",
        "Kaggle migration original runtime provenance mismatch",
    )
    return migration


def validate_progress_files(root: Path, fingerprint: str) -> None:
    expected_prompt_rows = EVAL_QUESTIONS * len(CONDITIONS)
    for version in EVAL_VERSIONS:
        progress = load_json(
            root / f"evaluation_progress_course_test_{version}.json"
        )
        require(
            progress.get("version") == version
            and progress.get("total") == expected_prompt_rows
            and progress.get("completed") == expected_prompt_rows,
            f"evaluation progress mismatch: {version}",
        )
    live = load_json(root / "live_progress.json")
    require(
        live.get("attempted_boundaries") == MAX_STEPS
        and live.get("successful_updates", 0)
        + live.get("skipped_updates", 0)
        == MAX_STEPS,
        "live progress disagrees with the completed run",
    )


def validate_evaluation_error_logs(
    root: Path,
    prompts: list[dict],
) -> list[dict]:
    prompt_by_key = {
        (row["question_id"], row["condition"]): row for row in prompts
    }
    errors = []
    for path in sorted(root.glob("evaluation_errors_*.jsonl")):
        for row in read_jsonl(path):
            key = (row.get("question_id"), row.get("condition"))
            require(key in prompt_by_key, f"evaluation error has unknown row: {key}")
            require(
                row.get("version") in EVAL_VERSIONS
                and isinstance(row.get("error"), str)
                and row["error"],
                f"malformed evaluation error row: {path.name}",
            )
            require(
                row.get("prompt_sha256")
                == prompt_by_key[key]["prompt_sha256"],
                f"evaluation error prompt mismatch: {key}",
            )
            errors.append(
                {
                    "file": path.name,
                    "version": row["version"],
                    "question_id": key[0],
                    "condition": key[1],
                    "error": row["error"],
                }
            )
    return errors


def validate_tables(
    root: Path,
    analysis: dict,
    rows_by_version: dict[str, list[dict]],
    staging: Path,
) -> None:
    table_dir = staging / "recomputed_tables"
    table_dir.mkdir()
    write_course_test_tables(
        table_dir,
        analysis=analysis,
        rows_by_version=rows_by_version,
    )
    for name in ("course_test_metrics.csv", "course_test_paired.csv"):
        require(
            (table_dir / name).read_bytes() == (root / name).read_bytes(),
            f"stored {name} differs from raw recomputation",
        )
    shutil.rmtree(table_dir)


def assert_json_equal(observed: object, expected: object, label: str) -> None:
    if isinstance(observed, float) or isinstance(expected, float):
        require(
            isinstance(observed, (int, float))
            and isinstance(expected, (int, float))
            and math.isclose(observed, expected, rel_tol=1e-12, abs_tol=1e-12),
            f"{label} numeric mismatch",
        )
        return
    if isinstance(observed, dict) and isinstance(expected, dict):
        require(set(observed) == set(expected), f"{label} keys differ")
        for key in observed:
            assert_json_equal(observed[key], expected[key], f"{label}.{key}")
        return
    if isinstance(observed, list) and isinstance(expected, list):
        require(len(observed) == len(expected), f"{label} length differs")
        for index, (left, right) in enumerate(
            zip(observed, expected, strict=True)
        ):
            assert_json_equal(left, right, f"{label}[{index}]")
        return
    require(observed == expected, f"{label} differs")


def audit_archive(
    *,
    archive_path: Path,
    bundle_zip: Path,
    output_dir: Path,
    expected_fingerprint: str = EXPECTED_RUN_FINGERPRINT,
    migration_mode: bool = False,
) -> dict:
    require(archive_path.is_file(), f"archive not found: {archive_path}")
    require(bundle_zip.is_file(), f"input bundle not found: {bundle_zip}")
    require(not output_dir.exists(), f"output directory already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".main-result-audit-", dir=output_dir.parent))
    try:
        require(
            bundle_zip.stat().st_size == EXPECTED_BUNDLE_BYTES,
            "main input bundle byte count mismatch",
        )
        require(
            sha256_file(bundle_zip) == EXPECTED_BUNDLE_SHA256,
            "main input bundle SHA-256 mismatch",
        )
        input_dir = staging / "input_bundle"
        safe_extract_zip(bundle_zip, input_dir)
        verify_manifest_files(input_dir)
        bundle = validate_input_bundle(input_dir, bundle_zip)
        extracted = staging / "extracted"
        safe_extract_zip(archive_path, extracted)
        validate_required_evidence(extracted, migration_mode=migration_mode)
        export_manifest, export_manifest_sha = validate_export_manifest(extracted)
        config, fingerprint = validate_run_config(
            extracted,
            bundle,
            input_dir,
            bundle_zip,
            expected_fingerprint=expected_fingerprint,
        )
        if "run_name" in export_manifest:
            require(
                export_manifest["run_name"] == MAIN_RUN_NAME,
                "export manifest run name mismatch",
            )
        require(
            export_manifest.get("run_fingerprint") == fingerprint,
            "export manifest run fingerprint mismatch",
        )
        expected_scope = (
            "JSON/JSONL/CSV evidence only; binary checkpoint state stays separate"
            if migration_mode
            else "JSON/JSONL/CSV evidence only; binary checkpoint state stays on Drive"
        )
        require(
            export_manifest.get("scope") == expected_scope,
            "export manifest scope mismatch",
        )
        validate_adapter_config(extracted / "adapter/adapter_config.json")
        checkpoints = checkpoint_audit(extracted, fingerprint)
        migration = (
            validate_migration_record(extracted, fingerprint)
            if migration_mode
            else None
        )
        training, run_state = validate_training(
            extracted,
            config,
            fingerprint,
            checkpoints,
            migration=migration,
        )
        marker, adapter_linkage = validate_completion_and_adapters(
            extracted,
            config,
            fingerprint,
            checkpoints,
        )
        require(
            training.get("adapter") == adapter_linkage["adapter_manifest"],
            "training adapter manifest differs from top-level adapter manifest",
        )
        rows_by_version = validate_predictions(
            extracted,
            bundle["course"]["prompts"],
            fingerprint,
        )
        analysis = recompute_analysis(
            extracted,
            bundle["course"],
            rows_by_version,
            fingerprint,
        )
        validate_tables(extracted, analysis, rows_by_version, staging)
        validate_progress_files(extracted, fingerprint)
        evaluation_errors = validate_evaluation_error_logs(
            extracted,
            bundle["course"]["prompts"],
        )

        binary_absent = sorted(
            set(checkpoints["absent_binary_files"])
            | set(adapter_linkage["absent_binary_files"])
        )
        warnings = []
        if checkpoints["skipped_updates"]:
            warnings.append(
                "AMP skipped one or more attempted boundaries; attempted, "
                "successful and skipped counts are reported separately."
            )
        if evaluation_errors:
            warnings.append(
                f"{len(evaluation_errors)} earlier generation errors were "
                "retained; final prediction rows contain no errors."
            )
        audit = {
            "schema_version": 1,
            "status": "passed",
            "run_name": MAIN_RUN_NAME,
            "run_fingerprint": fingerprint,
            "source_archive": {
                "name": archive_path.name,
                "bytes": archive_path.stat().st_size,
                "sha256": sha256_file(archive_path),
            },
            "input_bundle": {
                "name": bundle_zip.name,
                "bytes": bundle_zip.stat().st_size,
                "sha256": sha256_file(bundle_zip),
            },
            "export_manifest_sha256": export_manifest_sha,
            "model_id": EXPECTED_MODEL_ID,
            "model_revision": EXPECTED_MODEL_REVISION,
            "migration_mode": migration_mode,
            "runtime": training["runtime"],
            "attempted_boundaries": MAX_STEPS,
            "successful_updates": checkpoints["successful_updates"],
            "skipped_updates": checkpoints["skipped_updates"],
            "final_checkpoint_step": checkpoints["final_step"],
            "training_rows": len(bundle["training"]),
            "course_test_questions": len(bundle["course"]["answers"]),
            "conditions": list(CONDITIONS),
            "versions": list(EVAL_VERSIONS),
            "prediction_rows": sum(len(rows) for rows in rows_by_version.values()),
            "evaluation_error_events": evaluation_errors,
            "analysis": analysis,
            "files_absent_from_compact_export": binary_absent,
            "binary_files_absent_from_compact_export": binary_absent,
            "claims": {
                "native_t4_main_run_verified_from_compact_artifacts": True,
                "complete_318_question_three_version_comparison": True,
                "binary_checkpoint_files_independently_rehashed": False,
                "checkpoint_binary_hashes_runtime_attested_only": True,
                "independent_scaler_state_equality_verified": False,
                "deleted_vm_live_drive_reconnection_verified": False,
                "course_test_historically_inspected": True,
                "one_training_seed_only": True,
                "onek_vs_5k_context_confounded": True,
                "validated_kaggle_migration": migration_mode,
            },
            "warnings": warnings,
        }
        if migration is not None:
            audit["kaggle_migration"] = migration

        raw_dir = staging / "raw"
        raw_dir.mkdir()
        for relative in sorted(
            item.relative_to(extracted).as_posix()
            for item in extracted.rglob("*")
            if item.is_file()
        ):
            destination = raw_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(extracted / relative, destination)
        exports_dir = staging / "exports"
        exports_dir.mkdir()
        shutil.copy2(archive_path, exports_dir / archive_path.name)
        require(
            sha256_file(exports_dir / archive_path.name) == audit["source_archive"]["sha256"],
            "copied source archive hash mismatch",
        )
        audit["raw_files"] = sorted(
            item.relative_to(staging).as_posix()
            for item in raw_dir.rglob("*")
            if item.is_file()
        )
        atomic_write_json(staging / "audit.json", audit)

        metric_rows = []
        paired_rows = []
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
        csv_write(
            staging / "metrics.csv",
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
        for pair_name, pair in analysis["pairwise"].items():
            left, right = PAIR_VERSIONS[pair_name]
            for condition in CONDITIONS:
                for qid in sorted(
                    row["question_id"]
                    for row in rows_by_version[left]
                    if row["condition"] == condition
                ):
                    left_score = pair["metrics"]["base"][condition]["per_question"][qid]
                    right_score = pair["metrics"]["adapted"][condition]["per_question"][qid]
                    paired_rows.append(
                        {
                            "pair": pair_name,
                            "question_id": qid,
                            "condition": condition,
                            "left_version": left,
                            "right_version": right,
                            "left_prediction": next(
                                row["prediction"]
                                for row in rows_by_version[left]
                                if row["question_id"] == qid
                                and row["condition"] == condition
                            ),
                            "right_prediction": next(
                                row["prediction"]
                                for row in rows_by_version[right]
                                if row["question_id"] == qid
                                and row["condition"] == condition
                            ),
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
        csv_write(
            staging / "paired_transitions.csv",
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
        markdown = [
            "# Main 5k Kaggle continuation audit" if migration_mode else "# Main 5k Colab audit",
            "",
            f"- Status: **{audit['status']}**",
            f"- Run fingerprint: `{fingerprint}`",
            f"- Input ZIP: `{EXPECTED_BUNDLE_SHA256}`",
            f"- Model: `{EXPECTED_MODEL_ID}` at `{EXPECTED_MODEL_REVISION}`",
            f"- Training: **{audit['training_rows']} rows / {MAX_STEPS} attempted boundaries**",
            f"- Successful updates: **{audit['successful_updates']}**",
            f"- Skipped updates: **{audit['skipped_updates']}**",
            f"- Evaluation rows: **{audit['prediction_rows']}**",
            f"- Questions: **{audit['course_test_questions']}**",
            "",
            "The compact export was replayed against the tracked input ZIP. Official",
            "TriviaQA metrics, pairwise transitions and bootstrap intervals were",
            "recomputed from raw predictions. The 318-question course test was",
            "historically inspected and is reused, not untouched confirmation.",
            "",
            "Checkpoint binaries are stored separately from the compact export. Their",
            "manifest hashes are runtime attestations and were not independently",
            "rehashed by this compact-export audit. This audit does not establish",
            "independent scaler/optimizer equality or native runtime recovery.",
            "",
            "The historical 1k adapter used natural top-five BM25 contexts while the",
            "5k adapter used gold-selected support plus BM25 distractors. Their",
            "comparison does not isolate training-set size.",
            "",
        ]
        (staging / "audit.md").write_text("\n".join(markdown), encoding="utf-8")
        shutil.rmtree(extracted)
        shutil.rmtree(input_dir)
        os.replace(staging, output_dir)
        return audit
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--bundle-zip", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--migration-mode", action="store_true")
    args = parser.parse_args(argv)
    audit = audit_archive(
        archive_path=args.archive.resolve(),
        bundle_zip=args.bundle_zip.resolve(),
        output_dir=args.output_dir.resolve(),
        migration_mode=args.migration_mode,
    )
    print(json.dumps(audit, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
