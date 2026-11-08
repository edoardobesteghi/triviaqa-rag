#!/usr/bin/env python3
"""Audit and import one compact Colab result export."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path, PurePosixPath


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from triviaqa_rag.colab_finetuning import (  # noqa: E402
    PACKAGE_PINS,
    atomic_write_json,
    checkpoint_fingerprint,
    read_jsonl,
    safe_extract_zip,
    sha256_file,
    stable_hash,
    verify_manifest_files,
)
from triviaqa_rag.official_scorer import (  # noqa: E402
    evaluate_triviaqa,
    exact_match_score,
    get_ground_truths,
    metric_max_over_ground_truths,
)
from scripts.colab_qlora_resume import (  # noqa: E402
    LEARNING_RATE,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_RANK,
    MAX_NEW_TOKENS,
    MODEL_ID,
    MODEL_REVISION,
    SEED,
    SEQUENCE_BUDGET,
    profile_settings,
)


EXPECTED_RUNTIME = {
    "cuda": "13.0",
    "gpu": "Tesla T4",
    "torch": "2.14.1+cu130",
}
PROFILE_SPECS = {
    profile: profile_settings(profile, 1000)
    for profile in ("smoke", "pilot")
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
REQUIRED_CHECKPOINT_INVENTORY = {
    "adapter_config.json",
    "adapter_model.safetensors",
    "amp_progress.json",
    "optimizer.pt",
    "rng_state.pth",
    "scaler.pt",
    "scheduler.pt",
    "trainer_state.json",
    "training_args.bin",
}
REQUIRED_RUN_INVENTORY = {
    "run_config.json",
    "input/triviaqa_colab_bundle.zip",
    "metrics/training.json",
    "metrics/base.json",
    "metrics/adapted.json",
    "predictions/base.jsonl",
    "predictions/adapted.jsonl",
    "adapter/adapter_config.json",
    "adapter/adapter_model.safetensors",
    "adapter_manifest.json",
    "comparison.json",
}
OMITTED_CHECKPOINT_BINARIES = {
    "adapter_model.safetensors",
    "optimizer.pt",
    "rng_state.pth",
    "scaler.pt",
    "scheduler.pt",
    "training_args.bin",
}
OMITTED_RUN_BINARIES = {
    "adapter/adapter_model.safetensors",
    "input/triviaqa_colab_bundle.zip",
}
OPTIONAL_CHECKPOINT_AUXILIARIES = {"README.md"}


class AuditError(RuntimeError):
    """Raised when compact evidence fails a required contract check."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AuditError(message)


def load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"{path}: expected a JSON object")
    return value


def valid_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def validate_adapter_config(root: Path) -> dict:
    config = load_json(root / "adapter/adapter_config.json")
    require(
        config.get("base_model_name_or_path") == MODEL_ID,
        "adapter base model mismatch",
    )
    require(config.get("peft_type") == "LORA", "adapter type mismatch")
    require(config.get("peft_version") == PACKAGE_PINS["peft"], "PEFT version mismatch")
    require(config.get("task_type") == "CAUSAL_LM", "adapter task type mismatch")
    require(config.get("bias") == "none", "adapter bias setting changed")
    require(config.get("r") == LORA_RANK, "LoRA rank mismatch")
    require(config.get("lora_alpha") == LORA_ALPHA, "LoRA alpha mismatch")
    require(config.get("lora_dropout") == LORA_DROPOUT, "LoRA dropout mismatch")
    require(
        set(config.get("target_modules") or []) == EXPECTED_LORA_TARGETS,
        "LoRA target modules mismatch",
    )
    return config


def safe_relative(value: str) -> str:
    path = PurePosixPath(value)
    require(
        not path.is_absolute() and ".." not in path.parts and "\\" not in value,
        f"unsafe export path: {value}",
    )
    return path.as_posix()


def validate_required_result_evidence(root: Path, profile: str) -> None:
    required = [
        "RUN_COMPLETE.json",
        "adapter/adapter_config.json",
        "adapter_manifest.json",
        "checkpoint_recovery.json",
        "comparison.json",
        "export_manifest.json",
        "metrics/adapted.json",
        "metrics/base.json",
        "metrics/training.json",
        "predictions/adapted.jsonl",
        "predictions/base.jsonl",
        "run_config.json",
        "run_state.json",
    ]
    if profile == "smoke":
        required.extend(
            [
                "receipts/smoke-first-process.json",
                "receipts/smoke-resume-process.json",
                "smoke_receipt.json",
            ]
        )
    for checkpoint in (root / "checkpoints").glob("checkpoint-*"):
        if not checkpoint.is_dir():
            continue
        required.extend(
            (checkpoint / relative).relative_to(root).as_posix()
            for relative in (
                "COMPLETE.json",
                "adapter_config.json",
                "amp_progress.json",
                "checkpoint_manifest.json",
                "trainer_state.json",
            )
        )
    missing = [relative for relative in required if not (root / relative).is_file()]
    require(not missing, f"compact export omits required evidence: {missing}")


def validate_export_manifest(root: Path) -> tuple[dict, str]:
    path = root / "export_manifest.json"
    manifest = load_json(path)
    entries = manifest.get("files")
    require(isinstance(entries, list) and entries, "export_manifest has no files")
    listed = {}
    for entry in entries:
        require(isinstance(entry, dict), "export manifest entry is not an object")
        relative = safe_relative(entry.get("path", ""))
        require(relative not in listed, f"duplicate export path: {relative}")
        expected_hash = entry.get("sha256")
        require(valid_sha256(expected_hash), f"malformed export hash: {relative}")
        expected_bytes = entry.get("bytes")
        require(
            type(expected_bytes) is int and expected_bytes >= 0,
            f"malformed export byte count: {relative}",
        )
        item = root / relative
        require(item.is_file(), f"export file missing: {relative}")
        require(item.stat().st_size == expected_bytes, f"export size mismatch: {relative}")
        require(sha256_file(item) == expected_hash, f"export hash mismatch: {relative}")
        listed[relative] = entry
    actual = {
        item.relative_to(root).as_posix()
        for item in root.rglob("*")
        if item.is_file() and item.relative_to(root).as_posix() != "export_manifest.json"
    }
    require(actual == set(listed), "export manifest does not cover the archive exactly")
    return manifest, sha256_file(path)


def compare_metrics(observed: dict, recomputed: dict, label: str) -> None:
    for key, expected in recomputed.items():
        require(
            observed.get(key) == expected,
            f"{label} metric mismatch for {key}: {observed.get(key)} != {expected}",
        )


def profile_for(root: Path) -> str:
    profile = load_json(root / "run_config.json").get("profile")
    require(profile in PROFILE_SPECS, f"unsupported run profile: {profile}")
    return profile


def validate_config(root: Path, bundle_dir: Path, bundle_zip: Path, profile: str) -> dict:
    config = load_json(root / "run_config.json")
    inputs = config.get("fingerprint_inputs")
    require(isinstance(inputs, dict), "run config has no fingerprint inputs")
    settings = inputs.get("settings", {})
    expected_settings = profile_settings(profile, 1000)
    require(config.get("profile") == profile, "run config profile mismatch")
    require(config.get("schema_version") == 1, "run config schema mismatch")
    require(config.get("run_name") == expected_settings["run_name"], "unexpected run name")
    require(inputs.get("run_name") == expected_settings["run_name"], "unexpected fingerprint run name")
    require(inputs.get("arm") == "natural_noisy", "unexpected training arm")
    require(inputs.get("seed") == SEED, "training seed mismatch")
    require(inputs.get("model_id") == MODEL_ID, "model id mismatch")
    require(inputs.get("model_revision") == MODEL_REVISION, "model revision mismatch")
    require(valid_sha256(inputs.get("model_config_sha256")), "model config hash is malformed")
    require(inputs.get("package_versions") == PACKAGE_PINS, "package pins changed")
    require(
        inputs.get("bundle_sha256") == sha256_file(bundle_zip),
        "bundle SHA-256 mismatch",
    )
    require(
        inputs.get("protocol_sha256") == sha256_file(bundle_dir / "protocol.json"),
        "protocol hash mismatch",
    )
    require(settings == expected_settings, "canonical profile settings changed")
    require(
        settings["learning_rate"] == LEARNING_RATE
        and settings["lora_rank"] == LORA_RANK
        and settings["lora_alpha"] == LORA_ALPHA
        and settings["lora_dropout"] == LORA_DROPOUT
        and settings["sequence_budget"] == SEQUENCE_BUDGET
        and settings["max_new_tokens"] == MAX_NEW_TOKENS,
        "canonical model/training constants changed",
    )
    expected_fingerprint = checkpoint_fingerprint(inputs)
    require(
        config.get("fingerprint") == expected_fingerprint,
        "run fingerprint does not recompute",
    )
    return config


def validate_bundle_contract(
    bundle_dir: Path,
    bundle_zip: Path,
    config: dict,
    profile: str,
) -> tuple[dict, list[dict], list[dict], list[dict]]:
    manifest = verify_manifest_files(bundle_dir)
    protocol = load_json(bundle_dir / "protocol.json")
    prompts = read_jsonl(bundle_dir / "validation_prompts.jsonl")
    answers = read_jsonl(bundle_dir / "validation_answers.jsonl")
    training = read_jsonl(bundle_dir / "train_examples.jsonl")
    spec = PROFILE_SPECS[profile]
    require(len(prompts) == 100 and len(answers) == 100, "development count changed")
    require(len(training) == 1000, "training count changed")
    prompts = prompts[: spec["eval_questions"]]
    answers = answers[: spec["eval_questions"]]
    training = training[: spec["train_examples"]]
    require(
        [row["question_id"] for row in prompts]
        == [row["question_id"] for row in answers],
        "prompt and answer IDs differ",
    )
    require(
        config["fingerprint_inputs"]["train_ids_sha256"]
        == stable_hash([row["question_id"] for row in training]),
        "selected training ID fingerprint changed",
    )
    require(
        config["fingerprint_inputs"]["prompt_set_sha256"]
        == stable_hash([row["question_id"] for row in prompts]),
        "development prompt-set fingerprint changed",
    )
    require(
        protocol.get("data_boundary")
        == {
            "training": "original split train (wikipedia-train.json[7900:])",
            "validation": "validation[0:100], already exposed development",
            "test_accessed": False,
            "confirmation_reserve_accessed": False,
        },
        "scientific data boundary changed",
    )
    require(
        manifest.get("hashes", {}).get("train_ids")
        == "124933f960606b115d7fa3ada6219cde4cd4e4cdf5b631d981eb86bd0a8a4e34",
        "bundle training-ID hash changed",
    )
    return manifest, prompts, answers, training


def validate_predictions(
    root: Path,
    prompts: list[dict],
    fingerprint: str,
    stage: str,
) -> list[dict]:
    rows = read_jsonl(root / f"predictions/{stage}.jsonl")
    expected = [row["question_id"] for row in prompts]
    require([row.get("question_id") for row in rows] == expected, f"{stage} ID/order mismatch")
    prompt_by_id = {row["question_id"]: row for row in prompts}
    for row in rows:
        qid = row["question_id"]
        require(row.get("stage") == stage, f"{stage} stage label mismatch: {qid}")
        require(
            row.get("run_fingerprint") == fingerprint,
            f"{stage} run fingerprint mismatch: {qid}",
        )
        require(
            row.get("prompt_sha256") == prompt_by_id[qid]["prompt_sha256"],
            f"{stage} prompt hash mismatch: {qid}",
        )
        require(
            row.get("input_tokens") == prompt_by_id[qid]["input_tokens"],
            f"{stage} input-token mismatch: {qid}",
        )
        require(isinstance(row.get("prediction"), str) and row["prediction"].strip(), f"{stage} empty prediction: {qid}")
    return rows


def score_stage(rows: list[dict], answers: list[dict]) -> tuple[dict, dict[str, bool]]:
    ground_truth = {row["question_id"]: row["answer_object"] for row in answers}
    predictions = {row["question_id"]: row["prediction"] for row in rows}
    metrics = evaluate_triviaqa(
        ground_truth,
        predictions,
        qid_list=[row["question_id"] for row in rows],
        mute=True,
    )
    correct = {}
    for qid, prediction in predictions.items():
        aliases = get_ground_truths(ground_truth[qid])
        correct[qid] = metric_max_over_ground_truths(
            exact_match_score,
            prediction,
            aliases,
        )
    return metrics, correct


def checkpoint_audit(root: Path, fingerprint: str, expected_step: int) -> dict:
    root_checkpoints = root / "checkpoints"
    checkpoint_dirs = []
    for item in root_checkpoints.iterdir():
        if not item.is_dir() or not item.name.startswith("checkpoint-"):
            continue
        suffix = item.name.removeprefix("checkpoint-")
        require(suffix.isdigit(), f"invalid checkpoint directory: {item.name}")
        checkpoint_dirs.append((int(suffix), item))
    checkpoint_dirs = [item for _step, item in sorted(checkpoint_dirs)]
    require(checkpoint_dirs, "no compact checkpoint evidence")
    absent = []
    records = []
    for checkpoint in checkpoint_dirs:
        step = int(checkpoint.name.split("-")[-1])
        manifest = load_json(checkpoint / "checkpoint_manifest.json")
        marker = load_json(checkpoint / "COMPLETE.json")
        state = load_json(checkpoint / "trainer_state.json")
        progress = load_json(checkpoint / "amp_progress.json")
        manifest_step = manifest.get("step")
        marker_step = marker.get("step")
        trainer_step = state.get("global_step")
        require(
            type(manifest_step) is int
            and type(marker_step) is int
            and type(trainer_step) is int
            and manifest_step == marker_step == trainer_step == step,
            f"{checkpoint.name} integer step fields disagree",
        )
        require(manifest.get("fingerprint") == fingerprint, f"{checkpoint.name} fingerprint mismatch")
        require(marker.get("fingerprint") == fingerprint, f"{checkpoint.name} marker fingerprint mismatch")
        require(
            marker.get("manifest_sha256")
            == sha256_file(checkpoint / "checkpoint_manifest.json"),
            f"{checkpoint.name} manifest hash mismatch",
        )
        hashes = manifest.get("files")
        require(isinstance(hashes, dict), f"{checkpoint.name} has no file inventory")
        require(
            REQUIRED_CHECKPOINT_INVENTORY <= set(hashes),
            f"{checkpoint.name} omits required checkpoint files",
        )
        for relative, expected in hashes.items():
            require(valid_sha256(expected), f"{checkpoint.name} malformed hash: {relative}")
            item = checkpoint / safe_relative(relative)
            if item.is_file():
                require(sha256_file(item) == expected, f"{checkpoint.name} hash mismatch: {relative}")
            elif relative in OPTIONAL_CHECKPOINT_AUXILIARIES:
                continue
            elif relative in OMITTED_CHECKPOINT_BINARIES:
                absent.append(f"{checkpoint.relative_to(root).as_posix()}/{relative}")
            else:
                raise AuditError(f"{checkpoint.name} omits non-binary evidence: {relative}")
        successful = progress.get("successful_updates")
        skipped = progress.get("skipped_updates")
        saved_steps = progress.get("saved_steps")
        require(
            type(successful) is int
            and type(skipped) is int
            and successful >= 0
            and skipped >= 0
            and successful + skipped == step,
            f"{checkpoint.name} invalid progress accounting",
        )
        require(
            isinstance(saved_steps, list)
            and step in saved_steps
            and all(type(value) is int and value > 0 for value in saved_steps),
            f"{checkpoint.name} does not record its saved step",
        )
        records.append(
            {
                "step": step,
                "successful_updates": successful,
                "skipped_updates": skipped,
                "manifest": manifest,
            }
        )
    final = records[-1]
    require(final["step"] == expected_step, "final checkpoint step does not match max_steps")
    return {
        "checkpoints": records,
        "final_step": final["step"],
        "successful_updates": final["successful_updates"],
        "skipped_updates": final["skipped_updates"],
        "absent_files": absent,
    }


def validate_smoke_receipts(
    root: Path,
    fingerprint: str,
    run_name: str,
) -> dict:
    first = load_json(root / "receipts/smoke-first-process.json")
    resumed = load_json(root / "receipts/smoke-resume-process.json")
    aggregate = load_json(root / "smoke_receipt.json")
    require(first.get("run_fingerprint") == fingerprint, "first receipt fingerprint mismatch")
    require(resumed.get("run_fingerprint") == fingerprint, "resume receipt fingerprint mismatch")
    require(
        (first.get("start_step"), first.get("end_step"), first.get("status"))
        == (0, 1, "checkpointed_stop"),
        "first process is not the original 0->1 stop",
    )
    require(
        (resumed.get("start_step"), resumed.get("end_step"), resumed.get("status"))
        == (1, 2, "complete"),
        "resume process is not the original 1->2 completion",
    )
    require(first.get("successful_updates") == 1 and first.get("skipped_updates") == 0, "first progress mismatch")
    require(
        resumed.get("successful_updates") == 2
        and resumed.get("skipped_updates") == 0,
        "resume progress mismatch",
    )
    resumed_from = PurePosixPath(str(resumed.get("resumed_from", "")))
    require(
        resumed_from.name == "checkpoint-1"
        and resumed_from.parent.name == "checkpoints"
        and resumed_from.parent.parent.name == run_name,
        "resume receipt does not name the expected checkpoint-1",
    )
    require(
        aggregate.get("run_fingerprint") == fingerprint,
        "aggregate smoke receipt fingerprint mismatch",
    )
    require(
        aggregate.get("receipt_revalidated_against_artifacts") is True,
        "aggregate smoke receipt was not artifact-validated",
    )
    require(
        aggregate.get("first_process") == first
        and aggregate.get("resume_process") == resumed,
        "aggregate receipt replaced the original process receipts",
    )
    require(
        aggregate.get("training_progress")
        == {"successful_updates": 2, "skipped_updates": 0},
        "aggregate smoke progress mismatch",
    )
    return {"first": first, "resumed": resumed, "aggregate": aggregate}


def csv_write(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def audit_archive(
    *,
    archive_path: Path,
    bundle_dir: Path,
    bundle_zip: Path,
    output_dir: Path,
    requested_profile: str | None,
) -> dict:
    require(archive_path.is_file(), f"archive not found: {archive_path}")
    require(not output_dir.exists(), f"output directory already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".colab-audit-", dir=output_dir.parent))
    try:
        extracted = staging / "extracted"
        safe_extract_zip(archive_path, extracted)
        profile = profile_for(extracted)
        validate_required_result_evidence(extracted, profile)
        export_manifest, export_manifest_sha = validate_export_manifest(extracted)
        require(
            requested_profile is None or requested_profile == profile,
            f"requested profile {requested_profile} differs from export {profile}",
        )
        config = validate_config(extracted, bundle_dir, bundle_zip, profile)
        _bundle_manifest, prompts, answers, training = validate_bundle_contract(
            bundle_dir,
            bundle_zip,
            config,
            profile,
        )
        fingerprint = config["fingerprint"]
        require(
            export_manifest.get("run_name") == config["run_name"],
            "export manifest run name mismatch",
        )
        require(
            export_manifest.get("run_fingerprint") == fingerprint,
            "export manifest run fingerprint mismatch",
        )
        run_state = load_json(extracted / "run_state.json")
        require(
            run_state.get("status") == "complete"
            and run_state.get("profile") == profile
            and run_state.get("run_fingerprint") == fingerprint,
            "run state does not match completed config",
        )
        validate_adapter_config(extracted)
        base_rows = validate_predictions(extracted, prompts, fingerprint, "base")
        adapted_rows = validate_predictions(extracted, prompts, fingerprint, "adapted")
        base_metrics, base_correct = score_stage(base_rows, answers)
        adapted_metrics, adapted_correct = score_stage(adapted_rows, answers)
        observed_base = load_json(extracted / "metrics/base.json")
        observed_adapted = load_json(extracted / "metrics/adapted.json")
        for observed, recomputed, label in (
            (observed_base, base_metrics, "base"),
            (observed_adapted, adapted_metrics, "adapted"),
        ):
            compare_metrics(observed, recomputed, label)
            require(observed.get("questions") == len(prompts), f"{label} question count mismatch")
            require(observed.get("run_fingerprint") == fingerprint, f"{label} fingerprint mismatch")
            require(observed.get("stage") == label, f"{label} stage mismatch")
        comparison = load_json(extracted / "comparison.json")
        require(comparison.get("status") == "complete", "comparison is incomplete")
        require(comparison.get("run_fingerprint") == fingerprint, "comparison fingerprint mismatch")
        require(comparison.get("profile") == profile, "comparison profile mismatch")
        require(comparison.get("model") == MODEL_ID, "comparison model mismatch")
        require(
            comparison.get("model_revision") == MODEL_REVISION,
            "comparison model revision mismatch",
        )
        require(comparison.get("arm") == "natural_noisy", "comparison arm mismatch")
        require(
            comparison.get("development_only") is True,
            "comparison is not marked development-only",
        )
        require(comparison.get("questions") == len(prompts), "comparison question count mismatch")
        require(comparison.get("base", {}).get("exact_match") == base_metrics["exact_match"], "comparison base EM mismatch")
        require(comparison.get("base", {}).get("f1") == base_metrics["f1"], "comparison base F1 mismatch")
        require(comparison.get("adapted", {}).get("exact_match") == adapted_metrics["exact_match"], "comparison adapted EM mismatch")
        require(comparison.get("adapted", {}).get("f1") == adapted_metrics["f1"], "comparison adapted F1 mismatch")
        changed = sum(
            base["prediction"] != adapted["prediction"]
            for base, adapted in zip(base_rows, adapted_rows, strict=True)
        )
        require(comparison.get("changed_predictions") == changed, "changed prediction count mismatch")
        delta = {
            "exact_match": adapted_metrics["exact_match"] - base_metrics["exact_match"],
            "f1": adapted_metrics["f1"] - base_metrics["f1"],
        }
        require(comparison.get("delta") == delta, "metric delta mismatch")
        transitions = []
        for base, adapted in zip(base_rows, adapted_rows, strict=True):
            qid = base["question_id"]
            transitions.append(
                {
                    "question_id": qid,
                    "base_prediction": base["prediction"],
                    "adapted_prediction": adapted["prediction"],
                    "base_correct": base_correct[qid],
                    "adapted_correct": adapted_correct[qid],
                    "transition": (
                        "both_correct"
                        if base_correct[qid] and adapted_correct[qid]
                        else "gained"
                        if adapted_correct[qid]
                        else "lost"
                        if base_correct[qid]
                        else "both_incorrect"
                    ),
                }
            )
        training_metrics = load_json(extracted / "metrics/training.json")
        require(
            training_metrics.get("run_fingerprint") == fingerprint,
            "training metrics fingerprint mismatch",
        )
        runtime = training_metrics.get("runtime", {})
        for key, expected in EXPECTED_RUNTIME.items():
            require(runtime.get(key) == expected, f"runtime mismatch: {key}")
        require(runtime.get("compute_capability") == [7, 5], "T4 capability mismatch")
        checkpoint = checkpoint_audit(extracted, fingerprint, PROFILE_SPECS[profile]["max_steps"])
        require(
            training_metrics.get("global_steps") == checkpoint["final_step"],
            "training global steps differ from final checkpoint",
        )
        require(
            training_metrics.get("successful_updates") == checkpoint["successful_updates"]
            and training_metrics.get("skipped_updates") == checkpoint["skipped_updates"],
            "training progress differs from final checkpoint",
        )
        require(
            checkpoint["successful_updates"] + checkpoint["skipped_updates"]
            == PROFILE_SPECS[profile]["max_steps"],
            "attempted boundary count does not match max_steps",
        )
        run_complete = load_json(extracted / "RUN_COMPLETE.json")
        require(run_complete.get("status") == "complete", "run completion status is not complete")
        require(run_complete.get("fingerprint") == fingerprint, "RUN_COMPLETE fingerprint mismatch")
        require(
            REQUIRED_RUN_INVENTORY <= set(run_complete.get("files", {})),
            "RUN_COMPLETE artifact inventory is incomplete",
        )
        for relative, expected in run_complete["files"].items():
            require(isinstance(relative, str), "RUN_COMPLETE inventory key is not text")
            require(valid_sha256(expected), f"RUN_COMPLETE malformed hash: {relative}")
            item = extracted / safe_relative(relative)
            if item.is_file():
                require(sha256_file(item) == expected, f"RUN_COMPLETE hash mismatch: {relative}")
            elif relative in OMITTED_RUN_BINARIES:
                checkpoint["absent_files"].append(f"run:{relative}")
            else:
                raise AuditError(
                    f"RUN_COMPLETE lists missing non-binary evidence: {relative}"
                )
        adapter = load_json(extracted / "adapter_manifest.json")
        require(adapter.get("fingerprint") == fingerprint, "adapter manifest fingerprint mismatch")
        final_record = checkpoint["checkpoints"][-1]
        final_manifest = final_record["manifest"]["files"]
        require(
            training_metrics.get("adapter") == adapter,
            "training adapter manifest differs from top-level adapter manifest",
        )
        source = PurePosixPath(str(adapter.get("source_checkpoint", "")))
        require(
            source.name == f"checkpoint-{checkpoint['final_step']}"
            and source.parent.name == "checkpoints"
            and source.parent.parent.name == config["run_name"],
            "adapter source checkpoint identity mismatch",
        )
        require(
            final_manifest["adapter_model.safetensors"]
            == adapter["adapter_model_sha256"]
            == training_metrics["adapter"]["adapter_model_sha256"],
            "adapter weight hash attestations disagree",
        )
        require(
            final_manifest["adapter_config.json"]
            == adapter["adapter_config_sha256"]
            == training_metrics["adapter"]["adapter_config_sha256"],
            "adapter config hash attestations disagree",
        )
        require(
            run_complete["files"]["adapter/adapter_model.safetensors"]
            == adapter["adapter_model_sha256"],
            "RUN_COMPLETE adapter weight hash mismatch",
        )
        require(
            run_complete["files"]["adapter/adapter_config.json"]
            == adapter["adapter_config_sha256"]
            == sha256_file(extracted / "adapter/adapter_config.json"),
            "RUN_COMPLETE adapter config hash mismatch",
        )
        require(
            run_complete["files"]["input/triviaqa_colab_bundle.zip"]
            == config["fingerprint_inputs"]["bundle_sha256"],
            "RUN_COMPLETE bundle hash mismatch",
        )
        receipts = (
            validate_smoke_receipts(extracted, fingerprint, config["run_name"])
            if profile == "smoke"
            else None
        )
        if profile == "pilot" and checkpoint["skipped_updates"]:
            warnings = [
                "AMP skipped one or more attempted boundaries; completed boundaries are not all successful optimizer updates."
            ]
        else:
            warnings = []
        counts = {
            transition: sum(row["transition"] == transition for row in transitions)
            for transition in ("both_correct", "gained", "lost", "both_incorrect")
        }
        binary_suffixes = {
            "adapter_model.safetensors",
            "optimizer.pt",
            "rng_state.pth",
            "scaler.pt",
            "scheduler.pt",
            "training_args.bin",
            "triviaqa_colab_bundle.zip",
        }
        absent_binary = [
            item
            for item in checkpoint["absent_files"]
            if item.rsplit("/", 1)[-1] in binary_suffixes
        ]
        audit = {
            "schema_version": 1,
            "status": "passed",
            "profile": profile,
            "run_name": config["run_name"],
            "run_fingerprint": fingerprint,
            "source_archive": {
                "name": archive_path.name,
                "bytes": archive_path.stat().st_size,
                "sha256": sha256_file(archive_path),
            },
            "export_manifest_sha256": export_manifest_sha,
            "export_manifest": export_manifest,
            "bundle_sha256": config["fingerprint_inputs"]["bundle_sha256"],
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "runtime": runtime,
            "questions": len(prompts),
            "attempted_boundaries": PROFILE_SPECS[profile]["max_steps"],
            "successful_updates": checkpoint["successful_updates"],
            "skipped_updates": checkpoint["skipped_updates"],
            "final_checkpoint_step": checkpoint["final_step"],
            "metrics": {
                "base": base_metrics,
                "adapted": adapted_metrics,
                "delta": delta,
                "changed_predictions": changed,
                "paired_transitions": counts,
            },
            "smoke_receipts": receipts,
            "files_absent_from_compact_export": checkpoint["absent_files"],
            "binary_files_absent_from_compact_export": absent_binary,
            "claims": {
                "native_t4_integration_verified": True,
                "fresh_process_checkpoint_resume_verified": profile == "smoke",
                "five_question_smoke_is_software_test_only": profile == "smoke",
                "hundred_question_pilot_development_evidence": profile == "pilot",
                "binary_checkpoint_files_independently_rehashed": False,
                "attested_binary_hashes_available": True,
                "model_config_hash_independently_verified": False,
                "independent_scaler_state_equality_verified": False,
                "vm_browser_drive_reconnection_exercised": False,
            },
            "warnings": warnings,
        }
        raw_dir = staging / "raw"
        raw_dir.mkdir()
        for relative in sorted(export_manifest["files"], key=lambda item: item["path"]):
            destination = raw_dir / relative["path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(extracted / relative["path"], destination)
        shutil.copy2(extracted / "export_manifest.json", raw_dir / "export_manifest.json")
        audit["raw_files"] = sorted(
            item.relative_to(staging).as_posix()
            for item in raw_dir.rglob("*")
            if item.is_file()
        )
        atomic_write_json(staging / "audit.json", audit)
        metric_rows = [
            {
                "stage": "base",
                "questions": len(prompts),
                "exact_match": base_metrics["exact_match"],
                "f1": base_metrics["f1"],
            },
            {
                "stage": "adapted",
                "questions": len(prompts),
                "exact_match": adapted_metrics["exact_match"],
                "f1": adapted_metrics["f1"],
            },
            {
                "stage": "delta",
                "questions": len(prompts),
                "exact_match": delta["exact_match"],
                "f1": delta["f1"],
            },
        ]
        csv_write(
            staging / "metrics.csv",
            ["stage", "questions", "exact_match", "f1"],
            metric_rows,
        )
        csv_write(
            staging / "paired_transitions.csv",
            [
                "question_id",
                "base_prediction",
                "adapted_prediction",
                "base_correct",
                "adapted_correct",
                "transition",
            ],
            transitions,
        )
        conclusion = (
            "Five-question software integration test only; not accuracy evidence."
            if profile == "smoke"
            else "One-hundred-question exposed development evaluation; not held-out confirmation."
        )
        markdown = [
            f"# Colab {profile} audit",
            "",
            f"- Status: **{audit['status']}**",
            f"- Run fingerprint: `{fingerprint}`",
            f"- Bundle: `{audit['bundle_sha256']}`",
            f"- Model: `{MODEL_ID}` at `{MODEL_REVISION}`",
            f"- Attempted boundaries: **{audit['attempted_boundaries']}**",
            f"- Successful updates: **{audit['successful_updates']}**",
            f"- Skipped updates: **{audit['skipped_updates']}**",
            f"- Base EM/F1: **{base_metrics['exact_match']:.2f} / {base_metrics['f1']:.2f}**",
            f"- Adapted EM/F1: **{adapted_metrics['exact_match']:.2f} / {adapted_metrics['f1']:.2f}**",
            f"- Changed predictions: **{changed} / {len(prompts)}**",
            "",
            conclusion,
            "",
            "The compact export contains no adapter, optimizer, scheduler, RNG, scaler,",
            "training-arguments, or bundle binary. Their recorded hashes are runtime",
            "attestations and were not independently rehashed here. This audit does not",
            "establish independent scaler equality or a deleted-VM/Drive reconnection.",
            "",
        ]
        (staging / "audit.md").write_text("\n".join(markdown), encoding="utf-8")
        shutil.rmtree(extracted)
        os.replace(staging, output_dir)
        return audit
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=PROJECT_ROOT / "output/colab/triviaqa_colab_bundle",
    )
    parser.add_argument(
        "--bundle-zip",
        type=Path,
        default=PROJECT_ROOT / "output/colab/triviaqa_colab_bundle.zip",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--profile", choices=sorted(PROFILE_SPECS))
    args = parser.parse_args(argv)
    audit = audit_archive(
        archive_path=args.archive.resolve(),
        bundle_dir=args.bundle_dir.resolve(),
        bundle_zip=args.bundle_zip.resolve(),
        output_dir=args.output_dir.resolve(),
        requested_profile=args.profile,
    )
    print(json.dumps(audit, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
