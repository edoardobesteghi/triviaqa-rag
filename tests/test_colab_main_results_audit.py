from __future__ import annotations

import csv
import json
import os
import shutil
import zipfile
from pathlib import Path

import pytest

import scripts.audit_colab_main_results as main_audit
from scripts.colab_qlora_main import (
    COMPLETE_FILES,
    EVAL_VERSIONS,
    MAIN_RUN_NAME,
    MAX_STEPS,
    PAIR_VERSIONS,
    PILOT_ADAPTER_CONFIG_SHA256,
    PILOT_ADAPTER_MODEL_SHA256,
    PILOT_RUN_FINGERPRINT,
    PILOT_RUN_NAME,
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
    read_jsonl,
    sha256_file,
    stable_hash,
)
from triviaqa_rag.colab_main_analysis import CONDITIONS, analyze_main_results


ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = ROOT / "output/colab-main-5000/triviaqa_colab_main_5000_bundle"
BUNDLE_ZIP = ROOT / "output/colab-main-5000/triviaqa_colab_main_5000_bundle.zip"


@pytest.fixture(scope="module", autouse=True)
def extracted_bundle(published_main_bundle: Path):
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(globals(), "BUNDLE_DIR", published_main_bundle)
        yield


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def copy_metadata(source: Path, destination: Path) -> None:
    for name in (
        "protocol.json",
        "source_summary.json",
        "data_summary.json",
        "frozen_selection.json",
    ):
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, target)


def prediction_value(
    answer: dict,
    *,
    question_index: int,
    condition_index: int,
    version: str,
) -> str:
    aliases = answer["NormalizedAliases"] or [answer["Value"]]
    divisor = {"base": 11, "pilot_1k": 7, "main_5k": 5}[version]
    correct = (question_index + condition_index) % divisor < (
        1 if version == "base" else 2
    )
    return aliases[0] if correct else f"wrong-{version}-{condition_index}"


def build_source_fixture(tmp_path: Path) -> tuple[Path, Path, str]:
    source = tmp_path / "source"
    source.mkdir()
    bundle = validate_bundle(BUNDLE_DIR, BUNDLE_ZIP)
    course = load_course_test_data(BUNDLE_DIR)
    inputs = main_inputs(
        bundle=bundle,
        model_config_sha256="a" * 64,
        package_versions=PACKAGE_PINS,
    )
    fingerprint = checkpoint_fingerprint(inputs)
    atomic_write_json(
        source / "run_config.json",
        {
            "schema_version": 1,
            "run_name": MAIN_RUN_NAME,
            "profile": "main_5k",
            "fingerprint": fingerprint,
            "fingerprint_inputs": inputs,
            "created_at_utc": "2026-11-08T10:00:00Z",
        },
    )
    copy_metadata(BUNDLE_DIR, source / "bundle_metadata")

    answers = {row["question_id"]: row["answer_object"] for row in course["answers"]}
    rows_by_version = {}
    for version in EVAL_VERSIONS:
        version_rows = []
        for condition in CONDITIONS:
            condition_index = CONDITIONS.index(condition)
            condition_prompts = [
                row for row in course["prompts"] if row["condition"] == condition
            ]
            rows = []
            for question_index, prompt in enumerate(condition_prompts):
                prediction = prediction_value(
                    answers[prompt["question_id"]],
                    question_index=question_index,
                    condition_index=condition_index,
                    version=version,
                )
                rows.append(
                    {
                        "schema_version": 1,
                        "question_id": prompt["question_id"],
                        "source_index": prompt["source_index"],
                        "condition": condition,
                        "version": version,
                        "prediction": prediction,
                        "prediction_raw": prediction,
                        "prompt_sha256": prompt["prompt_sha256"],
                        "input_tokens": prompt["input_tokens"],
                        "generated_tokens": 1,
                        "seconds": 0.01,
                        "peak_allocated_gib": 8.0,
                        "run_fingerprint": fingerprint,
                        "error": None,
                    }
                )
            write_jsonl(
                source
                / "predictions/course_test"
                / version
                / f"{condition}.jsonl",
                rows,
            )
            version_rows.extend(rows)
        rows_by_version[version] = version_rows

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
            model_id="Qwen/Qwen3-4B-Instruct-2507",
            model_revision="cdbee75f17c01a7cc42f958dc650907174af0554",
            run_fingerprint=fingerprint,
        )
    analysis = combine_course_test_analyses(
        analyses=pair_analyses,
        retrieval_metrics=pair_analyses["base_vs_pilot_1k"]["retrieval"],
        fingerprint=fingerprint,
    )
    atomic_write_json(source / "course_test_analysis.json", analysis)
    atomic_write_json(source / "course_test_comparison.json", analysis)
    for version in EVAL_VERSIONS:
        atomic_write_json(
            source / f"metrics/course_test_{version}.json",
            analysis["version_metrics"][version],
        )
    write_course_test_tables(
        source,
        analysis=analysis,
        rows_by_version=rows_by_version,
    )

    adapter_config = {
        "base_model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507",
        "bias": "none",
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "peft_type": "LORA",
        "peft_version": "0.20.0",
        "r": 16,
        "target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        "task_type": "CAUSAL_LM",
    }
    atomic_write_json(source / "adapter/adapter_config.json", adapter_config)
    adapter_model_hash = "9" * 64
    adapter_config_hash = sha256_file(source / "adapter/adapter_config.json")
    adapter_manifest = {
        "fingerprint": fingerprint,
        "source_checkpoint": (
            "/content/drive/MyDrive/ATNLP/triviaqa-rag/"
            f"{MAIN_RUN_NAME}/checkpoints/checkpoint-625"
        ),
        "adapter_model_sha256": adapter_model_hash,
        "adapter_config_sha256": adapter_config_hash,
        "tensor_count": 504,
    }
    atomic_write_json(source / "adapter_manifest.json", adapter_manifest)

    saved_steps = [1, *range(5, 626, 5)]
    binary_hashes = {
        "adapter_model.safetensors": adapter_model_hash,
        "optimizer.pt": "1" * 64,
        "rng_state.pth": "2" * 64,
        "scaler.pt": "3" * 64,
        "scheduler.pt": "4" * 64,
        "training_args.bin": "5" * 64,
    }
    for step in (620, 625):
        checkpoint = source / f"checkpoints/checkpoint-{step}"
        checkpoint.mkdir(parents=True)
        shutil.copy2(
            source / "adapter/adapter_config.json",
            checkpoint / "adapter_config.json",
        )
        atomic_write_json(
            checkpoint / "amp_progress.json",
            {
                "successful_updates": step,
                "skipped_updates": 0,
                "saved_steps": saved_steps,
            },
        )
        atomic_write_json(
            checkpoint / "trainer_state.json",
            {"global_step": step, "log_history": [{"step": step}]},
        )
        manifest = {
            "step": step,
            "fingerprint": fingerprint,
            "files": {
                **binary_hashes,
                "adapter_config.json": adapter_config_hash,
                "amp_progress.json": sha256_file(
                    checkpoint / "amp_progress.json"
                ),
                "trainer_state.json": sha256_file(
                    checkpoint / "trainer_state.json"
                ),
            },
        }
        atomic_write_json(checkpoint / "checkpoint_manifest.json", manifest)
        atomic_write_json(
            checkpoint / "COMPLETE.json",
            {
                "step": step,
                "fingerprint": fingerprint,
                "manifest_sha256": sha256_file(
                    checkpoint / "checkpoint_manifest.json"
                ),
            },
        )

    runtime = {
        "compute_capability": [7, 5],
        "cuda": "13.0",
        "free_gib": 13.5,
        "gpu": "Tesla T4",
        "torch": "2.14.1+cu130",
        "total_gib": 14.563,
    }
    pilot_info = {
        "run_fingerprint": PILOT_RUN_FINGERPRINT,
        "adapter_config_sha256": PILOT_ADAPTER_CONFIG_SHA256,
        "adapter_model_sha256": PILOT_ADAPTER_MODEL_SHA256,
        "final_checkpoint": (
            "/content/drive/MyDrive/ATNLP/triviaqa-rag/"
            f"{PILOT_RUN_NAME}/checkpoints/checkpoint-125"
        ),
    }
    training = {
        "run_fingerprint": fingerprint,
        "global_steps": 625,
        "successful_updates": 625,
        "skipped_updates": 0,
        "saved_steps": saved_steps,
        "adapter": adapter_manifest,
        "runtime": runtime,
        "pilot_adapter": pilot_info,
    }
    atomic_write_json(source / "metrics/training.json", training)
    atomic_write_json(
        source / "run_state.json",
        {
            "status": "complete",
            "run_fingerprint": fingerprint,
            "attempted_boundaries": 625,
            "successful_updates": 625,
            "skipped_updates": 0,
            "evaluation_versions": list(EVAL_VERSIONS),
        },
    )
    atomic_write_json(
        source / "checkpoint_recovery.json",
        {
            "action": "resume_final_evaluation",
            "selected_step": 625,
            "selected_path": (
                "/content/drive/MyDrive/ATNLP/triviaqa-rag/"
                f"{MAIN_RUN_NAME}/checkpoints/checkpoint-625"
            ),
            "rejected": [],
        },
    )
    atomic_write_json(
        source / "main_receipt.json",
        {
            "status": "complete",
            "run_dir": (
                "/content/drive/MyDrive/ATNLP/triviaqa-rag/"
                f"{MAIN_RUN_NAME}"
            ),
            "run_fingerprint": fingerprint,
            "attempted_boundaries": 625,
            "successful_updates": 625,
            "skipped_updates": 0,
            "final_checkpoint": (
                "/content/drive/MyDrive/ATNLP/triviaqa-rag/"
                f"{MAIN_RUN_NAME}/checkpoints/checkpoint-625"
            ),
            "completed_at_utc": "2026-11-08T13:00:00Z",
            "questions": 318,
            "conditions": list(CONDITIONS),
            "versions": list(EVAL_VERSIONS),
            "pairwise_rag_deltas": {
                pair_name: {
                    "condition": "rag",
                    "exact_match_delta": 0.0,
                    "exact_match_ci95": {},
                }
                for pair_name in PAIR_VERSIONS
            },
            "pilot_adapter": pilot_info,
            "verification": {
                "status": "already_complete",
                "run_fingerprint": fingerprint,
                "successful_updates": 625,
                "skipped_updates": 0,
            },
        },
    )
    for version in EVAL_VERSIONS:
        atomic_write_json(
            source / f"evaluation_progress_course_test_{version}.json",
            {
                "version": version,
                "total": 318 * len(CONDITIONS),
                "completed": 318 * len(CONDITIONS),
            },
        )
    atomic_write_json(
        source / "live_progress.json",
        {
            "attempted_boundaries": 625,
            "successful_updates": 625,
            "skipped_updates": 0,
        },
    )
    inventory = {}
    for relative in COMPLETE_FILES:
        if relative == "input/triviaqa_colab_main_bundle.zip":
            inventory[relative] = main_audit.EXPECTED_BUNDLE_SHA256
        elif relative == "adapter/adapter_model.safetensors":
            inventory[relative] = adapter_model_hash
        else:
            inventory[relative] = sha256_file(source / relative)
    atomic_write_json(
        source / "MAIN_COMPLETE.json",
        {
            "status": "complete",
            "fingerprint": fingerprint,
            "completed_at_utc": "2026-11-08T13:00:00Z",
            "files": inventory,
        },
    )
    rebuild_export_manifest(source, fingerprint)
    archive = tmp_path / "qwen3-main-5k-results.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for item in sorted(source.rglob("*")):
            if item.is_file():
                handle.write(item, item.relative_to(source))
    return archive, tmp_path / "audit-output", fingerprint


def rebuild_export_manifest(
    source: Path,
    fingerprint: str,
    *,
    scope: str = "JSON/JSONL/CSV evidence only; binary checkpoint state stays on Drive",
) -> None:
    path = source / "export_manifest.json"
    path.unlink(missing_ok=True)
    files = []
    for item in sorted(source.rglob("*")):
        if item.is_file() and item != path:
            files.append(
                {
                    "path": item.relative_to(source).as_posix(),
                    "bytes": item.stat().st_size,
                    "sha256": sha256_file(item),
                }
            )
    atomic_write_json(
        path,
        {
            "scope": scope,
            "run_fingerprint": fingerprint,
            "files": files,
        },
    )


def rebuild_archive(
    source: Path,
    archive: Path,
    fingerprint: str,
    *,
    rebuild_manifest: bool = True,
    scope: str = "JSON/JSONL/CSV evidence only; binary checkpoint state stays on Drive",
) -> None:
    if rebuild_manifest:
        rebuild_export_manifest(source, fingerprint, scope=scope)
    archive.unlink(missing_ok=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for item in sorted(source.rglob("*")):
            if item.is_file():
                handle.write(item, item.relative_to(source))


def refresh_main_complete(source: Path, fingerprint: str) -> None:
    path = source / "MAIN_COMPLETE.json"
    marker = json.loads(path.read_text(encoding="utf-8"))
    for relative in COMPLETE_FILES:
        item = source / relative
        if item.is_file():
            marker["files"][relative] = sha256_file(item)
    atomic_write_json(path, marker)


def refresh_derived_analysis(source: Path, fingerprint: str) -> None:
    course = load_course_test_data(BUNDLE_DIR)
    rows_by_version = {
        version: [
            row
            for condition in CONDITIONS
            for row in read_jsonl(
                source
                / "predictions/course_test"
                / version
                / f"{condition}.jsonl"
            )
        ]
        for version in EVAL_VERSIONS
    }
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
            model_id="Qwen/Qwen3-4B-Instruct-2507",
            model_revision="cdbee75f17c01a7cc42f958dc650907174af0554",
            run_fingerprint=fingerprint,
        )
    analysis = combine_course_test_analyses(
        analyses=pair_analyses,
        retrieval_metrics=pair_analyses["base_vs_pilot_1k"]["retrieval"],
        fingerprint=fingerprint,
    )
    atomic_write_json(source / "course_test_analysis.json", analysis)
    atomic_write_json(source / "course_test_comparison.json", analysis)
    for version in EVAL_VERSIONS:
        atomic_write_json(
            source / f"metrics/course_test_{version}.json",
            analysis["version_metrics"][version],
        )
    write_course_test_tables(
        source,
        analysis=analysis,
        rows_by_version=rows_by_version,
    )


def write_already_complete_receipt(source: Path, fingerprint: str) -> None:
    checkpoint = (
        "/content/drive/MyDrive/ATNLP/triviaqa-rag/"
        f"{MAIN_RUN_NAME}/checkpoints/checkpoint-625"
    )
    atomic_write_json(
        source / "main_receipt.json",
        {
            "status": "already_complete",
            "run_dir": (
                "/content/drive/MyDrive/ATNLP/triviaqa-rag/"
                f"{MAIN_RUN_NAME}"
            ),
            "run_fingerprint": fingerprint,
            "completed_at_utc": "2026-11-08T13:00:00Z",
            "final_checkpoint": checkpoint,
            "successful_updates": 625,
            "skipped_updates": 0,
            "checkpoint_selection": {
                "action": "completed_main_5k",
                "selected_step": 625,
                "selected_path": checkpoint,
                "rejected": [],
            },
            "pilot_adapter": {
                "run_fingerprint": PILOT_RUN_FINGERPRINT,
                "adapter_config_sha256": PILOT_ADAPTER_CONFIG_SHA256,
                "adapter_model_sha256": PILOT_ADAPTER_MODEL_SHA256,
                "final_checkpoint": (
                    "/content/drive/MyDrive/ATNLP/triviaqa-rag/"
                    f"{PILOT_RUN_NAME}/checkpoints/checkpoint-125"
                ),
            },
        },
    )


def test_main_audit_replays_full_318_by_three_by_three_fixture(
    tmp_path: Path,
) -> None:
    archive, output, fingerprint = build_source_fixture(tmp_path)
    audit = main_audit.audit_archive(
        archive_path=archive,
        bundle_zip=BUNDLE_ZIP,
        output_dir=output,
        expected_fingerprint=fingerprint,
    )
    assert audit["status"] == "passed"
    assert audit["attempted_boundaries"] == 625
    assert audit["successful_updates"] == 625
    assert audit["skipped_updates"] == 0
    assert audit["prediction_rows"] == 2_862
    assert audit["course_test_questions"] == 318
    assert audit["versions"] == list(EVAL_VERSIONS)
    assert audit["binary_files_absent_from_compact_export"]
    assert audit["claims"]["independent_scaler_state_equality_verified"] is False
    assert (output / "raw/predictions/course_test/main_5k/rag.jsonl").is_file()
    assert (output / f"exports/{archive.name}").read_bytes() == archive.read_bytes()
    assert (output / "metrics.csv").is_file()
    assert (output / "paired_transitions.csv").is_file()
    assert not (output / "recomputed_tables").exists()


def test_already_complete_receipt_shape_is_accepted_without_rewrite(
    tmp_path: Path,
) -> None:
    archive, output, fingerprint = build_source_fixture(tmp_path)
    source = tmp_path / "source"
    write_already_complete_receipt(source, fingerprint)
    original_receipt = (source / "main_receipt.json").read_bytes()
    rebuild_archive(source, archive, fingerprint)
    audit = main_audit.audit_archive(
        archive_path=archive,
        bundle_zip=BUNDLE_ZIP,
        output_dir=output,
        expected_fingerprint=fingerprint,
    )
    assert audit["status"] == "passed"
    assert (
        output / "raw/main_receipt.json"
    ).read_bytes() == original_receipt


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("missing", "row count mismatch"),
        ("duplicate", "row count mismatch"),
        ("stale_fingerprint", "run fingerprint mismatch"),
        ("wrong_version", "version label mismatch"),
        ("wrong_prompt", "prompt hash mismatch"),
        ("raw_clean_mismatch", "raw/clean prediction mismatch"),
        ("infinite_seconds", "timing invalid"),
        ("boolean_memory", "peak memory invalid"),
    ],
)
def test_prediction_resume_rejects_invalid_matrix(
    mutation: str,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main_audit, "EVAL_QUESTIONS", 1)
    prompts = [
        {
            "question_id": "course_1",
            "condition": condition,
            "prompt_sha256": stable_hash([condition]),
            "rendered_prompt": condition,
            "input_tokens": 7,
                "source_index": 0,
        }
        for condition in CONDITIONS
    ]
    for version in EVAL_VERSIONS:
        for condition in CONDITIONS:
            row = {
                    "schema_version": 1,
                "question_id": "course_1",
                "source_index": 0,
                "condition": condition,
                "version": version,
                "run_fingerprint": "fingerprint",
                "prompt_sha256": stable_hash([condition]),
                "input_tokens": 7,
                "generated_tokens": 1,
                "prediction": "answer",
                "prediction_raw": "answer",
                "seconds": 0.1,
                "peak_allocated_gib": 1.0,
                "error": None,
            }
            rows = [row]
            if version == "base" and condition == "closed_book":
                if mutation == "missing":
                    rows = []
                elif mutation == "duplicate":
                    rows.append(dict(row))
                elif mutation == "stale_fingerprint":
                    row["run_fingerprint"] = "stale"
                elif mutation == "wrong_version":
                    row["version"] = "pilot_1k"
                elif mutation == "wrong_prompt":
                    row["prompt_sha256"] = "stale"
                elif mutation == "raw_clean_mismatch":
                    row["prediction_raw"] = "Different raw answer."
                elif mutation == "infinite_seconds":
                    row["seconds"] = float("inf")
                elif mutation == "boolean_memory":
                    row["peak_allocated_gib"] = True
            write_jsonl(
                tmp_path
                / "predictions/course_test"
                / version
                / f"{condition}.jsonl",
                rows,
            )
    with pytest.raises(main_audit.AuditError, match=message):
        main_audit.validate_predictions(tmp_path, prompts, "fingerprint")


def test_progress_uses_954_prompt_rows_per_version(tmp_path: Path) -> None:
    for version in EVAL_VERSIONS:
        atomic_write_json(
            tmp_path / f"evaluation_progress_course_test_{version}.json",
            {
                "version": version,
                "total": 954,
                "completed": 954,
            },
        )
    atomic_write_json(
        tmp_path / "live_progress.json",
        {
            "attempted_boundaries": 625,
            "successful_updates": 625,
            "skipped_updates": 0,
        },
    )
    main_audit.validate_progress_files(tmp_path, "fingerprint")
    progress_path = (
        tmp_path / "evaluation_progress_course_test_base.json"
    )
    atomic_write_json(
        progress_path,
        {"version": "base", "total": 318, "completed": 318},
    )
    with pytest.raises(main_audit.AuditError, match="evaluation progress mismatch"):
        main_audit.validate_progress_files(tmp_path, "fingerprint")


def test_main_audit_rejects_changed_config_and_manifest_omission(
    tmp_path: Path,
) -> None:
    archive, output, fingerprint = build_source_fixture(tmp_path)
    source = tmp_path / "source"
    config_path = source / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["fingerprint_inputs"]["settings"]["learning_rate"] = 0.5
    atomic_write_json(config_path, config)
    rebuild_archive(source, archive, fingerprint)
    with pytest.raises(main_audit.AuditError, match="fingerprint inputs changed"):
        main_audit.audit_archive(
            archive_path=archive,
            bundle_zip=BUNDLE_ZIP,
            output_dir=output,
            expected_fingerprint=fingerprint,
        )


def test_main_audit_rejects_checkpoint_accounting_and_manifest_omission(
    tmp_path: Path,
) -> None:
    archive, output, fingerprint = build_source_fixture(tmp_path)
    source = tmp_path / "source"
    progress_path = source / "checkpoints/checkpoint-625/amp_progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    progress["successful_updates"] = 624
    progress["skipped_updates"] = 0
    atomic_write_json(progress_path, progress)
    manifest_path = source / "checkpoints/checkpoint-625/checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["amp_progress.json"] = sha256_file(progress_path)
    del manifest["files"]["optimizer.pt"]
    atomic_write_json(manifest_path, manifest)
    marker_path = source / "checkpoints/checkpoint-625/COMPLETE.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["manifest_sha256"] = sha256_file(manifest_path)
    atomic_write_json(marker_path, marker)
    refresh_main_complete(source, fingerprint)
    rebuild_archive(source, archive, fingerprint)
    with pytest.raises(main_audit.AuditError, match="omits native checkpoint inventory"):
        main_audit.audit_archive(
            archive_path=archive,
            bundle_zip=BUNDLE_ZIP,
            output_dir=output,
            expected_fingerprint=fingerprint,
        )


@pytest.mark.parametrize("bad_step", [True, 625.0])
def test_checkpoint_step_fields_require_exact_integers(
    tmp_path: Path,
    bad_step: object,
) -> None:
    archive, output, fingerprint = build_source_fixture(tmp_path)
    source = tmp_path / "source"
    marker_path = source / "checkpoints/checkpoint-625/COMPLETE.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["step"] = bad_step
    atomic_write_json(marker_path, marker)
    refresh_main_complete(source, fingerprint)
    rebuild_archive(source, archive, fingerprint)
    with pytest.raises(main_audit.AuditError, match="step fields disagree"):
        main_audit.audit_archive(
            archive_path=archive,
            bundle_zip=BUNDLE_ZIP,
            output_dir=output,
            expected_fingerprint=fingerprint,
        )


def test_main_audit_rejects_export_manifest_omission(
    tmp_path: Path,
) -> None:
    archive, output, fingerprint = build_source_fixture(tmp_path)
    source = tmp_path / "source"
    manifest_path = source / "export_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"] = [
        row for row in manifest["files"]
        if row["path"] != "predictions/course_test/main_5k/rag.jsonl"
    ]
    atomic_write_json(manifest_path, manifest)
    rebuild_archive(
        source,
        archive,
        fingerprint,
        rebuild_manifest=False,
    )
    with pytest.raises(main_audit.AuditError, match="cover the archive exactly"):
        main_audit.audit_archive(
            archive_path=archive,
            bundle_zip=BUNDLE_ZIP,
            output_dir=output,
            expected_fingerprint=fingerprint,
        )


def test_export_run_name_is_optional_but_must_match_when_present(
    tmp_path: Path,
) -> None:
    archive, output, fingerprint = build_source_fixture(tmp_path)
    source = tmp_path / "source"
    manifest_path = source / "export_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["run_name"] = "wrong-run"
    atomic_write_json(manifest_path, manifest)
    rebuild_archive(
        source,
        archive,
        fingerprint,
        rebuild_manifest=False,
    )
    with pytest.raises(main_audit.AuditError, match="run name mismatch"):
        main_audit.audit_archive(
            archive_path=archive,
            bundle_zip=BUNDLE_ZIP,
            output_dir=output,
            expected_fingerprint=fingerprint,
        )


def test_main_audit_requires_main_receipt(tmp_path: Path) -> None:
    archive, output, fingerprint = build_source_fixture(tmp_path)
    source = tmp_path / "source"
    (source / "main_receipt.json").unlink()
    rebuild_archive(source, archive, fingerprint)
    with pytest.raises(main_audit.AuditError, match="omits required evidence"):
        main_audit.audit_archive(
            archive_path=archive,
            bundle_zip=BUNDLE_ZIP,
            output_dir=output,
            expected_fingerprint=fingerprint,
        )


def test_main_audit_rejects_stored_csv_that_disagrees_with_raw_results(
    tmp_path: Path,
) -> None:
    archive, output, fingerprint = build_source_fixture(tmp_path)
    source = tmp_path / "source"
    (source / "course_test_metrics.csv").write_text(
        "tampered\n",
        encoding="utf-8",
    )
    refresh_main_complete(source, fingerprint)
    rebuild_archive(source, archive, fingerprint)
    with pytest.raises(
        main_audit.AuditError,
        match="course_test_metrics.csv differs",
    ):
        main_audit.audit_archive(
            archive_path=archive,
            bundle_zip=BUNDLE_ZIP,
            output_dir=output,
            expected_fingerprint=fingerprint,
        )


def test_raw_clean_mismatch_is_not_hidden_by_consistent_recomputed_metrics(
    tmp_path: Path,
) -> None:
    archive, output, fingerprint = build_source_fixture(tmp_path)
    source = tmp_path / "source"
    path = source / "predictions/course_test/main_5k/rag.jsonl"
    rows = read_jsonl(path)
    rows[0]["prediction_raw"] = "Different raw answer."
    rows[0]["prediction"] = "wrong-cleaned-value"
    write_jsonl(path, rows)
    refresh_derived_analysis(source, fingerprint)
    refresh_main_complete(source, fingerprint)
    rebuild_archive(source, archive, fingerprint)
    with pytest.raises(
        main_audit.AuditError,
        match="raw/clean prediction mismatch",
    ):
        main_audit.audit_archive(
            archive_path=archive,
            bundle_zip=BUNDLE_ZIP,
            output_dir=output,
            expected_fingerprint=fingerprint,
        )


def test_main_complete_inventory_is_exact_not_suffix_whitelisted(
    tmp_path: Path,
) -> None:
    archive, output, fingerprint = build_source_fixture(tmp_path)
    source = tmp_path / "source"
    marker_path = source / "MAIN_COMPLETE.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["files"]["metrics/unexpected.pt"] = "6" * 64
    atomic_write_json(marker_path, marker)
    rebuild_archive(source, archive, fingerprint)
    with pytest.raises(
        main_audit.AuditError,
        match="exact producer inventory",
    ):
        main_audit.audit_archive(
            archive_path=archive,
            bundle_zip=BUNDLE_ZIP,
            output_dir=output,
            expected_fingerprint=fingerprint,
        )


def test_main_audit_requires_original_input_zip(tmp_path: Path) -> None:
    archive, output, fingerprint = build_source_fixture(tmp_path)
    altered_bundle = tmp_path / "altered-input.zip"
    with zipfile.ZipFile(BUNDLE_ZIP) as source, zipfile.ZipFile(
        altered_bundle,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as destination:
        for info in source.infolist():
            data = source.read(info.filename)
            if info.filename == "course_test_answers.jsonl":
                data += b"\n"
            destination.writestr(info, data)
    with pytest.raises(
        main_audit.AuditError,
        match="bundle (byte count|SHA-256) mismatch",
    ):
        main_audit.audit_archive(
            archive_path=archive,
            bundle_zip=altered_bundle,
            output_dir=output,
            expected_fingerprint=fingerprint,
        )


def test_validated_kaggle_migration_preserves_strict_default_mode(
    tmp_path: Path,
) -> None:
    archive, output, fingerprint = build_source_fixture(tmp_path)
    source = tmp_path / "source"
    training_path = source / "metrics/training.json"
    training = json.loads(training_path.read_text(encoding="utf-8"))
    training["runtime"] = {
        "compute_capability": [7, 5],
        "cuda": "12.8",
        "free_gib": 13.5,
        "gpu": "Tesla T4",
        "torch": "2.9.0+cu128",
        "total_gib": 14.563,
    }
    atomic_write_json(training_path, training)
    migration = {
        "schema_version": 1,
        "mode": "kaggle_native_checkpoint_continuation",
        "run_name": MAIN_RUN_NAME,
        "run_fingerprint": fingerprint,
        "source_platform": "Colab",
        "target_platform": "Kaggle",
        "source_checkpoint_step": 590,
        "source_checkpoint_manifest_sha256": (
            "16f4b61a17e576a6708bb9852702584645f050027e5db92be1dcb6c87c665874"
        ),
        "native_recovery_source_kind": "zip",
        "native_recovery_zip_sha256": "1" * 64,
        "native_recovery_manifest_sha256": "2" * 64,
        "input_bundle_sha256": main_audit.EXPECTED_BUNDLE_SHA256,
        "pilot_adapter_config_sha256": PILOT_ADAPTER_CONFIG_SHA256,
        "pilot_adapter_model_sha256": PILOT_ADAPTER_MODEL_SHA256,
        "package_pins": PACKAGE_PINS,
        "actual_runtime": {
            **training["runtime"],
            "device_count": 1,
        },
        "original_runtime": {
            "gpu": "Tesla T4",
            "torch": "2.14.1+cu130",
            "cuda": "13.0",
        },
        "single_visible_gpu": True,
        "cross_environment_continuation": True,
        "bitwise_equivalence_claimed": False,
    }
    atomic_write_json(source / "kaggle_migration.json", migration)
    refresh_main_complete(source, fingerprint)
    rebuild_archive(source, archive, fingerprint)
    with pytest.raises(main_audit.AuditError, match="runtime mismatch"):
        main_audit.audit_archive(
            archive_path=archive,
            bundle_zip=BUNDLE_ZIP,
            output_dir=output,
            expected_fingerprint=fingerprint,
        )
    kaggle_scope = (
        "JSON/JSONL/CSV evidence only; binary checkpoint state stays separate"
    )
    for invalid_scope in (
        "JSON/JSONL/CSV evidence only; binary checkpoint state stays on Drive",
        "all files",
    ):
        rebuild_archive(source, archive, fingerprint, scope=invalid_scope)
        with pytest.raises(main_audit.AuditError, match="export manifest scope mismatch"):
            main_audit.audit_archive(
                archive_path=archive,
                bundle_zip=BUNDLE_ZIP,
                output_dir=output,
                expected_fingerprint=fingerprint,
                migration_mode=True,
            )
    rebuild_archive(source, archive, fingerprint, scope=kaggle_scope)
    with pytest.raises(main_audit.AuditError, match="export manifest scope mismatch"):
        main_audit.audit_archive(
            archive_path=archive,
            bundle_zip=BUNDLE_ZIP,
            output_dir=output,
            expected_fingerprint=fingerprint,
        )
    audit = main_audit.audit_archive(
        archive_path=archive,
        bundle_zip=BUNDLE_ZIP,
        output_dir=tmp_path / "migration-audit",
        expected_fingerprint=fingerprint,
        migration_mode=True,
    )
    assert audit["migration_mode"] is True
    assert audit["claims"]["validated_kaggle_migration"] is True
    assert audit["kaggle_migration"]["source_checkpoint_step"] == 590
    assert (tmp_path / "migration-audit/raw/kaggle_migration.json").is_file()

    training["runtime"]["free_gib"] = 7.25
    atomic_write_json(training_path, training)
    migration["actual_runtime"]["free_gib"] = 11.75
    atomic_write_json(source / "kaggle_migration.json", migration)
    refresh_main_complete(source, fingerprint)
    rebuild_archive(source, archive, fingerprint, scope=kaggle_scope)
    variable_memory_audit = main_audit.audit_archive(
        archive_path=archive,
        bundle_zip=BUNDLE_ZIP,
        output_dir=tmp_path / "migration-variable-free-memory",
        expected_fingerprint=fingerprint,
        migration_mode=True,
    )
    assert variable_memory_audit["runtime"]["free_gib"] == 7.25
    assert variable_memory_audit["kaggle_migration"]["actual_runtime"]["free_gib"] == 11.75

    migration["actual_runtime"]["free_gib"] = float("nan")
    atomic_write_json(source / "kaggle_migration.json", migration)
    rebuild_archive(source, archive, fingerprint, scope=kaggle_scope)
    with pytest.raises(main_audit.AuditError, match="free-memory"):
        main_audit.audit_archive(
            archive_path=archive,
            bundle_zip=BUNDLE_ZIP,
            output_dir=tmp_path / "migration-invalid-free-memory",
            expected_fingerprint=fingerprint,
            migration_mode=True,
        )
