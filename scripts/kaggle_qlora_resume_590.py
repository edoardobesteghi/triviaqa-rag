#!/usr/bin/env python3
"""Launch or snapshot the approved main run inside a Kaggle notebook."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    from kaggle_resume import (  # noqa: E402
        EXPECTED_INPUT_SHA256,
        EXPECTED_PILOT_CONFIG_SHA256,
        EXPECTED_PILOT_MODEL_SHA256,
        EXPECTED_RUN_FINGERPRINT,
        EXPECTED_STEP590_MANIFEST_SHA256,
        REQUIRED_CHECKPOINT_BINARIES,
        KaggleResumeError,
        copy_run_for_recovery,
        install_kaggle_checkpoint_adapter,
        install_kaggle_pilot_adapter,
        install_kaggle_storage_adapter,
        load_json,
        reject_symlinks,
        require,
        safe_extract_zip,
        sha256_file,
        stage_tree,
        validate_native_recovery,
        verify_adapter,
        verify_bundle_tree,
        verify_persistent_workdir,
        verify_recovery_manifest,
    )
except ImportError:
    from triviaqa_rag.kaggle_resume import (  # noqa: E402
        EXPECTED_INPUT_SHA256,
        EXPECTED_PILOT_CONFIG_SHA256,
        EXPECTED_PILOT_MODEL_SHA256,
        EXPECTED_RUN_FINGERPRINT,
        EXPECTED_STEP590_MANIFEST_SHA256,
        REQUIRED_CHECKPOINT_BINARIES,
        KaggleResumeError,
        copy_run_for_recovery,
        install_kaggle_checkpoint_adapter,
        install_kaggle_pilot_adapter,
        install_kaggle_storage_adapter,
        load_json,
        reject_symlinks,
        require,
        safe_extract_zip,
        sha256_file,
        stage_tree,
        validate_native_recovery,
        verify_adapter,
        verify_bundle_tree,
        verify_persistent_workdir,
        verify_recovery_manifest,
    )


MAIN_RUN_NAME = "qwen3-4b-instruct-2507-nf4-fp16-main-5k-balanced-evidence-v1"
PILOT_RUN_NAME = "qwen3-4b-instruct-2507-nf4-fp16-pilot-v1"


def force_single_gpu_environment() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def import_bundle(bundle_dir: Path):
    verify_bundle_tree(bundle_dir)
    for name in (
        "colab_finetuning",
        "colab_main_analysis",
        "colab_qlora_resume",
        "colab_qlora_main",
    ):
        sys.modules.pop(name, None)
    sys.path.insert(0, str(bundle_dir))
    bootstrap_path = bundle_dir / "colab_finetuning.py"
    spec = importlib.util.spec_from_file_location(
        "colab_finetuning",
        bootstrap_path,
    )
    require(spec is not None and spec.loader is not None, "cannot load bundle bootstrap")
    bootstrap = importlib.util.module_from_spec(spec)
    sys.modules["colab_finetuning"] = bootstrap
    try:
        spec.loader.exec_module(bootstrap)
    except Exception:
        sys.modules.pop("colab_finetuning", None)
        raise
    bootstrap.verify_manifest_files(bundle_dir)
    importlib.invalidate_caches()
    return (
        bootstrap,
        importlib.import_module("colab_qlora_resume"),
        importlib.import_module("colab_qlora_main"),
    )


def prepare_working_run(
    *,
    recovery_source: Path,
    working_root: Path,
    expected_recovery_sha256: str | None = None,
) -> dict:
    require(
        recovery_source.is_file() or recovery_source.is_dir(),
        f"native recovery source missing: {recovery_source}",
    )
    require(
        not working_root.is_symlink(),
        f"Kaggle working root may not be a symlink: {working_root}",
    )
    recovery_is_zip = recovery_source.is_file()
    if recovery_is_zip and expected_recovery_sha256 is not None:
        require(
            sha256_file(recovery_source) == expected_recovery_sha256,
            "native recovery ZIP SHA-256 mismatch",
        )
    working_root.parent.mkdir(parents=True, exist_ok=True)
    extraction = Path(
        tempfile.mkdtemp(prefix=".kaggle-recovery-", dir=working_root.parent)
    )
    try:
        recovery_root = extraction / "extracted"
        if recovery_is_zip:
            safe_extract_zip(recovery_source, recovery_root)
        else:
            reject_symlinks(recovery_source)
            recovery_root = recovery_source.resolve()
        recovery = verify_recovery_manifest(recovery_root)
        recovery_info = validate_native_recovery(recovery_root)
        recovery_manifest_sha256 = sha256_file(recovery_root / "manifest.json")
        require(
            recovery.get("run_fingerprint") == EXPECTED_RUN_FINGERPRINT,
            "recovery manifest run fingerprint mismatch",
        )
        if working_root.exists() and any(working_root.iterdir()):
            require(working_root.is_dir(), "working root is not a directory")
            reject_symlinks(working_root)
            run_dir = working_root / MAIN_RUN_NAME
            pilot_dir = working_root / PILOT_RUN_NAME
            require(
                run_dir.is_dir() and (run_dir / "run_config.json").is_file(),
                "existing Kaggle output lacks a compatible main run",
            )
            require(
                pilot_dir.is_dir() and (pilot_dir / "adapter").is_dir(),
                "existing Kaggle output lacks the pilot adapter",
            )
            config = load_json(run_dir / "run_config.json")
            require(
                config.get("fingerprint") == EXPECTED_RUN_FINGERPRINT,
                "existing Kaggle run fingerprint mismatch",
            )
            require(
                (run_dir / "input/triviaqa_colab_main_bundle.zip").is_file()
                and sha256_file(run_dir / "input/triviaqa_colab_main_bundle.zip")
                == EXPECTED_INPUT_SHA256,
                "existing Kaggle input ZIP mismatch",
            )
        else:
            source_run = recovery_root / "run" / MAIN_RUN_NAME
            source_pilot = recovery_root / "pilot/adapter"
            staging_root = working_root.with_name(working_root.name + ".tmp")
            require(
                not staging_root.exists(),
                f"temporary Kaggle working path already exists: {staging_root}",
            )
            try:
                staging_root.mkdir()
                stage_tree(source_run, staging_root / MAIN_RUN_NAME)
                pilot_root = staging_root / PILOT_RUN_NAME
                pilot_root.mkdir(parents=True)
                stage_tree(source_pilot, pilot_root / "adapter")
                if working_root.exists():
                    working_root.rmdir()
                os.replace(staging_root, working_root)
            except Exception:
                if staging_root.exists():
                    shutil.rmtree(staging_root)
                raise
        run_dir = working_root / MAIN_RUN_NAME
        pilot_root = working_root / PILOT_RUN_NAME
        verify_persistent_workdir(run_dir, working_root=working_root)
        verify_adapter(
            pilot_root / "adapter",
            expected_config=EXPECTED_PILOT_CONFIG_SHA256,
            expected_model=EXPECTED_PILOT_MODEL_SHA256,
        )
        return {
            **recovery_info,
            "run_dir": str(run_dir),
            "pilot_run_dir": str(pilot_root),
            "recovery_source_kind": "zip" if recovery_is_zip else "extracted_directory",
            "recovery_manifest_sha256": recovery_manifest_sha256,
            "recovery_zip_sha256": (
                sha256_file(recovery_source) if recovery_is_zip else None
            ),
        }
    finally:
        if extraction.exists():
            shutil.rmtree(extraction)


def select_continuation_checkpoint(
    resume_module,
    run_dir: Path,
    fingerprint: str,
) -> dict:
    selected, rejected = resume_module.select_checkpoint(
        run_dir / "checkpoints",
        fingerprint=fingerprint,
        require_scaler=True,
    )
    require(selected is not None, f"no complete continuation checkpoint: {rejected}")
    require(selected["step"] >= 590, "no complete same-run checkpoint >=590")
    require(
        REQUIRED_CHECKPOINT_BINARIES
        <= set(selected["files"]),
        "selected checkpoint lacks required native state",
    )
    return {"selected": selected, "rejected": rejected}


def latest_verified_checkpoints(
    resume_module,
    checkpoint_root: Path,
    fingerprint: str,
    *,
    keep: int = 2,
) -> list[Path]:
    candidates = sorted(
        (
            path
            for path in checkpoint_root.glob("checkpoint-*")
            if path.is_dir()
            and path.name.removeprefix("checkpoint-").isdigit()
        ),
        key=lambda path: int(path.name.removeprefix("checkpoint-")),
        reverse=True,
    )
    retained = []
    for path in candidates:
        try:
            resume_module.verify_checkpoint(
                path,
                fingerprint=fingerprint,
                require_scaler=True,
            )
        except resume_module.CheckpointMismatch:
            raise
        except (
            resume_module.CheckpointFormatError,
            KeyError,
            TypeError,
            ValueError,
            OSError,
            json.JSONDecodeError,
        ):
            continue
        retained.append(path)
        if len(retained) == keep:
            break
    require(retained, "no verified checkpoints available for recovery")
    return retained


def migration_record(
    *,
    recovery: dict,
    runtime: dict,
    package_versions: dict,
) -> dict:
    require(
        runtime.get("compute_capability") == [7, 5],
        "Kaggle continuation requires the approved T4 capability",
    )
    require(
        isinstance(runtime.get("gpu"), str)
        and "T4" in runtime["gpu"],
        "Kaggle continuation requires an NVIDIA T4",
    )
    require(int(runtime.get("device_count", 0)) == 1, "exactly one visible GPU is required")
    source_summary = recovery.get("source_summary") or {}
    source_runtime = source_summary.get("original_colab_environment")
    require(
        isinstance(source_runtime, dict)
        and source_runtime.get("gpu") == "Tesla T4"
        and source_runtime.get("torch") == "2.14.1+cu130"
        and source_runtime.get("cuda") == "13.0",
        "native recovery lacks original runtime provenance",
    )
    require(
        recovery.get("recovery_source_kind") in {"zip", "extracted_directory"},
        "native recovery source kind mismatch",
    )
    recovery_zip_sha256 = recovery.get("recovery_zip_sha256")
    recovery_manifest_sha256 = recovery.get("recovery_manifest_sha256")
    require(
        isinstance(recovery_manifest_sha256, str)
        and len(recovery_manifest_sha256) == 64
        and all(
            character in "0123456789abcdef"
            for character in recovery_manifest_sha256
        ),
        "native recovery manifest hash is malformed",
    )
    require(
        (
            recovery["recovery_source_kind"] == "zip"
            and isinstance(recovery_zip_sha256, str)
            and len(recovery_zip_sha256) == 64
            and all(
                character in "0123456789abcdef"
                for character in recovery_zip_sha256
            )
        )
        or (
            recovery["recovery_source_kind"] == "extracted_directory"
            and recovery_zip_sha256 is None
        ),
        "native recovery source identity is malformed",
    )
    return {
        "schema_version": 1,
        "mode": "kaggle_native_checkpoint_continuation",
        "run_name": MAIN_RUN_NAME,
        "run_fingerprint": EXPECTED_RUN_FINGERPRINT,
        "source_platform": "Colab",
        "target_platform": "Kaggle",
        "source_checkpoint_step": 590,
        "source_checkpoint_manifest_sha256": EXPECTED_STEP590_MANIFEST_SHA256,
        "source_checkpoint_successful_updates": 590,
        "source_checkpoint_skipped_updates": 0,
        "recovery_checkpoint_step": recovery["checkpoint_step"],
        "recovery_checkpoint_manifest_sha256": recovery[
            "checkpoint_manifest_sha256"
        ],
        "native_recovery_zip_sha256": recovery_zip_sha256,
        "native_recovery_manifest_sha256": recovery_manifest_sha256,
        "native_recovery_source_kind": recovery["recovery_source_kind"],
        "input_bundle_sha256": EXPECTED_INPUT_SHA256,
        "pilot_adapter_config_sha256": recovery[
            "pilot_adapter_config_sha256"
        ],
        "pilot_adapter_model_sha256": recovery["pilot_adapter_model_sha256"],
        "package_pins": package_versions,
        "actual_runtime": runtime,
        "original_runtime": source_runtime,
        "single_visible_gpu": True,
        "cross_environment_continuation": True,
        "bitwise_equivalence_claimed": False,
    }


def export_recovery(
    *,
    run_dir: Path,
    pilot_adapter_dir: Path,
    bundle_zip: Path,
    output_zip: Path,
    resume_module,
    bundle_helpers,
) -> dict:
    config = load_json(run_dir / "run_config.json")
    fingerprint = config.get("fingerprint")
    require(fingerprint == EXPECTED_RUN_FINGERPRINT, "working run fingerprint mismatch")
    selected, rejected = resume_module.select_checkpoint(
        run_dir / "checkpoints",
        fingerprint=fingerprint,
        require_scaler=True,
    )
    require(selected is not None, f"no complete working checkpoint: {rejected}")
    require(selected["step"] >= 590, "no complete working checkpoint >=590")
    checkpoint = Path(selected["path"])
    require(
        REQUIRED_CHECKPOINT_BINARIES <= set(selected["files"]),
        "working checkpoint lacks native state",
    )
    retained_checkpoints = latest_verified_checkpoints(
        resume_module,
        run_dir / "checkpoints",
        fingerprint,
        keep=2,
    )
    if (run_dir / "MAIN_COMPLETE.json").is_file():
        retained_steps = {
            int(path.name.removeprefix("checkpoint-"))
            for path in retained_checkpoints
        }
        require(
            retained_steps == {620, 625},
            "completed recovery export requires verified checkpoints 620 and 625",
        )
    verify_adapter(
        checkpoint,
        expected_config=selected["files"]["adapter_config.json"],
        expected_model=selected["files"]["adapter_model.safetensors"],
    )
    migration = load_json(run_dir / "kaggle_migration.json")
    require(
        migration.get("run_fingerprint") == fingerprint,
        "Kaggle migration record fingerprint mismatch",
    )
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".kaggle-output-", dir=output_zip.parent))
    candidate_zip = output_zip.with_name(output_zip.name + ".new")
    try:
        copy_run_for_recovery(
            source_run_dir=run_dir,
            destination_run_dir=staging / "run" / MAIN_RUN_NAME,
            checkpoint=checkpoint,
            bundle_zip=bundle_zip,
            retained_checkpoints=retained_checkpoints,
        )
        shutil.copytree(pilot_adapter_dir, staging / "pilot" / "adapter")
        retained_steps = [
            int(path.name.removeprefix("checkpoint-"))
            for path in retained_checkpoints
        ]
        bundle_helpers.atomic_write_json(
            staging / "source_summary.json",
            {
                "schema_version": 1,
                "origin": "Kaggle continuation working recovery",
                "run_name": MAIN_RUN_NAME,
                "run_fingerprint": fingerprint,
                "checkpoint_step": selected["step"],
                "checkpoint_manifest_sha256": sha256_file(
                    checkpoint / "checkpoint_manifest.json"
                ),
                "retained_checkpoint_steps": retained_steps,
                "successful_updates": selected["progress"]["successful_updates"],
                "skipped_updates": selected["progress"]["skipped_updates"],
                "input_bundle_sha256": EXPECTED_INPUT_SHA256,
                "original_colab_environment": migration.get("original_runtime"),
                "kaggle_environment": migration.get("actual_runtime"),
                "cross_environment_continuation": True,
                "durable": False,
            },
        )
        files = {
            item.relative_to(staging).as_posix(): sha256_file(item)
            for item in sorted(staging.rglob("*"))
            if item.is_file()
        }
        bundle_helpers.atomic_write_json(
            staging / "manifest.json",
            {
                "schema_version": 1,
                "kind": "triviaqa-kaggle-native-recovery",
                "run_name": MAIN_RUN_NAME,
                "run_fingerprint": fingerprint,
                "checkpoint_step": selected["step"],
                "checkpoint_manifest_sha256": sha256_file(
                    checkpoint / "checkpoint_manifest.json"
                ),
                "retained_checkpoint_steps": retained_steps,
                "files": files,
            },
        )
        verify_recovery_manifest(staging)
        candidate_sha = bundle_helpers._write_deterministic_zip(staging, candidate_zip)
        status = "complete"
        if output_zip.exists():
            status = (
                "already_current"
                if sha256_file(output_zip) == candidate_sha
                else "complete"
            )
        os.replace(candidate_zip, output_zip)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
        if candidate_zip.exists():
            candidate_zip.unlink()
    return {
        "status": status,
        "recovery_zip": str(output_zip),
        "bytes": output_zip.stat().st_size,
        "sha256": sha256_file(output_zip),
        "checkpoint_step": selected["step"],
        "retained_checkpoint_steps": retained_steps,
    }


def verify_completed_working_run(*, working_root: Path) -> dict:
    run_dir = working_root / MAIN_RUN_NAME
    input_zip = run_dir / "input/triviaqa_colab_main_bundle.zip"
    code_dir = working_root / "runner_bundle" / EXPECTED_INPUT_SHA256[:12]
    require(run_dir.is_dir(), f"completed Kaggle run is missing: {run_dir}")
    require(code_dir.is_dir(), f"verified runner bundle is missing: {code_dir}")
    verify_bundle_tree(code_dir)
    _bootstrap, resume_module, runner_module = import_bundle(code_dir)
    fingerprint = load_json(run_dir / "run_config.json").get("fingerprint")
    selected = select_continuation_checkpoint(resume_module, run_dir, fingerprint)
    require(selected["selected"]["step"] == 625, "final verification requires step 625")
    require(
        input_zip.is_file() and sha256_file(input_zip) == EXPECTED_INPUT_SHA256,
        "completed working input ZIP mismatch",
    )
    receipt = runner_module.verify_main_completion(
        run_dir,
        fingerprint=fingerprint,
    )
    return {
        "status": "complete_artifacts_verified",
        "run_fingerprint": fingerprint,
        "final_checkpoint_step": selected["selected"]["step"],
        "receipt": receipt,
    }


def run_kaggle(args) -> dict:
    force_single_gpu_environment()
    recovery = prepare_working_run(
        recovery_source=args.recovery_source.resolve(),
        working_root=args.working_root.resolve(),
        expected_recovery_sha256=getattr(args, "recovery_sha256", None),
    )
    run_dir = Path(recovery["run_dir"])
    pilot_dir = Path(recovery["pilot_run_dir"])
    input_zip = run_dir / "input/triviaqa_colab_main_bundle.zip"
    code_dir = args.working_root / "runner_bundle" / EXPECTED_INPUT_SHA256[:12]
    if not code_dir.exists():
        temporary = code_dir.with_name(code_dir.name + ".tmp")
        require(not temporary.exists(), f"staging path already exists: {temporary}")
        try:
            safe_extract_zip(input_zip, temporary)
            os.replace(temporary, code_dir)
        except Exception:
            if temporary.exists():
                shutil.rmtree(temporary)
            raise
    verify_bundle_tree(code_dir)
    bs_helpers, resume_module, runner_module = import_bundle(code_dir)
    bs_helpers.verify_manifest_files(code_dir)
    fingerprint = load_json(run_dir / "run_config.json").get("fingerprint")
    selected_info = select_continuation_checkpoint(
        resume_module,
        run_dir,
        fingerprint,
    )
    selected = selected_info["selected"]
    verify_adapter(
        Path(selected["path"]),
        expected_config=selected["files"]["adapter_config.json"],
        expected_model=selected["files"]["adapter_model.safetensors"],
    )

    import torch
    require(torch.cuda.is_available(), "CUDA is unavailable")
    require(torch.cuda.device_count() == 1, "exactly one GPU must be visible")
    runtime = resume_module.assert_training_runtime()
    runtime["device_count"] = torch.cuda.device_count()
    runtime["python"] = ".".join(str(value) for value in sys.version_info[:3])
    packages = resume_module.collect_package_versions()
    migration = migration_record(
        recovery=recovery,
        runtime=runtime,
        package_versions=packages,
    )
    bs_helpers.atomic_write_json(run_dir / "kaggle_migration.json", migration)
    if args.validate_only:
        return {
            "status": "validated",
            "run_fingerprint": fingerprint,
            "selected_checkpoint_before_run": selected["step"],
            "checkpoint_selection": selected_info,
            "migration_record": migration,
        }
    install_kaggle_storage_adapter(runner_module, args.working_root)
    install_kaggle_checkpoint_adapter(runner_module, resume_module)
    install_kaggle_pilot_adapter(runner_module, pilot_dir / "adapter")
    receipt_path = args.receipt or (run_dir / "main_receipt.json")
    namespace = type("KaggleArgs", (), {})()
    namespace.bundle_dir = code_dir
    namespace.bundle_zip = input_zip
    namespace.run_dir = run_dir
    namespace.receipt = receipt_path
    receipt = runner_module.run(namespace)
    return {
        "status": receipt.get("status"),
        "run_fingerprint": fingerprint,
        "selected_checkpoint_before_run": selected["step"],
        "checkpoint_selection": selected_info,
        "migration_record": migration,
        "receipt": receipt,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recovery-source",
        "--recovery-zip",
        dest="recovery_source",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--working-root",
        type=Path,
        default=Path("/kaggle/working/triviaqa-kaggle"),
    )
    parser.add_argument("--recovery-sha256")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--export-recovery", type=Path)
    parser.add_argument("--verify-complete", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    if not args.export_recovery:
        if args.recovery_sha256 is not None and not (
            len(args.recovery_sha256) == 64
            and all(character in "0123456789abcdef" for character in args.recovery_sha256)
        ):
            parser.error(
                "--recovery-sha256 must be a lowercase SHA-256 when supplied"
            )
        if args.recovery_source.is_file() and args.recovery_sha256 is None:
            parser.error("an attached recovery ZIP requires --recovery-sha256")
    if args.export_recovery:
        force_single_gpu_environment()
        import torch

        run_dir = args.working_root / MAIN_RUN_NAME
        input_zip = run_dir / "input/triviaqa_colab_main_bundle.zip"
        code_dir = args.working_root / "runner_bundle" / EXPECTED_INPUT_SHA256[:12]
        bs_helpers, resume_module, _runner_module = import_bundle(code_dir)
        result = export_recovery(
            run_dir=run_dir,
            pilot_adapter_dir=args.working_root / PILOT_RUN_NAME / "adapter",
            bundle_zip=input_zip,
            output_zip=args.export_recovery,
            resume_module=resume_module,
            bundle_helpers=bs_helpers,
        )
    elif args.verify_complete:
        result = verify_completed_working_run(working_root=args.working_root)
    else:
        result = run_kaggle(args)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
