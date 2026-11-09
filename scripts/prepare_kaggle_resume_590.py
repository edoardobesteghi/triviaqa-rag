#!/usr/bin/env python3
"""Prepare the private Kaggle native recovery and small support archive."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.colab_qlora_main import (
    MAIN_RUN_NAME,
    PILOT_RUN_NAME,
    main_inputs,
    validate_bundle,
)
from scripts.colab_qlora_resume import select_checkpoint
from triviaqa_rag.colab_finetuning import (
    PACKAGE_PINS,
    _write_deterministic_zip,
    atomic_write_json,
    checkpoint_fingerprint,
    safe_extract_zip,
    sha256_file,
    verify_manifest_files,
)
from triviaqa_rag.kaggle_resume import (
    EXPECTED_INPUT_BYTES,
    EXPECTED_INPUT_SHA256,
    EXPECTED_PILOT_CONFIG_SHA256,
    EXPECTED_PILOT_FINGERPRINT,
    EXPECTED_PILOT_MODEL_SHA256,
    EXPECTED_RUN_FINGERPRINT,
    EXPECTED_STEP590_MANIFEST_SHA256,
    KaggleResumeError,
    copy_run_for_recovery,
    require,
    verify_adapter,
    verify_recovery_manifest,
    validate_native_recovery,
    verify_bundle_tree,
)
SUPPORT_FILES = (
    "scripts/kaggle_qlora_resume_590.py",
    "scripts/prepare_kaggle_resume_590.py",
    "triviaqa_rag/kaggle_resume.py",
)


def build_support_archive(output_root: Path) -> dict:
    support_dir = output_root / "support"
    support_zip = output_root / "triviaqa-kaggle-support-590.zip"
    output_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".kaggle-support-", dir=output_root))
    try:
        for relative in SUPPORT_FILES:
            source = PROJECT_ROOT / relative
            require(source.is_file(), f"support source missing: {relative}")
            destination = staging / Path(relative).name
            shutil.copy2(source, destination)
        files = {
            item.relative_to(staging).as_posix(): sha256_file(item)
            for item in sorted(staging.rglob("*"))
            if item.is_file()
        }
        atomic_write_json(
            staging / "manifest.json",
            {
                "schema_version": 1,
                "kind": "triviaqa-kaggle-support",
                "files": files,
                "input_bundle_sha256": EXPECTED_INPUT_SHA256,
                "run_fingerprint": EXPECTED_RUN_FINGERPRINT,
            },
        )
        if support_dir.exists():
            shutil.rmtree(support_dir)
        os.replace(staging, support_dir)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    zip_sha = _write_deterministic_zip(support_dir, support_zip)
    return {
        "status": "complete",
        "support_zip": str(support_zip),
        "support_zip_bytes": support_zip.stat().st_size,
        "support_zip_sha256": zip_sha,
        "files": list(SUPPORT_FILES),
    }


def validate_source_run(
    *,
    source_run_dir: Path,
    pilot_adapter_dir: Path,
    bundle_zip: Path,
    checkpoint_step: int | None,
    latest_at_least: int | None,
) -> tuple[dict, dict]:
    require(bundle_zip.is_file(), f"input ZIP missing: {bundle_zip}")
    require(bundle_zip.stat().st_size == EXPECTED_INPUT_BYTES, "input ZIP byte count mismatch")
    require(sha256_file(bundle_zip) == EXPECTED_INPUT_SHA256, "input ZIP SHA-256 mismatch")
    with tempfile.TemporaryDirectory(prefix="kaggle-input-bundle-", dir="/private/tmp") as td:
        bundle_dir = Path(td)
        safe_extract_zip(bundle_zip, bundle_dir)
        verify_bundle_tree(bundle_dir)
        verify_manifest_files(bundle_dir)
        bundle = validate_bundle(bundle_dir, bundle_zip)
        config = json.loads((source_run_dir / "run_config.json").read_text(encoding="utf-8"))
        expected_inputs = main_inputs(
            bundle=bundle,
            model_config_sha256=config.get("fingerprint_inputs", {}).get("model_config_sha256"),
            package_versions=PACKAGE_PINS,
        )
        expected_inputs["protocol_sha256"] = sha256_file(bundle_dir / "protocol.json")
    require(
        config.get("fingerprint_inputs") == expected_inputs,
        "persisted run config differs from the accepted Kaggle inputs",
    )
    fingerprint = checkpoint_fingerprint(config["fingerprint_inputs"])
    require(
        config.get("run_name") == MAIN_RUN_NAME
        and config.get("profile") == "main_5k"
        and config.get("fingerprint") == fingerprint == EXPECTED_RUN_FINGERPRINT,
        "source run identity mismatch",
    )
    cached_input = source_run_dir / "input/triviaqa_colab_main_bundle.zip"
    require(cached_input.is_file(), "source run lacks cached input ZIP")
    require(sha256_file(cached_input) == EXPECTED_INPUT_SHA256, "source cached input ZIP mismatch")
    selected, rejected = select_checkpoint(
        source_run_dir / "checkpoints",
        fingerprint=fingerprint,
        require_scaler=True,
    )
    require(selected is not None, f"source run has no fully verified checkpoint: {rejected}")
    if checkpoint_step is not None:
        require(selected["step"] == checkpoint_step, f"expected checkpoint step {checkpoint_step}")
    if latest_at_least is not None:
        require(selected["step"] >= latest_at_least, f"latest complete checkpoint is below {latest_at_least}")
    checkpoint = Path(selected["path"])
    marker = json.loads((checkpoint / "COMPLETE.json").read_text(encoding="utf-8"))
    if selected["step"] == 590:
        require(
            marker.get("manifest_sha256") == EXPECTED_STEP590_MANIFEST_SHA256,
            "checkpoint-590 manifest anchor mismatch",
        )
    progress = selected["progress"]
    require(
        progress["successful_updates"] >= 1
        and progress["successful_updates"] + progress["skipped_updates"]
        == selected["step"],
        "source checkpoint progress mismatch",
    )
    verify_adapter(
        checkpoint,
        expected_config=selected["files"]["adapter_config.json"],
        expected_model=selected["files"]["adapter_model.safetensors"],
    )
    verify_adapter(
        pilot_adapter_dir,
        expected_config=EXPECTED_PILOT_CONFIG_SHA256,
        expected_model=EXPECTED_PILOT_MODEL_SHA256,
    )
    return selected, {
        "run_name": MAIN_RUN_NAME,
        "run_fingerprint": fingerprint,
        "checkpoint_step": selected["step"],
        "checkpoint_manifest_sha256": marker["manifest_sha256"],
        "successful_updates": progress["successful_updates"],
        "skipped_updates": progress["skipped_updates"],
        "input_bundle_sha256": EXPECTED_INPUT_SHA256,
        "pilot_run_fingerprint": EXPECTED_PILOT_FINGERPRINT,
        "pilot_adapter_config_sha256": EXPECTED_PILOT_CONFIG_SHA256,
        "pilot_adapter_model_sha256": EXPECTED_PILOT_MODEL_SHA256,
    }


def build_native_recovery(
    *,
    source_run_dir: Path,
    pilot_adapter_dir: Path,
    bundle_zip: Path,
    output_zip: Path,
) -> dict:
    require(not output_zip.exists(), f"native recovery archive already exists: {output_zip}")
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    selected, summary = validate_source_run(
        source_run_dir=source_run_dir,
        pilot_adapter_dir=pilot_adapter_dir,
        bundle_zip=bundle_zip,
        checkpoint_step=590,
        latest_at_least=None,
    )
    staging = Path(tempfile.mkdtemp(prefix=".kaggle-native-", dir=output_zip.parent))
    try:
        checkpoint_source = Path(selected["path"])
        copy_run_for_recovery(
            source_run_dir=source_run_dir,
            destination_run_dir=staging / "run" / MAIN_RUN_NAME,
            checkpoint=checkpoint_source,
            bundle_zip=bundle_zip,
        )
        shutil.copytree(pilot_adapter_dir, staging / "pilot" / "adapter")
        provenance = {
            "schema_version": 1,
            "origin": "Colab native checkpoint recovery",
            "source_run_name": MAIN_RUN_NAME,
            "source_run_fingerprint": EXPECTED_RUN_FINGERPRINT,
            "source_checkpoint_step": 590,
            "source_checkpoint_manifest_sha256": EXPECTED_STEP590_MANIFEST_SHA256,
            "source_checkpoint_successful_updates": summary["successful_updates"],
            "source_checkpoint_skipped_updates": summary["skipped_updates"],
            "checkpoint_step": 590,
            "checkpoint_manifest_sha256": EXPECTED_STEP590_MANIFEST_SHA256,
            "source_input_zip_sha256": EXPECTED_INPUT_SHA256,
            "pilot_run_fingerprint": EXPECTED_PILOT_FINGERPRINT,
            "pilot_adapter_config_sha256": EXPECTED_PILOT_CONFIG_SHA256,
            "pilot_adapter_model_sha256": EXPECTED_PILOT_MODEL_SHA256,
            "binary_integrity_verified_before_archive": True,
            "original_colab_environment": {
                "gpu": "Tesla T4",
                "torch": "2.14.1+cu130",
                "cuda": "13.0",
            },
            "kaggle_restore_verified": False,
            "persistence": (
                "This private native archive is the recovery artifact; "
                "/kaggle/working alone is not durable."
            ),
        }
        atomic_write_json(staging / "source_summary.json", provenance)
        files = {
            item.relative_to(staging).as_posix(): sha256_file(item)
            for item in sorted(staging.rglob("*"))
            if item.is_file()
        }
        atomic_write_json(
            staging / "manifest.json",
            {
                "schema_version": 1,
                "kind": "triviaqa-kaggle-native-recovery",
                "run_name": MAIN_RUN_NAME,
                "run_fingerprint": EXPECTED_RUN_FINGERPRINT,
                "checkpoint_step": 590,
                "checkpoint_manifest_sha256": EXPECTED_STEP590_MANIFEST_SHA256,
                "files": files,
            },
        )
        verify_recovery_manifest(staging)
        validate_native_recovery(staging)
        os.replace(staging, output_zip.with_suffix(""))
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    bundle_dir = output_zip.with_suffix("")
    zip_sha = _write_deterministic_zip(bundle_dir, output_zip)
    return {
        "status": "complete",
        "native_archive": str(output_zip),
        "native_archive_bytes": output_zip.stat().st_size,
        "native_archive_sha256": zip_sha,
        "checkpoint_step": 590,
        "checkpoint_manifest_sha256": EXPECTED_STEP590_MANIFEST_SHA256,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "output/kaggle-resume-590",
    )
    parser.add_argument("--support-only", action="store_true")
    parser.add_argument("--source-run-dir", type=Path)
    parser.add_argument("--pilot-adapter-dir", type=Path)
    parser.add_argument("--bundle-zip", type=Path, default=PROJECT_ROOT / "output/colab-main-5000/triviaqa_colab_main_5000_bundle.zip")
    args = parser.parse_args(argv)
    summary = build_support_archive(args.output_root)
    if not args.support_only:
        if args.source_run_dir is None or args.pilot_adapter_dir is None:
            parser.error("native recovery requires --source-run-dir and --pilot-adapter-dir")
        native = build_native_recovery(
            source_run_dir=args.source_run_dir.resolve(),
            pilot_adapter_dir=args.pilot_adapter_dir.resolve(),
            bundle_zip=args.bundle_zip.resolve(),
            output_zip=args.output_root / "triviaqa-main-590-native-recovery.zip",
        )
        summary["native_recovery"] = native
    else:
        existing_native = args.output_root / "triviaqa-main-590-native-recovery.zip"
        summary["native_recovery"] = (
            {
                "status": "already_present",
                "native_archive": str(existing_native),
                "native_archive_bytes": existing_native.stat().st_size,
                "native_archive_sha256": sha256_file(existing_native),
                "checkpoint_step": 590,
                "checkpoint_manifest_sha256": EXPECTED_STEP590_MANIFEST_SHA256,
            }
            if existing_native.is_file()
            else {
                "status": "not_prepared",
                "reason": "real checkpoint-590 native files were not supplied",
            }
        )
    atomic_write_json(args.output_root / "preparation_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
