from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from contextlib import redirect_stdout
from types import SimpleNamespace
import zipfile
from pathlib import Path

import pytest

import scripts.kaggle_qlora_resume_590 as kaggle_launcher
import scripts.prepare_kaggle_resume_590 as kaggle_prepare
import triviaqa_rag.kaggle_resume as kaggle_common
from scripts.colab_qlora_main import (
    MAIN_RUN_NAME,
    main_inputs,
    validate_bundle,
    verify_marker,
)
from scripts.colab_qlora_resume import PACKAGE_PINS
from triviaqa_rag.colab_finetuning import checkpoint_fingerprint, sha256_file


ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = ROOT / "output/colab-main-5000/triviaqa_colab_main_5000_bundle"
BUNDLE_ZIP = ROOT / "output/colab-main-5000/triviaqa_colab_main_5000_bundle.zip"


@pytest.fixture(scope="module", autouse=True)
def extracted_bundle(published_main_bundle: Path):
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(globals(), "BUNDLE_DIR", published_main_bundle)
        yield


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def adapter_config() -> dict:
    return {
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
        "revision": None,
        "task_type": "CAUSAL_LM",
    }


def patch_expected_hashes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fingerprint: str,
    manifest_sha: str,
    pilot_config: str,
    pilot_model: str,
) -> None:
    for module in (kaggle_common, kaggle_launcher, kaggle_prepare):
        monkeypatch.setattr(module, "EXPECTED_RUN_FINGERPRINT", fingerprint)
        monkeypatch.setattr(module, "EXPECTED_STEP590_MANIFEST_SHA256", manifest_sha)
        if hasattr(module, "EXPECTED_PILOT_CONFIG_SHA256"):
            monkeypatch.setattr(module, "EXPECTED_PILOT_CONFIG_SHA256", pilot_config)
        if hasattr(module, "EXPECTED_PILOT_MODEL_SHA256"):
            monkeypatch.setattr(module, "EXPECTED_PILOT_MODEL_SHA256", pilot_model)


def make_source_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    checkpoint_step: int = 590,
) -> tuple[Path, Path, str]:
    bundle = validate_bundle(BUNDLE_DIR, BUNDLE_ZIP)
    inputs = main_inputs(
        bundle=bundle,
        model_config_sha256="a" * 64,
        package_versions=PACKAGE_PINS,
    )
    fingerprint = checkpoint_fingerprint(inputs)
    run_dir = tmp_path / "source-run"
    write_json(
        run_dir / "run_config.json",
        {
            "schema_version": 1,
            "run_name": MAIN_RUN_NAME,
            "profile": "main_5k",
            "fingerprint": fingerprint,
            "fingerprint_inputs": inputs,
            "created_at_utc": "2026-11-08T11:04:18Z",
        },
    )
    write_json(
        run_dir / "run_state.json",
        {
            "attempted_boundaries": 0,
            "max_steps": 625,
            "run_fingerprint": fingerprint,
            "status": "training_or_resuming",
        },
    )
    input_path = run_dir / "input/triviaqa_colab_main_bundle.zip"
    input_path.parent.mkdir(parents=True)
    shutil.copy2(BUNDLE_ZIP, input_path)
    checkpoint = run_dir / "checkpoints" / f"checkpoint-{checkpoint_step}"
    checkpoint.mkdir(parents=True)
    write_json(checkpoint / "adapter_config.json", adapter_config())
    (checkpoint / "adapter_model.safetensors").write_bytes(
        f"main-adapter-{checkpoint_step}".encode()
    )
    for name in (
        "optimizer.pt",
        "rng_state.pth",
        "scaler.pt",
        "scheduler.pt",
        "training_args.bin",
    ):
        (checkpoint / name).write_bytes(f"{name}-{checkpoint_step}".encode())
    write_json(
        checkpoint / "amp_progress.json",
        {
            "successful_updates": checkpoint_step,
            "skipped_updates": 0,
            "saved_steps": [1, *range(5, checkpoint_step + 1, 5)],
        },
    )
    write_json(
        checkpoint / "trainer_state.json",
        {
            "global_step": checkpoint_step,
            "max_steps": 625,
            "log_history": [{"step": checkpoint_step}],
        },
    )
    hashes = {
        item.relative_to(checkpoint).as_posix(): sha256_file(item)
        for item in sorted(checkpoint.rglob("*"))
        if item.is_file()
    }
    write_json(
        checkpoint / "checkpoint_manifest.json",
        {
            "step": checkpoint_step,
            "fingerprint": fingerprint,
            "files": hashes,
            "completed_at_utc": "2026-11-09T11:03:17Z",
        },
    )
    manifest_sha = sha256_file(checkpoint / "checkpoint_manifest.json")
    write_json(
        checkpoint / "COMPLETE.json",
        {
            "step": checkpoint_step,
            "fingerprint": fingerprint,
            "manifest_sha256": manifest_sha,
            "completed_at_utc": "2026-11-09T11:03:17Z",
        },
    )
    pilot = tmp_path / "pilot"
    write_json(pilot / "adapter_config.json", adapter_config())
    (pilot / "adapter_model.safetensors").write_bytes(b"pilot-adapter")
    pilot_config_sha = sha256_file(pilot / "adapter_config.json")
    pilot_model_sha = sha256_file(pilot / "adapter_model.safetensors")
    patch_expected_hashes(
        monkeypatch,
        fingerprint=fingerprint,
        manifest_sha=manifest_sha,
        pilot_config=pilot_config_sha,
        pilot_model=pilot_model_sha,
    )
    return run_dir, pilot, fingerprint


def build_native_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path, Path]:
    source, pilot, _fingerprint = make_source_run(tmp_path, monkeypatch)
    output = tmp_path / "triviaqa-main-590-native-recovery.zip"
    kaggle_prepare.build_native_recovery(
        source_run_dir=source,
        pilot_adapter_dir=pilot,
        bundle_zip=BUNDLE_ZIP,
        output_zip=output,
    )
    return output, source, pilot


def retarget_checkpoint(source: Path, destination: Path, step: int) -> None:
    shutil.copytree(source, destination)
    progress_path = destination / "amp_progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    progress["successful_updates"] = step
    progress["skipped_updates"] = 0
    progress["saved_steps"] = [1, *range(5, step + 1, 5)]
    write_json(progress_path, progress)
    state_path = destination / "trainer_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["global_step"] = step
    state["max_steps"] = 625
    state.setdefault("log_history", []).append({"step": step})
    write_json(state_path, state)
    manifest_path = destination / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["step"] = step
    manifest["files"]["amp_progress.json"] = sha256_file(progress_path)
    manifest["files"]["trainer_state.json"] = sha256_file(state_path)
    write_json(manifest_path, manifest)
    marker_path = destination / "COMPLETE.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["step"] = step
    marker["manifest_sha256"] = sha256_file(manifest_path)
    write_json(marker_path, marker)


def test_support_archive_contains_launcher_and_matching_manifest() -> None:
    path = ROOT / "output/kaggle-resume-590/triviaqa-kaggle-support-590.zip"
    support_sha256 = sha256_file(path)
    assert support_sha256 == "fb974fe0f468c7ac6ef79ffb1caae8c26f89ec97f4882dd2c3c9b11a5df0c6c2"
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        manifest = json.loads(archive.read("manifest.json"))
    assert names == {*manifest["files"], "manifest.json"}
    assert "kaggle_qlora_resume_590.py" in names
    assert "prepare_kaggle_resume_590.py" in names
    assert "kaggle_resume.py" in names
    sources = {
        "kaggle_qlora_resume_590.py": ROOT / "scripts/kaggle_qlora_resume_590.py",
        "prepare_kaggle_resume_590.py": ROOT / "scripts/prepare_kaggle_resume_590.py",
        "kaggle_resume.py": ROOT / "triviaqa_rag/kaggle_resume.py",
    }
    for name, source in sources.items():
        assert manifest["files"][name] == sha256_file(source)
    notebook = (ROOT / "notebooks/04_kaggle_qlora_resume_590.ipynb").read_text(
        encoding="utf-8"
    )
    assert support_sha256 in notebook
    for source in sources.values():
        assert sha256_file(source) in notebook


def test_native_recovery_prepare_requires_590_native_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, pilot, _fingerprint = make_source_run(tmp_path, monkeypatch)
    shutil.rmtree(source / "checkpoints/checkpoint-590")
    with pytest.raises(kaggle_common.KaggleResumeError, match="no fully verified checkpoint"):
        kaggle_prepare.build_native_recovery(
            source_run_dir=source,
            pilot_adapter_dir=pilot,
            bundle_zip=BUNDLE_ZIP,
            output_zip=tmp_path / "missing-checkpoint.zip",
        )

    second_root = tmp_path / "second"
    second_root.mkdir()
    second_source, second_pilot, _fingerprint = make_source_run(
        second_root,
        monkeypatch,
    )
    (second_source / "checkpoints/checkpoint-590/optimizer.pt").write_bytes(b"")
    with pytest.raises(kaggle_common.KaggleResumeError, match="no fully verified checkpoint"):
        kaggle_prepare.build_native_recovery(
            source_run_dir=second_source,
            pilot_adapter_dir=second_pilot,
            bundle_zip=BUNDLE_ZIP,
            output_zip=tmp_path / "missing-native-state.zip",
        )


def test_native_recovery_validates_and_stages_read_only_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive, _source, _pilot = build_native_fixture(tmp_path, monkeypatch)
    extracted = tmp_path / "extracted"
    kaggle_common.safe_extract_zip(archive, extracted)
    info = kaggle_common.validate_native_recovery(extracted)
    assert info["checkpoint_step"] == 590
    assert info["successful_updates"] == 590
    assert info["skipped_updates"] == 0
    working = tmp_path / "kaggle-working"
    staged = kaggle_launcher.prepare_working_run(
        recovery_source=archive,
        working_root=working,
    )
    assert (working / MAIN_RUN_NAME / "checkpoints/checkpoint-590").is_dir()
    assert staged["run_fingerprint"] == info["run_fingerprint"]
    directory_working = tmp_path / "kaggle-working-directory"
    directory_staged = kaggle_launcher.prepare_working_run(
        recovery_source=extracted,
        working_root=directory_working,
    )
    assert directory_staged["recovery_source_kind"] == "extracted_directory"
    assert (
        directory_working / MAIN_RUN_NAME / "checkpoints/checkpoint-590"
    ).is_dir()


def test_native_recovery_rejects_wrong_fingerprint_and_unsafe_zip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive, _source, _pilot = build_native_fixture(tmp_path, monkeypatch)
    extracted = tmp_path / "extracted"
    kaggle_common.safe_extract_zip(archive, extracted)
    config_path = extracted / "run" / MAIN_RUN_NAME / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["fingerprint"] = "0" * 64
    config_path.write_text(json.dumps(config, sort_keys=True) + "\n", encoding="utf-8")
    recovery_manifest_path = extracted / "manifest.json"
    recovery_manifest = json.loads(recovery_manifest_path.read_text(encoding="utf-8"))
    recovery_manifest["files"][
        config_path.relative_to(extracted).as_posix()
    ] = sha256_file(config_path)
    recovery_manifest_path.write_text(
        json.dumps(recovery_manifest, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(kaggle_common.KaggleResumeError, match="run config identity"):
        kaggle_common.validate_native_recovery(extracted)

    unsafe = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(unsafe, "w") as handle:
        handle.writestr("../escape", "bad")
    with pytest.raises(kaggle_common.KaggleResumeError, match="unsafe"):
        kaggle_common.safe_extract_zip(unsafe, tmp_path / "unsafe-output")

    symlink = tmp_path / "symlink.zip"
    info = zipfile.ZipInfo("link")
    info.create_system = 3
    info.external_attr = (0o120777 << 16)
    with zipfile.ZipFile(symlink, "w") as handle:
        handle.writestr(info, "target")
    with pytest.raises(kaggle_common.KaggleResumeError, match="symlink"):
        kaggle_common.safe_extract_zip(symlink, tmp_path / "symlink-output")


def test_native_recovery_rejects_wrong_590_completion_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive, _source, _pilot = build_native_fixture(tmp_path, monkeypatch)
    extracted = tmp_path / "extracted-time"
    kaggle_common.safe_extract_zip(archive, extracted)
    marker_path = (
        extracted
        / "run"
        / MAIN_RUN_NAME
        / "checkpoints/checkpoint-590/COMPLETE.json"
    )
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["completed_at_utc"] = "2026-11-09T11:03:18Z"
    write_json(marker_path, marker)
    manifest_path = extracted / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    relative = marker_path.relative_to(extracted).as_posix()
    manifest["files"][relative] = sha256_file(marker_path)
    write_json(manifest_path, manifest)
    with pytest.raises(kaggle_common.KaggleResumeError, match="completion-time"):
        kaggle_common.validate_native_recovery(extracted)


def test_working_adapter_rejects_outside_path_and_forces_single_gpu(
    tmp_path: Path,
) -> None:
    working = tmp_path / "working"
    working.mkdir()
    with pytest.raises(kaggle_common.KaggleResumeError, match="escapes"):
        kaggle_common.verify_persistent_workdir(
            tmp_path / "outside",
            working_root=working,
        )
    kaggle_launcher.force_single_gpu_environment()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    link = tmp_path / "working-link"
    link.symlink_to(working, target_is_directory=True)
    with pytest.raises(kaggle_common.KaggleResumeError, match="symlink"):
        kaggle_common.verify_persistent_workdir(
            link / "run",
            working_root=link,
        )


def test_kaggle_migration_record_preserves_runtime_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recovery = {
        "checkpoint_step": 590,
        "checkpoint_manifest_sha256": kaggle_common.EXPECTED_STEP590_MANIFEST_SHA256,
        "recovery_source_kind": "zip",
        "recovery_zip_sha256": "1" * 64,
        "recovery_manifest_sha256": "2" * 64,
        "pilot_adapter_config_sha256": kaggle_common.EXPECTED_PILOT_CONFIG_SHA256,
        "pilot_adapter_model_sha256": kaggle_common.EXPECTED_PILOT_MODEL_SHA256,
        "source_summary": {
            "original_colab_environment": {
                "gpu": "Tesla T4",
                "torch": "2.14.1+cu130",
                "cuda": "13.0",
            }
        },
    }
    runtime = {
        "compute_capability": [7, 5],
        "cuda": "12.8",
        "device_count": 1,
        "gpu": "Tesla T4",
        "python": "3.13.16",
        "torch": "2.9.0+cu128",
    }
    record = kaggle_launcher.migration_record(
        recovery=recovery,
        runtime=runtime,
        package_versions=PACKAGE_PINS,
    )
    assert record["source_platform"] == "Colab"
    assert record["target_platform"] == "Kaggle"
    assert record["source_checkpoint_successful_updates"] == 590
    assert record["source_checkpoint_skipped_updates"] == 0
    assert record["recovery_checkpoint_step"] == 590
    assert record["native_recovery_manifest_sha256"] == "2" * 64
    assert record["actual_runtime"]["python"] == "3.13.16"
    assert record["cross_environment_continuation"] is True
    assert record["bitwise_equivalence_claimed"] is False
    with pytest.raises(kaggle_common.KaggleResumeError, match="exactly one"):
        kaggle_launcher.migration_record(
            recovery=recovery,
            runtime={**runtime, "device_count": 2},
            package_versions=PACKAGE_PINS,
        )
    directory_record = kaggle_launcher.migration_record(
        recovery={
            **recovery,
            "recovery_source_kind": "extracted_directory",
            "recovery_zip_sha256": None,
        },
        runtime=runtime,
        package_versions=PACKAGE_PINS,
    )
    assert directory_record["native_recovery_zip_sha256"] is None
    assert directory_record["native_recovery_manifest_sha256"] == "2" * 64


def test_higher_verified_checkpoint_is_preferred_and_below_590_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, _pilot, fingerprint = make_source_run(tmp_path, monkeypatch)
    checkpoint590 = source / "checkpoints/checkpoint-590"
    checkpoint595 = source / "checkpoints/checkpoint-595"
    shutil.copytree(checkpoint590, checkpoint595)
    progress_path = checkpoint595 / "amp_progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    progress["successful_updates"] = 595
    progress["saved_steps"].append(595)
    write_json(progress_path, progress)
    state_path = checkpoint595 / "trainer_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["global_step"] = 595
    state["log_history"].append({"step": 595})
    write_json(state_path, state)
    manifest_path = checkpoint595 / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["step"] = 595
    manifest["files"]["amp_progress.json"] = sha256_file(progress_path)
    manifest["files"]["trainer_state.json"] = sha256_file(state_path)
    write_json(manifest_path, manifest)
    marker_path = checkpoint595 / "COMPLETE.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["step"] = 595
    marker["manifest_sha256"] = sha256_file(manifest_path)
    write_json(marker_path, marker)
    selected = kaggle_launcher.select_continuation_checkpoint(
        __import__("scripts.colab_qlora_resume", fromlist=["select_checkpoint"]),
        source,
        fingerprint,
    )
    assert selected["selected"]["step"] == 595

    shutil.rmtree(source / "checkpoints/checkpoint-590")
    shutil.rmtree(source / "checkpoints/checkpoint-595")
    below = tmp_path / "below"
    source_below, _pilot_below, fingerprint_below = make_source_run(
        below,
        monkeypatch,
        checkpoint_step=585,
    )
    with pytest.raises(kaggle_common.KaggleResumeError, match=">=590"):
        kaggle_launcher.select_continuation_checkpoint(
            __import__("scripts.colab_qlora_resume", fromlist=["select_checkpoint"]),
            source_below,
            fingerprint_below,
        )


def test_kaggle_checkpoint_adapter_never_falls_back_to_step_zero(
    tmp_path: Path,
) -> None:
    selected = {
        "step": 590,
        "path": str(tmp_path / "checkpoints/checkpoint-590"),
        "files": {},
        "progress": {"successful_updates": 590, "skipped_updates": 0},
    }
    observed_states = []
    resume = SimpleNamespace(
        select_checkpoint=lambda *_args, **_kwargs: (selected, [])
    )
    runner = SimpleNamespace(
        select_checkpoint=lambda *_args, **_kwargs: (None, []),
        write_run_state=lambda run_dir, value: observed_states.append((run_dir, value)),
    )
    kaggle_common.install_kaggle_checkpoint_adapter(runner, resume)
    accepted, rejected = runner.select_checkpoint(
        tmp_path / "checkpoints",
        fingerprint="a" * 64,
        require_scaler=True,
    )
    assert accepted is selected and rejected == []
    runner.write_run_state(
        tmp_path,
        {
            "status": "training_or_resuming",
            "run_fingerprint": "a" * 64,
            "attempted_boundaries": 0,
        },
    )
    assert observed_states[-1][1]["attempted_boundaries"] == 590

    missing_resume = SimpleNamespace(
        select_checkpoint=lambda *_args, **_kwargs: (None, [])
    )
    missing_runner = SimpleNamespace(
        select_checkpoint=lambda *_args, **_kwargs: (None, []),
        write_run_state=lambda *_args, **_kwargs: None,
    )
    kaggle_common.install_kaggle_checkpoint_adapter(
        missing_runner,
        missing_resume,
    )
    with pytest.raises(kaggle_common.KaggleResumeError, match=">=590"):
        missing_runner.select_checkpoint(
            tmp_path / "checkpoints",
            fingerprint="a" * 64,
            require_scaler=True,
        )


def test_import_bundle_registers_bootstrap_before_importing_dataclasses(
    tmp_path: Path,
) -> None:
    bundle_dir = tmp_path / "bundle"
    kaggle_common.safe_extract_zip(BUNDLE_ZIP, bundle_dir)
    bootstrap, resume_module, runner_module = kaggle_launcher.import_bundle(bundle_dir)
    assert sys.modules["colab_finetuning"] is bootstrap
    assert Path(resume_module.__file__).resolve().parent == bundle_dir.resolve()
    assert Path(runner_module.__file__).resolve().parent == bundle_dir.resolve()
    (bundle_dir / "unexpected.py").write_text("raise RuntimeError\n", encoding="utf-8")
    with pytest.raises(kaggle_common.KaggleResumeError, match="coverage"):
        kaggle_common.verify_bundle_tree(bundle_dir)


def test_prepare_working_run_keeps_read_only_archive_and_rejects_conflict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive, _source, _pilot = build_native_fixture(tmp_path, monkeypatch)
    archive_before = sha256_file(archive)
    working = tmp_path / "kaggle-working"
    with pytest.raises(kaggle_common.KaggleResumeError, match="SHA-256 mismatch"):
        kaggle_launcher.prepare_working_run(
            recovery_source=archive,
            working_root=working,
            expected_recovery_sha256="0" * 64,
        )
    assert not working.exists()
    staged = kaggle_launcher.prepare_working_run(
        recovery_source=archive,
        working_root=working,
        expected_recovery_sha256=archive_before,
    )
    assert staged["recovery_zip_sha256"] == archive_before
    assert sha256_file(archive) == archive_before

    conflicting = tmp_path / "conflicting-working"
    conflicting.mkdir()
    sentinel = conflicting / "user-output.txt"
    sentinel.write_text("preserve me", encoding="utf-8")
    with pytest.raises(kaggle_common.KaggleResumeError, match="compatible main run"):
        kaggle_launcher.prepare_working_run(
            recovery_source=archive,
            working_root=conflicting,
        )
    assert sentinel.read_text(encoding="utf-8") == "preserve me"


def test_native_recovery_export_is_deterministic_and_reentry_safe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive, _source, _pilot = build_native_fixture(tmp_path, monkeypatch)
    working = tmp_path / "kaggle-working"
    staged = kaggle_launcher.prepare_working_run(
        recovery_source=archive,
        working_root=working,
    )
    run_dir = Path(staged["run_dir"])
    fingerprint = staged["run_fingerprint"]
    write_json(
        run_dir / "kaggle_migration.json",
        {
            "run_fingerprint": fingerprint,
            "original_runtime": {
                "gpu": "Tesla T4",
                "torch": "2.14.1+cu130",
                "cuda": "13.0",
            },
            "actual_runtime": {
                "gpu": "Tesla T4",
                "torch": "2.11.0+cu130",
                "cuda": "13.0",
                "compute_capability": [7, 5],
                "device_count": 1,
            },
        },
    )
    from scripts import colab_qlora_resume
    from triviaqa_rag import colab_finetuning

    output = tmp_path / "triviaqa-main-native-recovery.zip"
    first = kaggle_launcher.export_recovery(
        run_dir=run_dir,
        pilot_adapter_dir=Path(staged["pilot_run_dir"]) / "adapter",
        bundle_zip=BUNDLE_ZIP,
        output_zip=output,
        resume_module=colab_qlora_resume,
        bundle_helpers=colab_finetuning,
    )
    second = kaggle_launcher.export_recovery(
        run_dir=run_dir,
        pilot_adapter_dir=Path(staged["pilot_run_dir"]) / "adapter",
        bundle_zip=BUNDLE_ZIP,
        output_zip=output,
        resume_module=colab_qlora_resume,
        bundle_helpers=colab_finetuning,
    )
    assert first["status"] == "complete"
    assert second["status"] == "already_current"
    assert first["sha256"] == second["sha256"] == sha256_file(output)


def test_completed_export_retains_both_checkpoints_and_inventory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive, _source, _pilot = build_native_fixture(tmp_path, monkeypatch)
    working = tmp_path / "completed-working"
    staged = kaggle_launcher.prepare_working_run(
        recovery_source=archive,
        working_root=working,
    )
    run_dir = Path(staged["run_dir"])
    fingerprint = staged["run_fingerprint"]
    retarget_checkpoint(
        run_dir / "checkpoints/checkpoint-590",
        run_dir / "checkpoints/checkpoint-620",
        620,
    )
    retarget_checkpoint(
        run_dir / "checkpoints/checkpoint-590",
        run_dir / "checkpoints/checkpoint-625",
        625,
    )
    analysis_path = run_dir / "course_test_analysis.json"
    write_json(analysis_path, {"run_fingerprint": fingerprint, "status": "complete"})
    inventory = {}
    for step in (620, 625):
        for name in (
            "COMPLETE.json",
            "adapter_config.json",
            "amp_progress.json",
            "checkpoint_manifest.json",
            "trainer_state.json",
        ):
            relative = f"checkpoints/checkpoint-{step}/{name}"
            inventory[relative] = sha256_file(run_dir / relative)
    inventory["course_test_analysis.json"] = sha256_file(analysis_path)
    write_json(
        run_dir / "MAIN_COMPLETE.json",
        {
            "status": "complete",
            "fingerprint": fingerprint,
            "files": inventory,
        },
    )
    write_json(
        run_dir / "kaggle_migration.json",
        {
            "run_fingerprint": fingerprint,
            "original_runtime": {
                "gpu": "Tesla T4",
                "torch": "2.14.1+cu130",
                "cuda": "13.0",
            },
            "actual_runtime": {
                "gpu": "Tesla T4",
                "torch": "2.11.0+cu130",
                "cuda": "13.0",
                "compute_capability": [7, 5],
                "device_count": 1,
            },
        },
    )

    from scripts import colab_qlora_resume
    from triviaqa_rag import colab_finetuning

    output = tmp_path / "completed-native-recovery.zip"
    exported = kaggle_launcher.export_recovery(
        run_dir=run_dir,
        pilot_adapter_dir=Path(staged["pilot_run_dir"]) / "adapter",
        bundle_zip=BUNDLE_ZIP,
        output_zip=output,
        resume_module=colab_qlora_resume,
        bundle_helpers=colab_finetuning,
    )
    assert set(exported["retained_checkpoint_steps"]) == {620, 625}
    restored_root = tmp_path / "restored"
    restored = kaggle_launcher.prepare_working_run(
        recovery_source=output,
        working_root=restored_root,
    )
    restored_run = Path(restored["run_dir"])
    assert (restored_run / "checkpoints/checkpoint-620").is_dir()
    assert (restored_run / "checkpoints/checkpoint-625").is_dir()
    marker = verify_marker(restored_run / "MAIN_COMPLETE.json", fingerprint)
    assert set(marker["files"]) == set(inventory)
    shutil.rmtree(run_dir / "checkpoints/checkpoint-620")
    with pytest.raises(kaggle_common.KaggleResumeError, match="620 and 625"):
        kaggle_launcher.export_recovery(
            run_dir=run_dir,
            pilot_adapter_dir=Path(staged["pilot_run_dir"]) / "adapter",
            bundle_zip=BUNDLE_ZIP,
            output_zip=tmp_path / "incomplete-completed-native-recovery.zip",
            resume_module=colab_qlora_resume,
            bundle_helpers=colab_finetuning,
        )


def test_notebook_torch_identity_uses_comparable_records() -> None:
    path = ROOT / "notebooks/04_kaggle_qlora_resume_590.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    source = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    tree = ast.parse(source)
    functions = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"torch_identity_record", "verify_torch_identity"}
    }
    assert set(functions) == {"torch_identity_record", "verify_torch_identity"}
    namespace = {}
    exec(
        compile(
            ast.Module(body=list(functions.values()), type_ignores=[]),
            str(path),
            "exec",
        ),
        namespace,
    )
    module = SimpleNamespace(__file__="/tmp/torch.py", __version__="2.11.0+cu130")
    module.version = SimpleNamespace(cuda="13.0")
    before = namespace["torch_identity_record"](module, "2.11.0+cu130")
    assert set(before) == {"distribution", "loaded", "cuda", "file"}
    namespace["verify_torch_identity"](before, dict(before), module, module)
    with pytest.raises(RuntimeError, match="changed CUDA PyTorch"):
        namespace["verify_torch_identity"](
            before,
            {**before, "distribution": "2.12.0"},
            module,
            module,
        )


def test_notebook_streams_child_output_and_cleans_interrupted_group(
    tmp_path: Path,
) -> None:
    notebook = json.loads(
        (ROOT / "notebooks/04_kaggle_qlora_resume_590.ipynb").read_text(
            encoding="utf-8"
        )
    )
    source = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code" and "def run_streaming(" in "".join(cell["source"])
    )
    tree = ast.parse(source)
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run_streaming"
    )
    namespace = {
        "os": os,
        "queue": __import__("queue"),
        "signal": __import__("signal"),
        "subprocess": subprocess,
        "threading": threading,
    }
    exec(
        compile(
            ast.Module(body=[function], type_ignores=[]),
            "notebook-run-streaming",
            "exec",
        ),
        namespace,
    )

    output = io.StringIO()
    with redirect_stdout(output):
        namespace["run_streaming"](
            [
                sys.executable,
                "-c",
                "print('visible-output', flush=True); print('visible-error', file=__import__('sys').stderr, flush=True)",
            ],
            dict(os.environ),
        )
    assert output.getvalue().splitlines() == ["visible-output", "visible-error"]

    interrupt_output = io.StringIO()
    timer = threading.Timer(0.5, __import__("_thread").interrupt_main)
    timer.start()
    started = time.monotonic()
    try:
        with redirect_stdout(interrupt_output):
            with pytest.raises(KeyboardInterrupt):
                namespace["run_streaming"](
                    [
                        sys.executable,
                        "-c",
                        "import os,time; print(os.getpid(), flush=True); time.sleep(30)",
                    ],
                    dict(os.environ),
                )
    finally:
        timer.cancel()
    assert time.monotonic() - started < 10
    child_pid = int(interrupt_output.getvalue().splitlines()[0])
    for _attempt in range(20):
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail(f"interrupted child still exists: {child_pid}")


def test_notebook_completion_failure_stops_before_compact_export(
    tmp_path: Path,
) -> None:
    notebook = json.loads(
        (ROOT / "notebooks/04_kaggle_qlora_resume_590.ipynb").read_text(
            encoding="utf-8"
        )
    )
    source = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        and "NATIVE_OUTPUT" in "".join(cell["source"])
        and "compact_tmp =" in "".join(cell["source"])
    )
    calls = []
    native_output = tmp_path / "native.zip"
    compact_output = tmp_path / "compact.zip"

    def run_streaming(command, _env):
        calls.append(command)
        if "--export-recovery" in command:
            native_output.write_bytes(b"native recovery")
            return 0
        if "--verify-complete" in command:
            raise RuntimeError("tampered completion metadata")
        raise AssertionError(command)

    namespace = {
        "run_streaming": run_streaming,
        "sys": sys,
        "LAUNCHER": Path("launcher.py"),
        "RECOVERY_SOURCE": tmp_path / "recovery.zip",
        "RECOVERY_HASH_ARGS": [],
        "WORK_ROOT": tmp_path / "working",
        "RUN_NAME": MAIN_RUN_NAME,
        "NATIVE_OUTPUT": native_output,
        "COMPACT_OUTPUT": compact_output,
        "CHILD_ENV": {},
    }
    with pytest.raises(RuntimeError, match="tampered completion"):
        exec(compile(source, "notebook-export", "exec"), namespace)
    assert native_output.is_file()
    assert not compact_output.exists()
    assert calls[-1][-1] == "--verify-complete"


def test_completed_verifier_rejects_missing_or_tampered_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive, _source, _pilot = build_native_fixture(tmp_path, monkeypatch)
    working = tmp_path / "verification-working"
    staged = kaggle_launcher.prepare_working_run(
        recovery_source=archive,
        working_root=working,
    )
    run_dir = Path(staged["run_dir"])
    retarget_checkpoint(
        run_dir / "checkpoints/checkpoint-590",
        run_dir / "checkpoints/checkpoint-625",
        625,
    )
    code_dir = working / "runner_bundle" / kaggle_common.EXPECTED_INPUT_SHA256[:12]
    kaggle_common.safe_extract_zip(BUNDLE_ZIP, code_dir)
    with pytest.raises(FileNotFoundError):
        kaggle_launcher.verify_completed_working_run(working_root=working)
    write_json(
        run_dir / "MAIN_COMPLETE.json",
        {
            "status": "tampered",
            "fingerprint": staged["run_fingerprint"],
            "files": {},
        },
    )
    with pytest.raises(Exception, match="not complete"):
        kaggle_launcher.verify_completed_working_run(working_root=working)


def test_notebook_locates_unpacked_kaggle_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    notebook = json.loads(
        (ROOT / "notebooks/04_kaggle_qlora_resume_590.ipynb").read_text(
            encoding="utf-8"
        )
    )
    source = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        and 'INPUT_ROOT = Path("/kaggle/input")' in "".join(cell["source"])
    )
    input_root = tmp_path / "input"
    support_source = input_root / "support-dataset"
    kaggle_common.safe_extract_zip(
        ROOT / "output/kaggle-resume-590/triviaqa-kaggle-support-590.zip",
        support_source,
    )
    recovery_archive, _source, _pilot = build_native_fixture(tmp_path, monkeypatch)
    recovery_source = input_root / "recovery-dataset"
    kaggle_common.safe_extract_zip(recovery_archive, recovery_source)
    namespace = {
        "Path": Path,
        "SUPPORT_ZIP_NAME": "triviaqa-kaggle-support-590.zip",
        "INITIAL_RECOVERY_ZIP_NAME": "triviaqa-main-590-native-recovery.zip",
        "SAVED_RECOVERY_ZIP_NAME": "triviaqa-main-native-recovery.zip",
    }
    exec(
        compile(
            source.replace('Path("/kaggle/input")', f"Path({str(input_root)!r})"),
            "notebook-inputs",
            "exec",
        ),
        namespace,
    )
    assert namespace["SUPPORT_SOURCE"] == support_source.resolve()
    assert namespace["RECOVERY_SOURCE"] == recovery_source.resolve()
    assert namespace["SUPPORT_SOURCE"].is_dir()
    assert namespace["RECOVERY_SOURCE"].is_dir()


def test_kaggle_notebook_is_clean_and_has_expected_pipeline() -> None:
    path = ROOT / "notebooks/04_kaggle_qlora_resume_590.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    # Local ZIP filenames are not Kaggle cloud data-source identifiers.
    assert not notebook.get("metadata", {}).get("kaggle", {}).get("dataSources")
    ids = [cell.get("id") for cell in notebook["cells"]]
    assert all(ids) and len(ids) == len(set(ids))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
            ast.parse("".join(cell["source"]))
    source = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    for marker in (
        'CUDA_VISIBLE_DEVICES"] = "0"',
        "triviaqa-kaggle-support-590.zip",
        "triviaqa-main-590-native-recovery.zip",
        "EXPECTED_RECOVERY_ZIP_SHA256",
        "EXPECTED_SUPPORT_FILE_SHA256",
        "--recovery-source",
        "--recovery-sha256",
        "--validate-only",
        "--export-recovery",
        "--verify-complete",
        "start_new_session=True",
        "2,862",
    ):
        assert marker in source
    assert "HF_TOKEN=" not in source
    verify_position = source.index('"--verify-complete"')
    compact_position = source.index("compact_tmp = COMPACT_OUTPUT")
    assert verify_position < compact_position
    assert '"complete": (run_dir / "MAIN_COMPLETE.json").is_file()' not in source
    assert (ROOT / "docs/experiments/03-main-5000/KAGGLE_RESUME_590.md").is_file()
