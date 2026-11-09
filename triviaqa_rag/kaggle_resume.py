"""Standalone validation helpers for the Kaggle main-run continuation."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path, PurePosixPath


EXPECTED_INPUT_BYTES = 17_623_782
EXPECTED_INPUT_SHA256 = (
    "aa968a7adabe9f60e0d26aa14a92e096eabc23a4001536bdade2351ca6d1716b"
)
EXPECTED_RUN_FINGERPRINT = (
    "d4340ea940683dcde8a39ae7492db3882c451aa6ec7b69f72a40db1c02b676c0"
)
EXPECTED_STEP590_MANIFEST_SHA256 = (
    "16f4b61a17e576a6708bb9852702584645f050027e5db92be1dcb6c87c665874"
)
EXPECTED_STEP590_COMPLETED_AT_UTC = "2026-11-09T11:03:17Z"
EXPECTED_PILOT_FINGERPRINT = (
    "d8da302fe29fee5db17835dc4f68195662ca06960b51f16378e249af015bf17f"
)
EXPECTED_PILOT_CONFIG_SHA256 = (
    "41579ad71d6a8f3e8084ca6147db14ee5294005802b665a33488b44dfe98d33b"
)
EXPECTED_PILOT_MODEL_SHA256 = (
    "a78ea5a8eb1d67ca29df65fae0c41910c97e26212e45b79b72a5466ef7e4b503"
)
EXPECTED_LORA_TARGETS = {
    "down_proj",
    "gate_proj",
    "k_proj",
    "o_proj",
    "q_proj",
    "up_proj",
    "v_proj",
}
REQUIRED_CHECKPOINT_BINARIES = {
    "adapter_model.safetensors",
    "optimizer.pt",
    "rng_state.pth",
    "scaler.pt",
    "scheduler.pt",
    "training_args.bin",
}
REQUIRED_CHECKPOINT_JSON = {
    "adapter_config.json",
    "amp_progress.json",
    "trainer_state.json",
}


class KaggleResumeError(RuntimeError):
    """Raised when native recovery or Kaggle workspace validation fails."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise KaggleResumeError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def valid_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"{path}: expected JSON object")
    return value


def safe_extract_zip(
    archive_path: Path,
    destination: Path,
    *,
    max_uncompressed_bytes: int = 20 * 1024**3,
) -> None:
    require(not destination.exists(), f"destination already exists: {destination}")
    destination.mkdir(parents=True)
    seen = set()
    total = 0
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            name = member.filename
            path = PurePosixPath(name)
            require(
                not path.is_absolute()
                and ".." not in path.parts
                and "\\" not in name
                and name not in seen,
                f"unsafe or duplicate ZIP member: {name}",
            )
            seen.add(name)
            if member.is_dir():
                continue
            mode = member.external_attr >> 16
            require(
                mode & 0o170000 != 0o120000,
                f"ZIP symlink is not allowed: {name}",
            )
            total += member.file_size
            require(total <= max_uncompressed_bytes, "ZIP exceeds size limit")
            target = (destination / Path(*path.parts)).resolve()
            require(
                target.is_relative_to(destination.resolve()),
                f"ZIP member escapes destination: {name}",
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)


def verify_recovery_manifest(root: Path) -> dict:
    reject_symlinks(root)
    manifest = load_json(root / "manifest.json")
    require(
        manifest.get("schema_version") == 1,
        "native recovery schema mismatch",
    )
    require(
        manifest.get("kind") == "triviaqa-kaggle-native-recovery",
        "native recovery kind mismatch",
    )
    files = manifest.get("files")
    require(isinstance(files, dict) and files, "native recovery has no inventory")
    for relative, expected in files.items():
        require(isinstance(relative, str), "native recovery path is not text")
        path = PurePosixPath(relative)
        require(
            not path.is_absolute() and ".." not in path.parts and "\\" not in relative,
            f"unsafe native recovery path: {relative}",
        )
        item = root / Path(*path.parts)
        require(item.is_file(), f"native recovery file missing: {relative}")
        require(valid_sha256(expected), f"native recovery hash malformed: {relative}")
        require(
            sha256_file(item) == expected,
            f"native recovery hash mismatch: {relative}",
        )
    actual = {
        item.relative_to(root).as_posix()
        for item in root.rglob("*")
        if item.is_file() and item != root / "manifest.json"
    }
    require(actual == set(files), "native recovery manifest coverage mismatch")
    return manifest


def reject_symlinks(root: Path) -> None:
    for item in root.rglob("*"):
        require(not item.is_symlink(), f"symlink is not allowed: {item}")


def verify_bundle_tree(bundle_dir: Path) -> dict:
    """Verify the immutable main bundle before importing any bundled code."""
    for cache_dir in bundle_dir.rglob("__pycache__"):
        require(not cache_dir.is_symlink(), f"symlink is not allowed: {cache_dir}")
        shutil.rmtree(cache_dir)
    manifest_path = bundle_dir / "manifest.json"
    require(manifest_path.is_file(), f"bundle manifest missing: {manifest_path}")
    manifest = load_json(manifest_path)
    require(manifest.get("schema_version") == 1, "bundle schema mismatch")
    files = manifest.get("files")
    require(isinstance(files, dict) and files, "bundle has no file inventory")
    for relative, expected in files.items():
        require(isinstance(relative, str), "bundle path is not text")
        path = PurePosixPath(relative)
        require(
            not path.is_absolute()
            and ".." not in path.parts
            and "\\" not in relative,
            f"unsafe bundle path: {relative}",
        )
        item = bundle_dir / Path(*path.parts)
        require(item.is_file(), f"bundle file missing: {relative}")
        require(valid_sha256(expected), f"bundle hash malformed: {relative}")
        require(sha256_file(item) == expected, f"bundle hash mismatch: {relative}")
    reject_symlinks(bundle_dir)
    actual = {
        item.relative_to(bundle_dir).as_posix()
        for item in bundle_dir.rglob("*")
        if item.is_file()
    }
    require(
        actual == {*files, "manifest.json"},
        "bundle manifest coverage mismatch",
    )
    return manifest


def verify_adapter(adapter_dir: Path, *, expected_config: str, expected_model: str) -> dict:
    config_path = adapter_dir / "adapter_config.json"
    model_path = adapter_dir / "adapter_model.safetensors"
    require(config_path.is_file(), f"adapter config missing: {config_path}")
    require(model_path.is_file(), f"adapter model missing: {model_path}")
    require(sha256_file(config_path) == expected_config, "adapter config hash mismatch")
    require(sha256_file(model_path) == expected_model, "adapter model hash mismatch")
    config = load_json(config_path)
    require(
        config.get("base_model_name_or_path") == "Qwen/Qwen3-4B-Instruct-2507",
        "adapter base model mismatch",
    )
    require(config.get("peft_type") == "LORA", "adapter type mismatch")
    require(config.get("peft_version") == "0.20.0", "adapter PEFT version mismatch")
    require(config.get("task_type") == "CAUSAL_LM", "adapter task type mismatch")
    require(config.get("bias") == "none", "adapter bias setting mismatch")
    require(config.get("r") == 16, "adapter LoRA rank mismatch")
    require(config.get("lora_alpha") == 32, "adapter LoRA alpha mismatch")
    require(config.get("lora_dropout") == 0.05, "adapter LoRA dropout mismatch")
    require(
        set(config.get("target_modules") or []) == EXPECTED_LORA_TARGETS,
        "adapter target modules mismatch",
    )
    return config


def validate_native_recovery(root: Path) -> dict:
    manifest = verify_recovery_manifest(root)
    run_name = manifest.get("run_name")
    run_fingerprint = manifest.get("run_fingerprint")
    checkpoint_step = manifest.get("checkpoint_step")
    require(run_name == "qwen3-4b-instruct-2507-nf4-fp16-main-5k-balanced-evidence-v1", "run name mismatch")
    require(run_fingerprint == EXPECTED_RUN_FINGERPRINT, "run fingerprint mismatch")
    require(type(checkpoint_step) is int and checkpoint_step >= 590, "continuation checkpoint must be >=590")
    recovery_manifest_sha = manifest.get("checkpoint_manifest_sha256")
    require(
        valid_sha256(recovery_manifest_sha),
        "native recovery checkpoint manifest field is malformed",
    )
    if checkpoint_step == 590:
        require(
            recovery_manifest_sha == EXPECTED_STEP590_MANIFEST_SHA256,
            "native recovery checkpoint-590 anchor mismatch",
        )
    run_dir = root / "run" / run_name
    checkpoint = run_dir / "checkpoints" / f"checkpoint-{checkpoint_step}"
    require(run_dir.is_dir(), "recovery run directory missing")
    require(checkpoint.is_dir(), "recovery checkpoint missing")
    require(
        (run_dir / "input/triviaqa_colab_main_bundle.zip").is_file(),
        "recovery lacks original input ZIP",
    )
    require(
        (run_dir / "input/triviaqa_colab_main_bundle.zip").stat().st_size
        == EXPECTED_INPUT_BYTES
        and sha256_file(run_dir / "input/triviaqa_colab_main_bundle.zip")
        == EXPECTED_INPUT_SHA256,
        "recovery input ZIP hash mismatch",
    )

    config = load_json(run_dir / "run_config.json")
    require(
        config.get("run_name") == run_name
        and config.get("profile") == "main_5k"
        and config.get("fingerprint") == run_fingerprint,
        "recovery run config identity mismatch",
    )
    require(
        config.get("fingerprint_inputs", {}).get("bundle_sha256")
        == EXPECTED_INPUT_SHA256,
        "recovery config input ZIP mismatch",
    )

    marker = load_json(checkpoint / "COMPLETE.json")
    checkpoint_manifest = load_json(checkpoint / "checkpoint_manifest.json")
    trainer_state = load_json(checkpoint / "trainer_state.json")
    progress = load_json(checkpoint / "amp_progress.json")
    require(
        marker.get("fingerprint") == run_fingerprint
        and checkpoint_manifest.get("fingerprint") == run_fingerprint,
        "checkpoint fingerprint mismatch",
    )
    require(
        type(marker.get("step")) is int
        and type(checkpoint_manifest.get("step")) is int
        and type(trainer_state.get("global_step")) is int
        and marker["step"] == checkpoint_manifest["step"]
        == trainer_state["global_step"] == checkpoint_step,
        "checkpoint step fields mismatch",
    )
    require(
        marker.get("manifest_sha256")
        == sha256_file(checkpoint / "checkpoint_manifest.json"),
        "checkpoint marker manifest hash mismatch",
    )
    require(
        marker["manifest_sha256"] == recovery_manifest_sha,
        "recovery manifest checkpoint anchor mismatch",
    )
    if checkpoint_step == 590:
        require(
            marker["manifest_sha256"] == EXPECTED_STEP590_MANIFEST_SHA256,
            "checkpoint-590 manifest anchor mismatch",
        )
        require(
            marker.get("completed_at_utc") == EXPECTED_STEP590_COMPLETED_AT_UTC
            and checkpoint_manifest.get("completed_at_utc")
            == EXPECTED_STEP590_COMPLETED_AT_UTC,
            "checkpoint-590 completion-time anchor mismatch",
        )
    hashes = checkpoint_manifest.get("files")
    require(isinstance(hashes, dict), "checkpoint manifest inventory missing")
    require(
        REQUIRED_CHECKPOINT_BINARIES | REQUIRED_CHECKPOINT_JSON <= set(hashes),
        "checkpoint native-state inventory incomplete",
    )
    for relative, expected in hashes.items():
        item = checkpoint / PurePosixPath(relative)
        require(item.is_file(), f"checkpoint native-state file missing: {relative}")
        require(valid_sha256(expected), f"checkpoint hash malformed: {relative}")
        require(
            sha256_file(item) == expected,
            f"checkpoint native-state hash mismatch: {relative}",
        )
    successful = progress.get("successful_updates")
    skipped = progress.get("skipped_updates")
    saved_steps = progress.get("saved_steps")
    require(
        type(successful) is int
        and type(skipped) is int
        and successful >= 1
        and skipped >= 0
        and successful + skipped == checkpoint_step,
        "checkpoint cumulative progress mismatch",
    )
    require(
        isinstance(saved_steps, list)
        and checkpoint_step in saved_steps
        and all(type(value) is int and value > 0 for value in saved_steps),
        "checkpoint saved-step accounting mismatch",
    )
    verify_adapter(checkpoint, expected_config=hashes["adapter_config.json"], expected_model=hashes["adapter_model.safetensors"])
    pilot = root / "pilot" / "adapter"
    verify_adapter(
        pilot,
        expected_config=EXPECTED_PILOT_CONFIG_SHA256,
        expected_model=EXPECTED_PILOT_MODEL_SHA256,
    )
    source_summary_path = root / "source_summary.json"
    require(source_summary_path.is_file(), "native recovery provenance is missing")
    source_summary = load_json(source_summary_path)
    source_runtime = source_summary.get("original_colab_environment")
    require(
        isinstance(source_runtime, dict)
        and isinstance(source_runtime.get("gpu"), str)
        and isinstance(source_runtime.get("torch"), str)
        and isinstance(source_runtime.get("cuda"), str),
        "native recovery original runtime provenance is incomplete",
    )
    return {
        "run_name": run_name,
        "run_fingerprint": run_fingerprint,
        "checkpoint_step": checkpoint_step,
        "checkpoint_path": str(checkpoint),
        "successful_updates": successful,
        "skipped_updates": skipped,
        "checkpoint_manifest_sha256": marker["manifest_sha256"],
        "input_bundle_sha256": EXPECTED_INPUT_SHA256,
        "pilot_adapter_config_sha256": EXPECTED_PILOT_CONFIG_SHA256,
        "pilot_adapter_model_sha256": EXPECTED_PILOT_MODEL_SHA256,
        "source_summary": source_summary,
    }


def verify_persistent_workdir(
    run_dir: Path,
    *,
    working_root: Path = Path("/kaggle/working"),
    is_mount=os.path.ismount,
) -> Path:
    """Kaggle adapter: ordinary writable containment, not a fake Drive mount."""
    require(not working_root.is_symlink(), f"Kaggle working root is a symlink: {working_root}")
    require(not run_dir.is_symlink(), f"run directory is a symlink: {run_dir}")
    root = working_root.resolve()
    require(root.is_dir(), f"Kaggle working root is missing: {root}")
    resolved = run_dir.expanduser().resolve()
    require(resolved.is_relative_to(root), f"run directory escapes Kaggle working root: {resolved}")
    require(resolved != root, "run directory cannot equal Kaggle working root")
    return resolved


def install_kaggle_storage_adapter(runner_module, working_root: Path) -> None:
    def verify_run_dir(run_dir: Path, **_kwargs) -> Path:
        return verify_persistent_workdir(run_dir, working_root=working_root)

    runner_module.verify_persistent_run_dir = verify_run_dir


def install_kaggle_checkpoint_adapter(runner_module, resume_module) -> None:
    """Keep the shared runner's fresh-run behavior out of the Kaggle path."""
    original_resume_select = resume_module.select_checkpoint

    def select_kaggle_checkpoint(root: Path, *, fingerprint: str, require_scaler: bool):
        selected, rejected = original_resume_select(
            root,
            fingerprint=fingerprint,
            require_scaler=require_scaler,
        )
        require(
            selected is not None and selected["step"] >= 590,
            "Kaggle continuation requires a complete same-run checkpoint >=590",
        )
        return selected, rejected

    resume_module.select_checkpoint = select_kaggle_checkpoint
    runner_module.select_checkpoint = select_kaggle_checkpoint

    original_write_state = runner_module.write_run_state

    def write_kaggle_run_state(run_dir: Path, value: dict) -> None:
        if value.get("attempted_boundaries") == 0:
            selected, _rejected = select_kaggle_checkpoint(
                run_dir / "checkpoints",
                fingerprint=value["run_fingerprint"],
                require_scaler=True,
            )
            value = {**value, "attempted_boundaries": selected["step"]}
        original_write_state(run_dir, value)

    runner_module.write_run_state = write_kaggle_run_state


def install_kaggle_pilot_adapter(
    runner_module,
    pilot_adapter_dir: Path,
) -> dict:
    config = verify_adapter(
        pilot_adapter_dir,
        expected_config=EXPECTED_PILOT_CONFIG_SHA256,
        expected_model=EXPECTED_PILOT_MODEL_SHA256,
    )
    receipt = {
        "run_fingerprint": EXPECTED_PILOT_FINGERPRINT,
        "adapter_config_sha256": EXPECTED_PILOT_CONFIG_SHA256,
        "adapter_model_sha256": EXPECTED_PILOT_MODEL_SHA256,
        "final_checkpoint": (
            "/content/drive/MyDrive/ATNLP/triviaqa-rag/"
            "qwen3-4b-instruct-2507-nf4-fp16-pilot-v1/"
            "checkpoints/checkpoint-125"
        ),
    }

    def verify_pilot(_pilot_run_dir: Path) -> dict:
        require(
            config.get("revision") is None,
            "Kaggle pilot adapter unexpectedly records a revision",
        )
        return receipt

    runner_module.verify_pilot_adapter = verify_pilot
    return receipt


def stage_tree(source: Path, destination: Path) -> None:
    require(not destination.exists(), f"destination already exists: {destination}")
    temporary = destination.with_name(destination.name + ".tmp")
    require(not temporary.exists(), f"temporary destination already exists: {temporary}")
    shutil.copytree(source, temporary)
    os.replace(temporary, destination)


def copy_run_for_recovery(
    *,
    source_run_dir: Path,
    destination_run_dir: Path,
    checkpoint: Path,
    bundle_zip: Path,
    retained_checkpoints: list[Path] | None = None,
) -> None:
    """Copy mutable run evidence plus the selected or explicitly retained checkpoints."""
    destination_run_dir.mkdir(parents=True)
    for source in sorted(source_run_dir.rglob("*")):
        if source.is_symlink():
            raise KaggleResumeError(f"source run contains a symlink: {source}")
        relative = source.relative_to(source_run_dir)
        if not source.is_file():
            continue
        if relative.parts[0] in {"checkpoints", "input", "rejected_checkpoints"}:
            continue
        if any(part in {"__pycache__", ".ipynb_checkpoints"} for part in relative.parts):
            continue
        destination = destination_run_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    input_destination = destination_run_dir / "input/triviaqa_colab_main_bundle.zip"
    input_destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bundle_zip, input_destination)
    checkpoints = retained_checkpoints or [checkpoint]
    checkpoint_root = (source_run_dir / "checkpoints").resolve()
    seen = set()
    for item in checkpoints:
        resolved = item.resolve()
        require(
            resolved.parent == checkpoint_root and resolved.is_dir(),
            f"retained checkpoint is outside the source run: {item}",
        )
        require(resolved not in seen, f"duplicate retained checkpoint: {item}")
        seen.add(resolved)
        shutil.copytree(
            resolved,
            destination_run_dir / "checkpoints" / resolved.name,
        )
