#!/usr/bin/env python3
"""Run the bounded Qwen3 QLoRA experiment with native Trainer checkpoints."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
for import_root in (SCRIPT_DIR, SCRIPT_DIR.parent):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

try:
    from colab_finetuning import (
        CheckpointMismatch,
        PACKAGE_PINS,
        atomic_write_json,
        build_answer_only_tokenization,
        checkpoint_fingerprint,
        clean_prediction,
        make_padded_batch,
        read_jsonl,
        require_checkpoint_compatible,
        sha256_file,
        stable_hash,
        verify_manifest_files,
    )
except ImportError:
    from triviaqa_rag.colab_finetuning import (
        CheckpointMismatch,
        PACKAGE_PINS,
        atomic_write_json,
        build_answer_only_tokenization,
        checkpoint_fingerprint,
        clean_prediction,
        make_padded_batch,
        read_jsonl,
        require_checkpoint_compatible,
        sha256_file,
        stable_hash,
        verify_manifest_files,
    )


MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
SEED = 42
SEQUENCE_BUDGET = 1_536
MAX_NEW_TOKENS = 24
LEARNING_RATE = 2e-4
LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
AMP_INITIAL_SCALE = 1024.0
CHECKPOINT_MANIFEST = "checkpoint_manifest.json"
CHECKPOINT_COMPLETE = "COMPLETE.json"
REQUIRED_CHECKPOINT_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "trainer_state.json",
    "training_args.bin",
    "amp_progress.json",
)
COMPLETED_RUN_FILES = (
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
)


PROFILES = {
    "smoke": {
        "run_name": "qwen3-4b-instruct-2507-nf4-fp16-smoke-v1",
        "gradient_accumulation": 1,
        "train_examples": 2,
        "eval_questions": 5,
        "save_every": 1,
        "minimum_successful_updates": 2,
    },
    "pilot": {
        "run_name": "qwen3-4b-instruct-2507-nf4-fp16-pilot-v1",
        "gradient_accumulation": 8,
        "train_examples": 1_000,
        "eval_questions": 100,
        "save_every": 5,
        "minimum_successful_updates": 1,
    },
}


class RunConfigMismatch(RuntimeError):
    """Raised before a run is changed when its persisted config differs."""


class CheckpointFormatError(RuntimeError):
    """Raised when a checkpoint cannot be verified or safely resumed."""


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl_repair_tail(path: Path) -> list[dict]:
    """Drop only an unterminated final write; reject malformed complete lines."""
    if not path.exists() or path.stat().st_size == 0:
        return []
    original = path.read_bytes()
    complete = original if original.endswith(b"\n") else original[: original.rfind(b"\n") + 1]
    rows = []
    for number, line in enumerate(complete.decode("utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CheckpointFormatError(
                f"{path}: malformed physical JSONL line {number}"
            ) from exc
        if not isinstance(row, dict):
            raise CheckpointFormatError(f"{path}: line {number} is not an object")
        rows.append(row)
    if complete != original:
        with path.open("wb") as handle:
            handle.write(complete)
            handle.flush()
            os.fsync(handle.fileno())
    return rows


def verify_persistent_run_dir(
    run_dir: Path,
    *,
    mount_root: Path = Path("/content/drive"),
    is_mount=os.path.ismount,
) -> Path:
    personal = (mount_root / "MyDrive").resolve()
    resolved = run_dir.expanduser().resolve()
    if not is_mount(str(mount_root)):
        raise RunConfigMismatch(f"Drive is not mounted at {mount_root}")
    if not personal.is_dir():
        raise RunConfigMismatch(f"mounted personal Drive is missing: {personal}")
    if not resolved.is_relative_to(personal):
        raise RunConfigMismatch(f"run directory is outside mounted MyDrive: {resolved}")
    return resolved


def copy_file_atomic(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.copy2(source, temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, destination)


def checkpoint_step(path: Path) -> int:
    prefix = "checkpoint-"
    if not path.name.startswith(prefix):
        raise CheckpointFormatError(f"invalid checkpoint name: {path.name}")
    return int(path.name[len(prefix) :])


def valid_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def collect_package_versions() -> dict[str, str]:
    versions = {}
    for name, expected in PACKAGE_PINS.items():
        try:
            observed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError(f"required training package is missing: {name}") from exc
        if observed != expected:
            raise RuntimeError(f"{name} is {observed}; expected {expected}")
        versions[name] = observed
    return versions


def profile_settings(profile: str, train_count: int) -> dict[str, int | str]:
    if profile not in PROFILES:
        raise ValueError(f"unknown profile: {profile}")
    settings = dict(PROFILES[profile])
    selected = min(int(settings["train_examples"]), train_count)
    accumulation = int(settings["gradient_accumulation"])
    settings.update(
        {
            "profile": profile,
            "selected_train_examples": selected,
            "gradient_accumulation": accumulation,
            "max_steps": math.ceil(selected / accumulation),
            "microbatch_size": 1,
            "sequence_budget": SEQUENCE_BUDGET,
            "learning_rate": LEARNING_RATE,
            "lora_rank": LORA_RANK,
            "lora_alpha": LORA_ALPHA,
            "lora_dropout": LORA_DROPOUT,
            "optimizer": "adamw_torch",
            "scheduler": "constant",
            "fp16": True,
            "quantization": "nf4_double_quant",
            "greedy_decoding": True,
            "max_new_tokens": MAX_NEW_TOKENS,
            "save_only_model": False,
            "ignore_data_skip": False,
            "native_save_total_limit": None,
        }
    )
    return settings


def make_run_inputs(
    *,
    run_name: str,
    profile: str,
    arm: str,
    bundle_sha256: str,
    protocol_sha256: str,
    train_ids: list[str],
    prompt_ids: list[str],
    model_revision: str,
    model_config_sha256: str,
    package_versions: dict[str, str],
    train_count: int,
) -> dict:
    settings = profile_settings(profile, train_count)
    return {
        "schema_version": 1,
        "run_name": run_name,
        "model_id": MODEL_ID,
        "model_revision": model_revision,
        "model_config_sha256": model_config_sha256,
        "bundle_sha256": bundle_sha256,
        "protocol_sha256": protocol_sha256,
        "train_ids_sha256": stable_hash(train_ids),
        "prompt_set_sha256": stable_hash(prompt_ids),
        "package_versions": package_versions,
        "arm": arm,
        "seed": SEED,
        "settings": settings,
    }


def prepare_run_config(run_dir: Path, inputs: dict) -> tuple[dict, str]:
    fingerprint = checkpoint_fingerprint(inputs)
    current = {
        "schema_version": 1,
        "run_name": inputs["run_name"],
        "profile": inputs["settings"]["profile"],
        "fingerprint": fingerprint,
        "fingerprint_inputs": inputs,
        "created_at_utc": utc_now(),
    }
    path = run_dir / "run_config.json"
    if is_complete_run(run_dir):
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored.get("fingerprint") != fingerprint:
            raise RunConfigMismatch(
                "completed run config does not match the current bundle or settings"
            )
        return stored, fingerprint
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored.get("run_name") != inputs["run_name"]:
            raise RunConfigMismatch("run name differs from the persisted run config")
        if stored.get("fingerprint") != fingerprint:
            raise RunConfigMismatch(
                "bundle, model, data, supervision, LoRA, or training/evaluation "
                "settings differ from the persisted run config"
            )
        return stored, fingerprint
    if run_dir.exists() and any(run_dir.iterdir()):
        raise RunConfigMismatch(
            f"{run_dir} contains data but no compatible native Trainer run config"
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, current)
    return current, fingerprint


def write_run_state(run_dir: Path, value: dict) -> None:
    atomic_write_json(
        run_dir / "run_state.json",
        {**value, "updated_at_utc": utc_now()},
    )


def is_complete_run(run_dir: Path) -> bool:
    return (run_dir / "RUN_COMPLETE.json").is_file()


def verify_complete_run(run_dir: Path, fingerprint: str) -> dict:
    path = run_dir / "RUN_COMPLETE.json"
    marker = json.loads(path.read_text(encoding="utf-8"))
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    if config.get("fingerprint") != fingerprint or marker.get("fingerprint") != fingerprint:
        raise RunConfigMismatch("completed run marker belongs to another config")
    if marker.get("status") != "complete":
        raise CheckpointFormatError("completed run marker has the wrong status")
    hashes = marker.get("files")
    if not isinstance(hashes, dict) or not hashes:
        raise CheckpointFormatError("completed run marker has no artifact inventory")
    missing_inventory = [relative for relative in COMPLETED_RUN_FILES if relative not in hashes]
    if missing_inventory:
        raise CheckpointFormatError(
            f"completed run inventory is incomplete: {missing_inventory}"
        )
    for relative, expected in hashes.items():
        if not isinstance(relative, str):
            raise CheckpointFormatError("completed run inventory key is not text")
        item = (run_dir / relative).resolve()
        if not item.is_relative_to(run_dir.resolve()) or not item.is_file():
            raise CheckpointFormatError(f"completed run artifact is missing: {relative}")
        if not valid_sha256(expected):
            raise CheckpointFormatError(f"completed run hash is malformed: {relative}")
        if sha256_file(item) != expected:
            raise CheckpointFormatError(f"completed run artifact changed: {relative}")
    comparison = json.loads((run_dir / "comparison.json").read_text(encoding="utf-8"))
    adapter = json.loads((run_dir / "adapter_manifest.json").read_text(encoding="utf-8"))
    training = json.loads((run_dir / "metrics/training.json").read_text(encoding="utf-8"))
    if comparison.get("status") != "complete":
        raise CheckpointFormatError("completed comparison does not have complete status")
    if comparison.get("run_fingerprint") != fingerprint:
        raise CheckpointFormatError("comparison fingerprint does not match the run")
    if adapter.get("fingerprint") != fingerprint:
        raise CheckpointFormatError("adapter manifest fingerprint does not match the run")
    if training.get("run_fingerprint") != fingerprint:
        raise CheckpointFormatError("training metrics fingerprint does not match the run")
    return marker


def write_complete_run(run_dir: Path, fingerprint: str) -> dict:
    marker = {
        "status": "complete",
        "fingerprint": fingerprint,
        "completed_at_utc": utc_now(),
        "files": {
            relative: sha256_file(run_dir / relative)
            for relative in COMPLETED_RUN_FILES
        },
    }
    atomic_write_json(run_dir / "RUN_COMPLETE.json", marker)
    return marker


def _checkpoint_files(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and path.name not in {CHECKPOINT_MANIFEST, CHECKPOINT_COMPLETE}
    }


def verify_checkpoint(
    path: Path,
    *,
    fingerprint: str,
    require_scaler: bool,
) -> dict:
    marker_path = path / CHECKPOINT_COMPLETE
    manifest_path = path / CHECKPOINT_MANIFEST
    if not marker_path.is_file():
        raise CheckpointFormatError(f"checkpoint has no completion marker: {path}")
    if not manifest_path.is_file():
        raise CheckpointFormatError(f"checkpoint has no hash manifest: {path}")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        marker.get("fingerprint") != fingerprint
        or manifest.get("fingerprint") != fingerprint
    ):
        raise CheckpointMismatch(
            f"checkpoint fingerprint mismatch: {path.name}"
        )
    if (
        not valid_sha256(marker.get("manifest_sha256"))
        or marker.get("manifest_sha256") != sha256_file(manifest_path)
    ):
        raise CheckpointFormatError(f"checkpoint manifest changed: {path.name}")
    step = checkpoint_step(path)
    if (
        type(marker.get("step")) is not int
        or type(manifest.get("step")) is not int
        or marker.get("step") != step
        or manifest.get("step") != step
    ):
        raise CheckpointFormatError(f"checkpoint step mismatch: {path.name}")
    required = list(REQUIRED_CHECKPOINT_FILES)
    if require_scaler:
        required.append("scaler.pt")
    missing = [relative for relative in required if not (path / relative).is_file()]
    if missing:
        raise CheckpointFormatError(
            f"{path.name} lacks required native state: {missing}"
        )
    hashes = manifest.get("files")
    if not isinstance(hashes, dict) or not hashes:
        raise CheckpointFormatError(f"{path.name} manifest has no file inventory")
    missing_inventory = [relative for relative in required if relative not in hashes]
    if missing_inventory:
        raise CheckpointFormatError(
            f"{path.name} manifest omits required files: {missing_inventory}"
        )
    for relative, expected in hashes.items():
        if not isinstance(relative, str):
            raise CheckpointFormatError(f"{path.name} inventory key is not text")
        item = (path / relative).resolve()
        if not item.is_relative_to(path.resolve()) or not item.is_file():
            raise CheckpointFormatError(
                f"{path.name} has missing or unsafe file: {relative}"
            )
        if not valid_sha256(expected):
            raise CheckpointFormatError(
                f"{path.name} has malformed hash: {relative}"
            )
        if sha256_file(item) != expected:
            raise CheckpointFormatError(
                f"{path.name} file hash mismatch: {relative}"
            )
    state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
    if type(state.get("global_step")) is not int or state.get("global_step") != step:
        raise CheckpointFormatError(f"{path.name} trainer state step mismatch")
    progress = json.loads((path / "amp_progress.json").read_text(encoding="utf-8"))
    successful = progress.get("successful_updates")
    skipped = progress.get("skipped_updates")
    saved_steps = progress.get("saved_steps")
    if (
        type(successful) is not int
        or type(skipped) is not int
        or successful < 0
        or skipped < 0
        or successful + skipped != step
    ):
        raise CheckpointFormatError(f"{path.name} has invalid AMP progress")
    if (
        not isinstance(saved_steps, list)
        or step not in saved_steps
        or any(type(value) is not int or value < 1 for value in saved_steps)
    ):
        raise CheckpointFormatError(f"{path.name} has invalid saved-step progress")
    return {**manifest, "path": str(path), "progress": progress}


def complete_checkpoint(
    path: Path,
    *,
    fingerprint: str,
    progress: dict,
    require_scaler: bool,
) -> dict:
    required = list(REQUIRED_CHECKPOINT_FILES[:-1])
    if require_scaler:
        required.append("scaler.pt")
    missing = [relative for relative in required if not (path / relative).is_file()]
    if missing:
        raise CheckpointFormatError(
            f"{path.name} native save lacks required state: {missing}"
        )
    atomic_write_json(path / "amp_progress.json", progress)
    files = _checkpoint_files(path)
    manifest = {
        "step": checkpoint_step(path),
        "fingerprint": fingerprint,
        "files": files,
        "completed_at_utc": utc_now(),
    }
    atomic_write_json(path / CHECKPOINT_MANIFEST, manifest)
    marker = {
        "step": manifest["step"],
        "fingerprint": fingerprint,
        "manifest_sha256": sha256_file(path / CHECKPOINT_MANIFEST),
        "completed_at_utc": utc_now(),
    }
    atomic_write_json(path / CHECKPOINT_COMPLETE, marker)
    verified = verify_checkpoint(
        path,
        fingerprint=fingerprint,
        require_scaler=require_scaler,
    )
    prune_completed_checkpoints(path.parent, fingerprint, require_scaler, keep=2)
    return verified


def select_checkpoint(
    root: Path,
    *,
    fingerprint: str,
    require_scaler: bool,
) -> tuple[dict | None, list[tuple[Path, str]]]:
    if not root.exists():
        return None, []
    candidates = []
    rejected = []
    plausible = [
        item for item in root.iterdir()
        if item.is_dir() and item.name.startswith("checkpoint-")
    ]
    plausible.sort(
        key=lambda item: (
            int(item.name.split("-")[-1])
            if item.name.split("-")[-1].isdigit()
            else -1
        )
    )
    for path in plausible:
        try:
            candidates.append(
                verify_checkpoint(
                    path,
                    fingerprint=fingerprint,
                    require_scaler=require_scaler,
                )
            )
        except CheckpointMismatch:
            raise
        except (CheckpointFormatError, ValueError, OSError, json.JSONDecodeError) as exc:
            rejected.append((path, str(exc)))
    if not candidates:
        return None, rejected
    return max(candidates, key=lambda item: item["step"]), rejected


def checkpoint_diagnostics(
    selected: dict | None,
    rejected: list[tuple[Path, str]],
    action: str,
) -> dict:
    return {
        "action": action,
        "selected_step": selected["step"] if selected else None,
        "selected_path": selected["path"] if selected else None,
        "rejected": [
            {"path": str(path), "reason": reason}
            for path, reason in rejected
        ],
    }


def checkpointed_stop_receipt(
    run_dir: Path,
    *,
    fingerprint: str,
    profile: str,
    arm: str,
    selected: dict,
    rejected: list[tuple[Path, str]],
) -> dict:
    diagnostics = checkpoint_diagnostics(
        selected,
        rejected,
        "stop_boundary_already_reached",
    )
    atomic_write_json(run_dir / "checkpoint_recovery.json", diagnostics)
    quarantine_rejected(rejected, run_dir / "rejected_checkpoints")
    write_run_state(
        run_dir,
        {
            "status": "checkpointed_stop",
            "run_fingerprint": fingerprint,
            "profile": profile,
            "arm": arm,
        },
    )
    return {
        "status": "stop_boundary_already_reached",
        "run_dir": str(run_dir.resolve()),
        "run_fingerprint": fingerprint,
        "resumed_from": selected["path"],
        "start_step": selected["step"],
        "end_step": selected["step"],
        "successful_updates": selected["progress"]["successful_updates"],
        "skipped_updates": selected["progress"]["skipped_updates"],
        "boundary_already_reached": True,
        "checkpoint_selection": diagnostics,
        "artifact_paths": [selected["path"]],
    }


def verify_completed_run_reentry(
    run_dir: Path,
    fingerprint: str | None = None,
    *,
    require_scaler: bool = True,
) -> dict:
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    observed_fingerprint = fingerprint or config.get("fingerprint")
    if not observed_fingerprint:
        raise RunConfigMismatch("completed run config has no fingerprint")
    marker = verify_complete_run(run_dir, observed_fingerprint)
    selected, rejected = select_checkpoint(
        run_dir / "checkpoints",
        fingerprint=observed_fingerprint,
        require_scaler=require_scaler,
    )
    if selected is None:
        raise CheckpointFormatError("completed run has no verified checkpoint")
    max_steps = config.get("fingerprint_inputs", {}).get("settings", {}).get("max_steps")
    if selected["step"] != max_steps:
        raise CheckpointFormatError("selected checkpoint does not match run max_steps")
    return {
        "status": "already_complete",
        "run_dir": str(run_dir.resolve()),
        "run_fingerprint": observed_fingerprint,
        "resumed_from": selected["path"],
        "start_step": selected["step"],
        "end_step": selected["step"],
        "successful_updates": selected["progress"]["successful_updates"],
        "skipped_updates": selected["progress"]["skipped_updates"],
        "completed_at_utc": marker["completed_at_utc"],
        "checkpoint_selection": checkpoint_diagnostics(
            selected,
            rejected,
            "completed_run",
        ),
        "artifacts_verified": list(COMPLETED_RUN_FILES),
        "comparison": json.loads(
            (run_dir / "comparison.json").read_text(encoding="utf-8")
        ),
    }


def quarantine_rejected(
    rejected: list[tuple[Path, str]],
    destination: Path,
) -> None:
    if not rejected:
        return
    destination.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for path, _reason in rejected:
        if not path.exists():
            continue
        target = destination / f"{path.name}-{stamp}"
        suffix = 1
        while target.exists():
            target = destination / f"{path.name}-{stamp}-{suffix}"
            suffix += 1
        path.rename(target)


def prune_completed_checkpoints(
    root: Path,
    fingerprint: str,
    require_scaler: bool,
    keep: int,
) -> None:
    verified = []
    for path in root.glob("checkpoint-*"):
        if not path.is_dir():
            continue
        try:
            item = verify_checkpoint(
                path,
                fingerprint=fingerprint,
                require_scaler=require_scaler,
            )
        except CheckpointMismatch:
            raise
        except (CheckpointFormatError, ValueError, OSError, json.JSONDecodeError):
            continue
        verified.append((item["step"], path))
    for _step, path in sorted(verified)[:-keep]:
        shutil.rmtree(path)


def append_grad_scaler_handler(arguments: dict, enabled: bool) -> dict:
    if not enabled:
        return arguments
    from accelerate.utils import GradScalerKwargs

    updated = dict(arguments)
    handlers = list(updated.get("kwargs_handlers") or [])
    handlers.append(GradScalerKwargs(init_scale=AMP_INITIAL_SCALE))
    updated["kwargs_handlers"] = handlers
    return updated


def make_checkpoint_callback(
    *,
    fingerprint: str,
    save_every: int,
    stop_after_step: int | None,
    require_scaler: bool,
    initial_progress: dict | None = None,
    run_dir: Path | None = None,
):
    from transformers import TrainerCallback

    class NativeCheckpointCallback(TrainerCallback):
        def __init__(self):
            progress = initial_progress or {}
            self.successful_updates = int(progress.get("successful_updates", 0))
            self.skipped_updates = int(progress.get("skipped_updates", 0))
            self.saved_steps = list(progress.get("saved_steps", []))
            self.initial_attempted = self.successful_updates + self.skipped_updates
            self.started_monotonic = time.monotonic()

        def _progress(self) -> dict:
            return {
                "successful_updates": self.successful_updates,
                "skipped_updates": self.skipped_updates,
                "saved_steps": self.saved_steps,
            }

        def on_step_end(self, args, state, control, **kwargs):
            skipped = bool(getattr(kwargs.get("optimizer"), "step_was_skipped", False))
            if skipped:
                self.skipped_updates += 1
                if run_dir is not None:
                    append_jsonl(
                        run_dir / "amp_events.jsonl",
                        {
                            "event": "amp_update_skipped",
                            "trainer_step": state.global_step,
                            "at_utc": utc_now(),
                        },
                    )
            else:
                self.successful_updates += 1
            if run_dir is not None:
                elapsed = max(time.monotonic() - self.started_monotonic, 1e-9)
                completed_this_session = max(
                    int(state.global_step) - self.initial_attempted,
                    0,
                )
                rate = completed_this_session / elapsed
                remaining = max(int(state.max_steps) - state.global_step, 0)
                atomic_write_json(
                    run_dir / "live_progress.json",
                    {
                        "attempted_boundaries": state.global_step,
                        "successful_updates": self.successful_updates,
                        "skipped_updates": self.skipped_updates,
                        "steps_per_second": rate,
                        "eta_seconds": remaining / rate if rate else None,
                        "updated_at_utc": utc_now(),
                    },
                )
            control.should_save = (
                state.global_step == 1 or state.global_step % save_every == 0
            )
            return control

        def on_save(self, args, state, control, **kwargs):
            path = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            if state.global_step not in self.saved_steps:
                self.saved_steps.append(state.global_step)
            complete_checkpoint(
                path,
                fingerprint=fingerprint,
                progress=self._progress(),
                require_scaler=require_scaler,
            )
            if (
                stop_after_step is not None
                and state.global_step >= stop_after_step
            ):
                control.should_training_stop = True
            return control

    return NativeCheckpointCallback()


def validate_bundle(bundle_dir: Path, bundle_zip: Path) -> dict:
    manifest = verify_manifest_files(bundle_dir)
    protocol = json.loads((bundle_dir / "protocol.json").read_text(encoding="utf-8"))
    if protocol.get("model_id") != MODEL_ID:
        raise RunConfigMismatch("bundle model does not match the runner")
    if protocol.get("model_revision") != MODEL_REVISION:
        raise RunConfigMismatch("bundle model revision does not match the runner")
    for relative in (
        "colab_finetuning.py",
        "colab_qlora_resume.py",
        "colab_checkpoint_smoke.py",
        "train_examples.jsonl",
        "validation_prompts.jsonl",
        "validation_answers.jsonl",
        "scorer/evaluation/triviaqa_evaluation.py",
    ):
        if relative not in manifest["files"]:
            raise RunConfigMismatch(f"bundle lacks required file: {relative}")
    return {
        "manifest": manifest,
        "protocol": protocol,
        "train": read_jsonl(bundle_dir / "train_examples.jsonl"),
        "prompts": read_jsonl(bundle_dir / "validation_prompts.jsonl"),
        "answers": read_jsonl(bundle_dir / "validation_answers.jsonl"),
        "zip_sha256": sha256_file(bundle_zip),
    }


def resolve_model_config():
    from huggingface_hub import HfApi
    from transformers import AutoConfig

    info = HfApi(token=False).model_info(
        MODEL_ID,
        revision=MODEL_REVISION,
        files_metadata=False,
    )
    if info.sha != MODEL_REVISION:
        raise RunConfigMismatch(
            f"model revision resolved to {info.sha}, expected {MODEL_REVISION}"
        )
    config = AutoConfig.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        trust_remote_code=False,
        token=False,
    )
    return config, stable_hash(config.to_dict())


def assert_training_runtime():
    import bitsandbytes as bnb
    import torch
    import transformers

    if transformers.__version__ != PACKAGE_PINS["transformers"]:
        raise RuntimeError("Transformers version changed after setup")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for the QLoRA workflow")
    capability = torch.cuda.get_device_capability(0)
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    if capability < (7, 0) or total_bytes < 12 * 2**30 or free_bytes < 10 * 2**30:
        raise RuntimeError("The CUDA GPU does not meet the T4 memory/capability contract")
    probe = torch.linspace(-1, 1, 128, device="cuda", dtype=torch.float16)
    packed, state = bnb.functional.quantize_4bit(probe, quant_type="nf4")
    restored = bnb.functional.dequantize_4bit(packed, quant_state=state)
    torch.cuda.synchronize()
    if restored.shape != probe.shape or not torch.isfinite(restored).all():
        raise RuntimeError("bitsandbytes NF4 CUDA round trip failed")
    return {
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(capability),
        "total_gib": round(total_bytes / 2**30, 3),
        "free_gib": round(free_bytes / 2**30, 3),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }


def load_quantized_adapter_model(tokenizer):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, set_seed

    set_seed(SEED)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        quantization_config=quantization,
        dtype=torch.float16,
        device_map={"": 0},
        trust_remote_code=False,
        token=False,
        use_safetensors=True,
        low_cpu_mem_usage=True,
    )
    if getattr(model, "is_loaded_in_4bit", False) is not True:
        raise RuntimeError("model did not load through the NF4 path")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=LORA_RANK,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        ),
    )
    trainable = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    if not trainable or any("lora_" not in name for name, _ in trainable):
        raise RuntimeError("LoRA did not freeze the base parameters")
    return model, trainable


def tokenized_features(bundle_data: dict, tokenizer, arm: str, limit: int) -> list[dict]:
    key = "noisy_messages" if arm == "natural_noisy" else "clean_messages"
    features = []
    for example in bundle_data["train"][:limit]:
        encoded = build_answer_only_tokenization(
            tokenizer,
            example[key],
            example["target"],
            max_length=SEQUENCE_BUDGET,
        )
        if len(encoded["input_ids"]) != example[f"{key.split('_')[0]}_input_tokens"]:
            raise RuntimeError(f"training tokenization changed: {example['question_id']}")
        features.append(
            {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
                "labels": encoded["labels"],
            }
        )
    if not features:
        raise RuntimeError("training profile selected no examples")
    return features


def build_trainer(model, tokenizer, features, settings, run_dir, fingerprint, stop_after_step):
    import torch
    from transformers import Trainer, TrainingArguments

    class FrozenRows(torch.utils.data.Dataset):
        def __len__(self):
            return len(features)

        def __getitem__(self, index):
            return features[index]

    def collate(rows):
        batch = make_padded_batch(rows, tokenizer.pad_token_id)
        return {name: torch.tensor(value) for name, value in batch.items()}

    class ScaleAwareTrainer(Trainer):
        def _build_accelerator_args(self, **kwargs):
            return append_grad_scaler_handler(
                super()._build_accelerator_args(**kwargs),
                self.args.fp16,
            )

    selected, rejected = select_checkpoint(
        run_dir / "checkpoints",
        fingerprint=fingerprint,
        require_scaler=True,
    )
    quarantine_rejected(rejected, run_dir / "rejected_checkpoints")
    progress = selected["progress"] if selected else {}
    callback = make_checkpoint_callback(
        fingerprint=fingerprint,
        save_every=int(settings["save_every"]),
        stop_after_step=stop_after_step,
        require_scaler=True,
        initial_progress=progress,
        run_dir=run_dir,
    )
    training_args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        do_train=True,
        max_steps=int(settings["max_steps"]),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=int(settings["gradient_accumulation"]),
        learning_rate=float(settings["learning_rate"]),
        lr_scheduler_type="constant",
        optim="adamw_torch",
        fp16=True,
        bf16=False,
        save_strategy="steps",
        save_steps=1,
        save_only_model=False,
        save_total_limit=None,
        ignore_data_skip=False,
        remove_unused_columns=False,
        logging_steps=1,
        seed=SEED,
        data_seed=SEED,
        report_to="none",
        save_on_each_node=False,
        dataloader_num_workers=0,
        label_names=["labels"],
    )
    trainer = ScaleAwareTrainer(
        model=model,
        args=training_args,
        train_dataset=FrozenRows(),
        data_collator=collate,
        callbacks=[callback],
    )
    resume_from = Path(selected["path"]) if selected else None
    return trainer, resume_from, selected, rejected


def official_score(predictions: dict[str, str], answer_rows: list[dict], scorer_root: Path) -> dict:
    if str(scorer_root) not in sys.path:
        sys.path.insert(0, str(scorer_root))
    from evaluation.triviaqa_evaluation import evaluate_triviaqa

    ground_truth = {row["question_id"]: row["answer_object"] for row in answer_rows}
    return evaluate_triviaqa(
        ground_truth,
        predictions,
        qid_list=[row["question_id"] for row in answer_rows],
        mute=True,
    )


def evaluate_stage(
    *,
    model,
    tokenizer,
    prompts: list[dict],
    answers: list[dict],
    run_dir: Path,
    scorer_root: Path,
    fingerprint: str,
    stage: str,
) -> tuple[list[dict], dict]:
    import torch

    expected_ids = [row["question_id"] for row in prompts]
    prompt_hashes = {row["question_id"]: row["prompt_sha256"] for row in prompts}
    path = run_dir / "predictions" / f"{stage}.jsonl"
    rows = read_jsonl_repair_tail(path)
    completed = {}
    for row in rows:
        qid = row.get("question_id")
        if row.get("run_fingerprint") != fingerprint:
            raise RunConfigMismatch(f"stale {stage} prediction fingerprint")
        if qid not in prompt_hashes or row.get("prompt_sha256") != prompt_hashes[qid]:
            raise RunConfigMismatch(f"stale {stage} prompt hash: {qid}")
        if qid in completed:
            raise CheckpointFormatError(f"duplicate {stage} prediction: {qid}")
        completed[qid] = row
    model.eval()
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    started = time.perf_counter()
    context = model.disable_adapter() if stage == "base" else None
    if context is None:
        from contextlib import nullcontext

        context = nullcontext()
    with context, torch.inference_mode():
        for prompt in prompts:
            qid = prompt["question_id"]
            if qid in completed:
                continue
            rendered = tokenizer.apply_chat_template(
                prompt["messages"],
                tokenize=False,
                add_generation_prompt=True,
            )
            encoded = tokenizer(
                rendered,
                return_tensors="pt",
                add_special_tokens=False,
            )
            if encoded["input_ids"].shape[-1] != prompt["input_tokens"]:
                raise RunConfigMismatch(f"evaluation token count changed: {qid}")
            encoded = {name: value.to("cuda") for name, value in encoded.items()}
            question_started = time.perf_counter()
            generated = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=MAX_NEW_TOKENS,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            input_tokens = int(encoded["input_ids"].shape[-1])
            raw = tokenizer.decode(
                generated[0, input_tokens:],
                skip_special_tokens=True,
            )
            prediction = clean_prediction(raw)
            if not prediction:
                raise RuntimeError(f"empty {stage} prediction: {qid}")
            row = {
                "question_id": qid,
                "stage": stage,
                "prediction_raw": raw,
                "prediction": prediction,
                "prompt_sha256": prompt["prompt_sha256"],
                "input_tokens": input_tokens,
                "generated_tokens": int(generated.shape[-1] - input_tokens),
                "seconds": time.perf_counter() - question_started,
                "run_fingerprint": fingerprint,
            }
            append_jsonl(path, row)
            completed[qid] = row
    ordered = [completed[qid] for qid in expected_ids]
    metrics = official_score(
        {row["question_id"]: row["prediction"] for row in ordered},
        answers,
        scorer_root,
    )
    metrics.update(
        {
            "stage": stage,
            "questions": len(ordered),
            "evaluation_seconds_this_session": time.perf_counter() - started,
            "run_fingerprint": fingerprint,
        }
    )
    atomic_write_json(run_dir / "metrics" / f"{stage}.json", metrics)
    return ordered, metrics


def save_and_verify_adapter(model, checkpoint: dict, run_dir: Path, fingerprint: str) -> dict:
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    source = Path(checkpoint["path"])
    restored = load_file(source / "adapter_model.safetensors")
    set_peft_model_state_dict(model, restored)
    adapter_dir = run_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        copy_file_atomic(source / name, adapter_dir / name)
    adapter_config = json.loads(
        (adapter_dir / "adapter_config.json").read_text(encoding="utf-8")
    )
    expected_targets = {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
    if (
        adapter_config.get("base_model_name_or_path") != MODEL_ID
        or adapter_config.get("r") != LORA_RANK
        or adapter_config.get("lora_alpha") != LORA_ALPHA
        or adapter_config.get("lora_dropout") != LORA_DROPOUT
        or set(adapter_config.get("target_modules") or []) != expected_targets
    ):
        raise CheckpointFormatError("saved adapter config differs from the fixed recipe")
    loaded = load_file(adapter_dir / "adapter_model.safetensors")
    current = get_peft_model_state_dict(model)
    if not current or any(".default" in key for key in current):
        raise CheckpointFormatError("PEFT adapter state is empty or not canonical")
    if set(loaded) != set(current):
        raise CheckpointFormatError("saved adapter keys differ from PEFT state")
    if any(not torch.equal(loaded[key], current[key].detach().cpu()) for key in loaded):
        raise CheckpointFormatError("saved adapter did not round-trip through PEFT")
    if any(not torch.isfinite(value).all() for value in current.values()):
        raise RuntimeError("LoRA adapter contains non-finite weights")
    receipt = {
        "fingerprint": fingerprint,
        "source_checkpoint": str(source),
        "adapter_model_sha256": sha256_file(adapter_dir / "adapter_model.safetensors"),
        "adapter_config_sha256": sha256_file(adapter_dir / "adapter_config.json"),
        "tensor_count": len(loaded),
    }
    atomic_write_json(run_dir / "adapter_manifest.json", receipt)
    return receipt


def run(args) -> dict:
    from transformers import AutoTokenizer

    run_dir = verify_persistent_run_dir(args.run_dir)
    bundle_dir = args.bundle_dir.resolve()
    bundle_zip = args.bundle_zip.resolve()
    bundle = validate_bundle(bundle_dir, bundle_zip)
    if args.arm not in {"natural_noisy", "lexical_clean"}:
        raise ValueError("arm must be natural_noisy or lexical_clean")
    settings = profile_settings(args.profile, len(bundle["train"]))
    selected_prompts = bundle["prompts"][: int(PROFILES[args.profile]["eval_questions"])]
    selected_answers = bundle["answers"][: len(selected_prompts)]
    if [row["question_id"] for row in selected_prompts] != [
        row["question_id"] for row in selected_answers
    ]:
        raise RunConfigMismatch("prompt and answer order differ")
    package_versions = collect_package_versions()
    model_config, model_config_sha = resolve_model_config()
    inputs = make_run_inputs(
        run_name=args.run_name or run_dir.name,
        profile=args.profile,
        arm=args.arm,
        bundle_sha256=bundle["zip_sha256"],
        protocol_sha256=sha256_file(bundle_dir / "protocol.json"),
        train_ids=[
            row["question_id"]
            for row in bundle["train"][: int(PROFILES[args.profile]["train_examples"])]
        ],
        prompt_ids=[row["question_id"] for row in selected_prompts],
        model_revision=MODEL_REVISION,
        model_config_sha256=model_config_sha,
        package_versions=package_versions,
        train_count=len(bundle["train"]),
    )
    _config, fingerprint = prepare_run_config(run_dir, inputs)
    if is_complete_run(run_dir):
        receipt = verify_completed_run_reentry(run_dir, fingerprint)
    else:
        cached_bundle = run_dir / "input/triviaqa_colab_bundle.zip"
        if cached_bundle.exists() and sha256_file(cached_bundle) != bundle["zip_sha256"]:
            raise RunConfigMismatch("cached bundle ZIP changed inside the run")
        if not cached_bundle.exists():
            copy_file_atomic(bundle_zip, cached_bundle)
        stop_checkpoint, stop_rejected = select_checkpoint(
            run_dir / "checkpoints",
            fingerprint=fingerprint,
            require_scaler=True,
        )
        if (
            args.stop_after_step is not None
            and stop_checkpoint is not None
            and stop_checkpoint["step"] >= args.stop_after_step
        ):
            receipt = checkpointed_stop_receipt(
                run_dir,
                fingerprint=fingerprint,
                profile=args.profile,
                arm=args.arm,
                selected=stop_checkpoint,
                rejected=stop_rejected,
            )
            if args.receipt:
                atomic_write_json(args.receipt.resolve(), receipt)
            print(json.dumps(receipt, indent=2, sort_keys=True))
            return receipt
        write_run_state(
            run_dir,
            {
                "status": "running",
                "run_fingerprint": fingerprint,
                "profile": args.profile,
                "arm": args.arm,
            },
        )
        runtime = assert_training_runtime()
        tokenizer = AutoTokenizer.from_pretrained(
            bundle_dir / "tokenizer",
            trust_remote_code=False,
            use_fast=True,
        )
        if tokenizer.eos_token_id is None:
            raise RuntimeError("bundled tokenizer has no EOS token")
        model, _trainable = load_quantized_adapter_model(tokenizer)
        features = tokenized_features(
            bundle,
            tokenizer,
            args.arm,
            int(settings["selected_train_examples"]),
        )
        trainer, resume_from, latest, rejected = build_trainer(
            model,
            tokenizer,
            features,
            settings,
            run_dir,
            fingerprint,
            args.stop_after_step,
        )
        start_step = int(resume_from.name.split("-")[-1]) if resume_from else 0
        recovery_action = (
            "start_step_0"
            if latest is None
            else f"resume_step_{latest['step']}"
        )
        if latest is None and rejected:
            recovery_action = "fallback_step_0_after_rejected_checkpoint"
        initial_diagnostics = checkpoint_diagnostics(
            latest,
            rejected,
            recovery_action,
        )
        atomic_write_json(run_dir / "checkpoint_recovery.json", initial_diagnostics)
        if latest is None or latest["step"] < int(settings["max_steps"]):
            quarantine_rejected(rejected, run_dir / "rejected_checkpoints")
            result = trainer.train(
                resume_from_checkpoint=str(resume_from) if resume_from else None
            )
            end_step = int(result.global_step)
        else:
            end_step = int(latest["step"])
        selected, rejected = select_checkpoint(
            run_dir / "checkpoints",
            fingerprint=fingerprint,
            require_scaler=True,
        )
        if selected is None:
            raise CheckpointFormatError("training produced no verified checkpoint")
        final_diagnostics = checkpoint_diagnostics(
            selected,
            rejected,
            "new_checkpoint_verified",
        )
        final_diagnostics["initial_recovery"] = initial_diagnostics
        atomic_write_json(
            run_dir / "checkpoint_recovery.json",
            final_diagnostics,
        )
        quarantine_rejected(rejected, run_dir / "rejected_checkpoints")
        progress = selected["progress"]
        if end_step < int(settings["max_steps"]):
            receipt = {
                "status": "checkpointed_stop",
                "run_dir": str(run_dir),
                "run_fingerprint": fingerprint,
                "resumed_from": str(resume_from) if resume_from else None,
                "start_step": start_step,
                "end_step": end_step,
                "successful_updates": progress["successful_updates"],
                "skipped_updates": progress["skipped_updates"],
                "checkpoint_selection": final_diagnostics,
                "artifact_paths": [selected["path"]],
            }
        else:
            minimum = int(settings["minimum_successful_updates"])
            if progress["successful_updates"] < minimum:
                raise RuntimeError(
                    f"only {progress['successful_updates']} successful updates; "
                    f"{minimum} required"
                )
            adapter = save_and_verify_adapter(model, selected, run_dir, fingerprint)
            metrics_path = run_dir / "metrics/training.json"
            atomic_write_json(
                metrics_path,
                {
                    "global_steps": end_step,
                    **progress,
                    "run_fingerprint": fingerprint,
                    "adapter": adapter,
                    "runtime": runtime,
                },
            )
            baseline_rows, baseline_metrics = evaluate_stage(
                model=model,
                tokenizer=tokenizer,
                prompts=selected_prompts,
                answers=selected_answers,
                run_dir=run_dir,
                scorer_root=bundle_dir / "scorer",
                fingerprint=fingerprint,
                stage="base",
            )
            adapted_rows, adapted_metrics = evaluate_stage(
                model=model,
                tokenizer=tokenizer,
                prompts=selected_prompts,
                answers=selected_answers,
                run_dir=run_dir,
                scorer_root=bundle_dir / "scorer",
                fingerprint=fingerprint,
                stage="adapted",
            )
            base_by_id = {row["question_id"]: row for row in baseline_rows}
            adapted_by_id = {row["question_id"]: row for row in adapted_rows}
            comparison = {
                "status": "complete",
                "development_only": True,
                "questions": len(selected_prompts),
                "base": {
                    "exact_match": baseline_metrics["exact_match"],
                    "f1": baseline_metrics["f1"],
                },
                "adapted": {
                    "exact_match": adapted_metrics["exact_match"],
                    "f1": adapted_metrics["f1"],
                },
                "delta": {
                    "exact_match": adapted_metrics["exact_match"] - baseline_metrics["exact_match"],
                    "f1": adapted_metrics["f1"] - baseline_metrics["f1"],
                },
                "changed_predictions": sum(
                    base_by_id[qid]["prediction"] != adapted_by_id[qid]["prediction"]
                    for qid in base_by_id
                ),
                "profile": args.profile,
                "arm": args.arm,
                "model": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "run_fingerprint": fingerprint,
                "completed_at_utc": utc_now(),
            }
            atomic_write_json(run_dir / "comparison.json", comparison)
            marker = write_complete_run(run_dir, fingerprint)
            write_run_state(
                run_dir,
                {
                    "status": "complete",
                    "run_fingerprint": fingerprint,
                    "profile": args.profile,
                },
            )
            receipt = {
                "status": "complete",
                "run_dir": str(run_dir),
                "run_fingerprint": fingerprint,
                "resumed_from": str(resume_from) if resume_from else None,
                "start_step": start_step,
                "end_step": end_step,
                "successful_updates": progress["successful_updates"],
                "skipped_updates": progress["skipped_updates"],
                "checkpoint_selection": final_diagnostics,
                "artifact_paths": [
                    selected["path"],
                    str(run_dir / "predictions/base.jsonl"),
                    str(run_dir / "predictions/adapted.jsonl"),
                    str(run_dir / "metrics/base.json"),
                    str(run_dir / "metrics/adapted.json"),
                    str(run_dir / "comparison.json"),
                ],
                "completed_at_utc": marker["completed_at_utc"],
            }
    if args.receipt:
        atomic_write_json(args.receipt.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return receipt


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--bundle-zip", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="smoke")
    parser.add_argument(
        "--arm",
        choices=("natural_noisy", "lexical_clean"),
        default="natural_noisy",
    )
    parser.add_argument("--run-name")
    parser.add_argument("--stop-after-step", type=int)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args(argv)
    if args.stop_after_step is not None and args.stop_after_step <= 0:
        parser.error("--stop-after-step must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
