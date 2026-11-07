#!/usr/bin/env python3
"""Launch the two-process smoke test and the local CPU Trainer resume proof."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
for import_root in (SCRIPT_DIR, SCRIPT_DIR.parent):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

try:
    from colab_finetuning import atomic_write_json, sha256_file, stable_hash
    from colab_qlora_resume import (
        PROFILES,
        RunConfigMismatch,
        is_complete_run,
        make_checkpoint_callback,
        quarantine_rejected,
        select_checkpoint,
        verify_completed_run_reentry,
    )
except ImportError:
    from triviaqa_rag.colab_finetuning import atomic_write_json, sha256_file, stable_hash
    from scripts.colab_qlora_resume import (
        PROFILES,
        RunConfigMismatch,
        is_complete_run,
        make_checkpoint_callback,
        quarantine_rejected,
        select_checkpoint,
        verify_completed_run_reentry,
    )


CPU_TARGET_STEPS = 2


def cpu_fingerprint() -> str:
    return stable_hash(
        {
            "proof": "tiny-gpt2-lora-cpu",
            "target_steps": CPU_TARGET_STEPS,
            "seed": 9001,
            "learning_rate": 1e-2,
            "dropout": 0.15,
        }
    )


def compare_nested(left, right, path: str = "state") -> None:
    import torch

    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        if not (
            isinstance(left, torch.Tensor)
            and isinstance(right, torch.Tensor)
            and left.shape == right.shape
            and left.dtype == right.dtype
            and torch.equal(left, right)
        ):
            raise AssertionError(f"{path} differs")
        return
    if isinstance(left, dict) or isinstance(right, dict):
        if not isinstance(left, dict) or not isinstance(right, dict):
            raise AssertionError(f"{path} type differs")
        if set(left) != set(right):
            raise AssertionError(f"{path} keys differ")
        for key in left:
            compare_nested(left[key], right[key], f"{path}.{key}")
        return
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        if not isinstance(left, (list, tuple)) or not isinstance(right, (list, tuple)):
            raise AssertionError(f"{path} type differs")
        if len(left) != len(right):
            raise AssertionError(f"{path} length differs")
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            compare_nested(a, b, f"{path}[{index}]")
        return
    if left != right:
        raise AssertionError(f"{path} differs: {left!r} != {right!r}")


def save_cpu_receipt(path: Path, **values) -> dict:
    receipt = {"at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **values}
    atomic_write_json(path, receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return receipt


def run_cpu_worker(args) -> int:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments

    torch.use_deterministic_algorithms(True)
    torch.manual_seed(9001)
    torch.set_num_threads(1)
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = cpu_fingerprint()
    rows = [
        {
            "input_ids": [2, 5, 7, 9, 3],
            "attention_mask": [1, 1, 1, 1, 1],
            "labels": [-100, -100, 7, 9, 3],
        },
        {
            "input_ids": [2, 8, 6, 3],
            "attention_mask": [1, 1, 1, 1],
            "labels": [-100, -100, 6, 3],
        },
        {
            "input_ids": [2, 4, 5, 10, 8, 3],
            "attention_mask": [1, 1, 1, 1, 1, 1],
            "labels": [-100, -100, 5, 10, 8, 3],
        },
    ]
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=16,
            n_positions=8,
            n_embd=16,
            n_layer=2,
            n_head=2,
            bos_token_id=2,
            eos_token_id=3,
            pad_token_id=0,
            attn_pdrop=0.15,
            embd_pdrop=0.15,
            resid_pdrop=0.15,
        )
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=2,
            lora_alpha=4,
            lora_dropout=0.15,
            target_modules=["c_attn"],
            task_type="CAUSAL_LM",
        ),
    )
    latest, rejected = select_checkpoint(
        run_dir / "checkpoints",
        fingerprint=fingerprint,
        require_scaler=False,
    )
    quarantine_rejected(rejected, run_dir / "rejected_checkpoints")
    if latest is not None and latest["step"] >= CPU_TARGET_STEPS:
        save_cpu_receipt(
            run_dir / "worker_receipt.json",
            status="already_complete",
            start_step=latest["step"],
            end_step=latest["step"],
            resumed_from=latest["path"],
            progress=latest["progress"],
        )
        return 0

    callback = make_checkpoint_callback(
        fingerprint=fingerprint,
        save_every=1,
        stop_after_step=args.stop_after_step,
        require_scaler=False,
        initial_progress=latest["progress"] if latest else None,
        run_dir=run_dir,
    )

    class FrozenRows(torch.utils.data.Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, index):
            return rows[index]

    def collate(values):
        width = max(len(row["input_ids"]) for row in values)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for row in values:
            padding = width - len(row["input_ids"])
            batch["input_ids"].append(row["input_ids"] + [0] * padding)
            batch["attention_mask"].append(row["attention_mask"] + [0] * padding)
            batch["labels"].append(row["labels"] + [-100] * padding)
        return {name: torch.tensor(value, dtype=torch.long) for name, value in batch.items()}

    training_args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        do_train=True,
        max_steps=CPU_TARGET_STEPS,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=1e-2,
        lr_scheduler_type="constant",
        optim="adamw_torch",
        save_strategy="steps",
        save_steps=1,
        save_only_model=False,
        save_total_limit=None,
        ignore_data_skip=False,
        remove_unused_columns=False,
        logging_steps=1,
        seed=9001,
        data_seed=9001,
        use_cpu=True,
        report_to="none",
        dataloader_num_workers=0,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=FrozenRows(),
        data_collator=collate,
        callbacks=[callback],
    )
    start_step = latest["step"] if latest else 0
    if start_step < CPU_TARGET_STEPS:
        result = trainer.train(
            resume_from_checkpoint=latest["path"] if latest else None
        )
        end_step = int(result.global_step)
    else:
        end_step = start_step
    selected, rejected = select_checkpoint(
        run_dir / "checkpoints",
        fingerprint=fingerprint,
        require_scaler=False,
    )
    if selected is None:
        raise RuntimeError("CPU proof produced no verified checkpoint")
    quarantine_rejected(rejected, run_dir / "rejected_checkpoints")
    save_cpu_receipt(
        run_dir / "worker_receipt.json",
        status="complete" if end_step == CPU_TARGET_STEPS else "checkpointed_stop",
        start_step=start_step,
        end_step=end_step,
        resumed_from=latest["path"] if latest else None,
        progress=selected["progress"],
        checkpoint=selected["path"],
    )
    return 0


def load_cpu_state(path: Path, fingerprint: str) -> dict:
    import torch
    from safetensors.torch import load_file

    checkpoint, _rejected = select_checkpoint(
        path / "checkpoints",
        fingerprint=fingerprint,
        require_scaler=False,
    )
    if checkpoint is None or checkpoint["step"] != CPU_TARGET_STEPS:
        raise AssertionError(f"{path} did not finish at step {CPU_TARGET_STEPS}")
    root = Path(checkpoint["path"])
    return {
        "adapter": load_file(root / "adapter_model.safetensors"),
        "optimizer": torch.load(root / "optimizer.pt", map_location="cpu", weights_only=False),
        "scheduler": torch.load(root / "scheduler.pt", map_location="cpu", weights_only=False),
        "progress": json.loads((root / "amp_progress.json").read_text(encoding="utf-8")),
        "trainer_state": json.loads((root / "trainer_state.json").read_text(encoding="utf-8")),
        "checkpoint": str(root),
    }


def launch_cpu_process(script: Path, run_dir: Path, mode: str, stop_after: int | None) -> None:
    command = [
        sys.executable,
        str(script),
        "--cpu-worker",
        mode,
        "--run-dir",
        str(run_dir),
    ]
    if stop_after is not None:
        command.extend(["--stop-after-step", str(stop_after)])
    subprocess.run(command, check=True)


def run_cpu_proof(root: Path, script: Path) -> dict:
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"CPU proof directory is not empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    uninterrupted = root / "uninterrupted"
    resumed = root / "stop-resume"
    launch_cpu_process(script, uninterrupted, "full", None)
    launch_cpu_process(script, resumed, "stop", 1)
    launch_cpu_process(script, resumed, "resume", None)
    launch_cpu_process(script, resumed, "resume", None)
    fingerprint = cpu_fingerprint()
    baseline = load_cpu_state(uninterrupted, fingerprint)
    split = load_cpu_state(resumed, fingerprint)
    for name in ("adapter", "optimizer", "scheduler", "progress", "trainer_state"):
        compare_nested(baseline[name], split[name], name)
    if baseline["progress"]["successful_updates"] != CPU_TARGET_STEPS:
        raise AssertionError("CPU proof did not record two successful updates")
    if baseline["progress"]["skipped_updates"] != 0:
        raise AssertionError("CPU proof unexpectedly skipped an update")
    report = {
        "status": "complete",
        "proof": "tiny randomly initialized GPT2 + LoRA on CPU",
        "target_steps": CPU_TARGET_STEPS,
        "processes": [
            "uninterrupted-2",
            "stop-after-1-fresh-process",
            "resume-from-1-fresh-process",
            "idempotent-rerun",
        ],
        "adapter_tensors_equal": True,
        "recursive_adam_states_equal": True,
        "scheduler_progress_equal": True,
        "trainer_progress": split["progress"],
        "checkpoint_file_hashes": {
            "uninterrupted": {
                name: sha256_file(Path(baseline["checkpoint"]) / name)
                for name in (
                    "adapter_model.safetensors",
                    "optimizer.pt",
                    "scheduler.pt",
                    "trainer_state.json",
                )
            },
            "stop_resume": {
                name: sha256_file(Path(split["checkpoint"]) / name)
                for name in (
                    "adapter_model.safetensors",
                    "optimizer.pt",
                    "scheduler.pt",
                    "trainer_state.json",
                )
            },
        },
        "limits": (
            "This proves native CPU Trainer/PEFT checkpoint equivalence only. "
            "It does not execute Qwen, NF4, FP16 GradScaler, a T4, or Drive."
        ),
    }
    atomic_write_json(root / "cpu_proof.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def launch_colab_process(
    runner: Path,
    *,
    bundle_dir: Path,
    bundle_zip: Path,
    run_dir: Path,
    arm: str,
    receipt: Path,
    stop_after: int | None,
) -> dict:
    command = [
        sys.executable,
        str(runner),
        "--bundle-dir",
        str(bundle_dir),
        "--bundle-zip",
        str(bundle_zip),
        "--run-dir",
        str(run_dir),
        "--profile",
        "smoke",
        "--arm",
        arm,
        "--receipt",
        str(receipt),
    ]
    if stop_after is not None:
        command.extend(["--stop-after-step", str(stop_after)])
    subprocess.run(command, check=True)
    return json.loads(receipt.read_text(encoding="utf-8"))


def run_colab_smoke(args) -> dict:
    bundle_dir = args.bundle_dir.resolve()
    bundle_zip = args.bundle_zip.resolve()
    run_dir = (
        args.run_dir.resolve()
        if args.run_dir
        else args.run_root.resolve() / PROFILES["smoke"]["run_name"]
    )
    first_receipt = run_dir / "receipts/smoke-first-process.json"
    resumed_receipt = run_dir / "receipts/smoke-resume-process.json"
    aggregate_path = run_dir / "smoke_receipt.json"
    validate_existing_smoke_config(run_dir, args.arm)
    if is_complete_run(run_dir):
        # Recompute the requested fingerprint through the shared runner before
        # accepting cached results (including bundle, packages and Drive mount).
        launch_colab_process(
            bundle_dir / "colab_qlora_resume.py",
            bundle_dir=bundle_dir,
            bundle_zip=bundle_zip,
            run_dir=run_dir,
            arm=args.arm,
            receipt=run_dir / "receipts/smoke-reentry-process.json",
            stop_after=None,
        )
        stored = (
            json.loads(aggregate_path.read_text(encoding="utf-8"))
            if aggregate_path.is_file()
            else None
        )
        receipt = validated_smoke_receipt(run_dir, stored)
        atomic_write_json(aggregate_path, receipt)
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return receipt
    stored_first = (
        json.loads(first_receipt.read_text(encoding="utf-8"))
        if first_receipt.is_file()
        else None
    )
    first = (
        stored_first
        if valid_first_receipt(run_dir, stored_first, args.arm)
        else launch_colab_process(
            bundle_dir / "colab_qlora_resume.py",
            bundle_dir=bundle_dir,
            bundle_zip=bundle_zip,
            run_dir=run_dir,
            arm=args.arm,
            receipt=first_receipt,
            stop_after=1,
        )
    )
    if first.get("status") in {"complete", "already_complete"}:
        resumed = verify_completed_run_reentry(run_dir)
    else:
        resumed = (
            json.loads(resumed_receipt.read_text(encoding="utf-8"))
            if resumed_receipt.is_file()
            else launch_colab_process(
                bundle_dir / "colab_qlora_resume.py",
                bundle_dir=bundle_dir,
                bundle_zip=bundle_zip,
                run_dir=run_dir,
                arm=args.arm,
                receipt=resumed_receipt,
                stop_after=None,
            )
        )
    if resumed.get("status") not in {"complete", "already_complete"}:
        raise RuntimeError(f"smoke did not complete: {resumed}")
    if first.get("status") in {
        "checkpointed_stop",
        "stop_boundary_already_reached",
    } and first.get("end_step", 0) < 1:
        raise RuntimeError(f"first smoke process did not reach a stop checkpoint: {first}")
    if (
        first.get("status") not in {"complete", "already_complete"}
        and resumed.get("start_step") != first.get("end_step")
    ):
        raise RuntimeError(f"resume process did not start from prior stop: {resumed}")
    if int(resumed.get("successful_updates", 0)) < 2:
        raise RuntimeError("smoke completed fewer than two successful updates")
    receipt = validated_smoke_receipt(
        run_dir,
        {"first_process": first, "resume_process": resumed},
    )
    atomic_write_json(aggregate_path, receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return receipt


def validate_smoke_config(run_dir: Path, arm: str) -> str:
    path = run_dir / "run_config.json"
    if not path.is_file():
        raise RunConfigMismatch("smoke run config is missing")
    config = json.loads(path.read_text(encoding="utf-8"))
    inputs = config.get("fingerprint_inputs", {})
    if config.get("profile") != "smoke" or inputs.get("settings", {}).get("profile") != "smoke":
        raise RunConfigMismatch("run directory belongs to a non-smoke profile")
    if inputs.get("arm") != arm:
        raise RunConfigMismatch(
            f"run directory uses arm {inputs.get('arm')}, requested {arm}"
        )
    fingerprint = config.get("fingerprint")
    if not fingerprint:
        raise RunConfigMismatch("smoke run config has no fingerprint")
    return fingerprint


def validate_existing_smoke_config(run_dir: Path, arm: str) -> str | None:
    if not (run_dir / "run_config.json").is_file():
        return None
    return validate_smoke_config(run_dir, arm)


def valid_first_receipt(run_dir: Path, receipt: dict | None, arm: str) -> bool:
    if not receipt:
        return False
    try:
        fingerprint = validate_smoke_config(run_dir, arm)
    except (RunConfigMismatch, OSError, json.JSONDecodeError):
        return False
    if receipt.get("run_fingerprint") != fingerprint:
        return False
    if receipt.get("status") not in {
        "checkpointed_stop",
        "stop_boundary_already_reached",
    }:
        return False
    selected, _rejected = select_checkpoint(
        run_dir / "checkpoints",
        fingerprint=fingerprint,
        require_scaler=True,
    )
    return bool(selected and selected["step"] == receipt.get("end_step"))


def validated_smoke_receipt(
    run_dir: Path,
    stored: dict | None = None,
    *,
    require_scaler: bool = True,
) -> dict:
    actual = verify_completed_run_reentry(
        run_dir,
        require_scaler=require_scaler,
    )
    first = (stored or {}).get("first_process")
    resumed = (stored or {}).get("resume_process")
    if first and first.get("run_fingerprint") != actual["run_fingerprint"]:
        first = None
    if resumed and resumed.get("run_fingerprint") != actual["run_fingerprint"]:
        resumed = None
    if first and first.get("status") not in {
        "checkpointed_stop",
        "stop_boundary_already_reached",
        "complete",
        "already_complete",
    }:
        first = None
    if resumed and (
        resumed.get("status") not in {"complete", "already_complete"}
        or int(resumed.get("successful_updates", 0)) < 2
    ):
        resumed = None
    return {
        "status": "complete",
        "kind": "Colab T4 two-process checkpoint/evaluation smoke",
        "run_dir": str(run_dir.resolve()),
        "run_fingerprint": actual["run_fingerprint"],
        "first_process": first or actual,
        "resume_process": resumed or actual,
        "comparison": actual["comparison"],
        "checkpoint_selection": actual["checkpoint_selection"],
        "artifacts_verified": actual["artifacts_verified"],
        "training_progress": {
            "successful_updates": actual["successful_updates"],
            "skipped_updates": actual["skipped_updates"],
        },
        "receipt_revalidated_against_artifacts": True,
    }


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path)
    parser.add_argument("--bundle-zip", type=Path)
    run_location = parser.add_mutually_exclusive_group()
    run_location.add_argument("--run-root", type=Path)
    run_location.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--arm",
        choices=("natural_noisy", "lexical_clean"),
        default="natural_noisy",
    )
    parser.add_argument("--cpu-proof-dir", type=Path)
    parser.add_argument(
        "--cpu-worker",
        choices=("full", "stop", "resume"),
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--stop-after-step", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.cpu_worker:
        if args.run_dir is None:
            parser.error("--run-dir is required for a CPU worker")
    elif args.cpu_proof_dir is None:
        missing = [
            name
            for name in ("bundle_dir", "bundle_zip")
            if getattr(args, name) is None
        ]
        if args.run_dir is None and args.run_root is None:
            missing.append("run_dir or run_root")
        if missing:
            parser.error(f"missing arguments: {', '.join(missing)}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    script = Path(__file__).resolve()
    if args.cpu_worker:
        return run_cpu_worker(args)
    if args.cpu_proof_dir:
        root = args.cpu_proof_dir
        if str(root) == ".":
            root = Path(tempfile.mkdtemp(prefix="triviaqa-cpu-resume-"))
        run_cpu_proof(root.resolve(), script)
    else:
        run_colab_smoke(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
