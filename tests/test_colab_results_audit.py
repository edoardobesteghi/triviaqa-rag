from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

import pytest

from scripts.audit_colab_results import (
    AuditError,
    PROFILE_SPECS,
    audit_archive,
)
from triviaqa_rag.colab_finetuning import (
    PACKAGE_PINS,
    atomic_write_json,
    checkpoint_fingerprint,
    read_jsonl,
    sha256_file,
    stable_hash,
)
from triviaqa_rag.official_scorer import evaluate_triviaqa


ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = ROOT / "output/colab/triviaqa_colab_bundle"
BUNDLE_ZIP = ROOT / "output/colab/triviaqa_colab_bundle.zip"


@pytest.fixture(scope="module", autouse=True)
def extracted_bundle(published_pilot_bundle: Path):
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(globals(), "BUNDLE_DIR", published_pilot_bundle)
        yield


def write_json(path: Path, value: dict) -> None:
    atomic_write_json(path, value)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def make_fixture(tmp_path: Path, profile: str) -> tuple[Path, Path]:
    spec = PROFILE_SPECS[profile]
    root = tmp_path / "source"
    root.mkdir()
    prompts = read_jsonl(BUNDLE_DIR / "validation_prompts.jsonl")[: spec["eval_questions"]]
    answers = read_jsonl(BUNDLE_DIR / "validation_answers.jsonl")[: spec["eval_questions"]]
    training = read_jsonl(BUNDLE_DIR / "train_examples.jsonl")[: spec["train_examples"]]
    settings = dict(spec)
    inputs = {
        "schema_version": 1,
        "run_name": spec["run_name"],
        "model_id": "Qwen/Qwen3-4B-Instruct-2507",
        "model_revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
        "model_config_sha256": "a" * 64,
        "bundle_sha256": sha256_file(BUNDLE_ZIP),
        "protocol_sha256": sha256_file(BUNDLE_DIR / "protocol.json"),
        "train_ids_sha256": stable_hash([row["question_id"] for row in training]),
        "prompt_set_sha256": stable_hash([row["question_id"] for row in prompts]),
        "package_versions": PACKAGE_PINS,
        "arm": "natural_noisy",
        "seed": 42,
        "settings": settings,
    }
    fingerprint = checkpoint_fingerprint(inputs)
    write_json(
        root / "run_config.json",
        {
            "schema_version": 1,
            "run_name": spec["run_name"],
            "profile": profile,
            "fingerprint": fingerprint,
            "fingerprint_inputs": inputs,
            "created_at_utc": "2026-11-08T00:00:00Z",
        },
    )
    write_json(
        root / "run_state.json",
        {"profile": profile, "run_fingerprint": fingerprint, "status": "complete"},
    )
    base_rows = []
    adapted_rows = []
    for index, (prompt, answer) in enumerate(zip(prompts, answers, strict=True)):
        prediction = answer["answer_object"]["NormalizedAliases"][0] if index < 3 else "wrong"
        adapted = prediction
        if index == 4:
            adapted = "still wrong"
        common = {
            "question_id": prompt["question_id"],
            "prompt_sha256": prompt["prompt_sha256"],
            "input_tokens": prompt["input_tokens"],
            "generated_tokens": 1,
            "run_fingerprint": fingerprint,
            "seconds": 0.1,
        }
        base_rows.append({**common, "stage": "base", "prediction": prediction, "prediction_raw": prediction})
        adapted_rows.append({**common, "stage": "adapted", "prediction": adapted, "prediction_raw": adapted})
    write_jsonl(root / "predictions/base.jsonl", base_rows)
    write_jsonl(root / "predictions/adapted.jsonl", adapted_rows)
    answer_map = {row["question_id"]: row["answer_object"] for row in answers}
    ids = [row["question_id"] for row in prompts]
    base_metrics = evaluate_triviaqa(
        answer_map,
        {row["question_id"]: row["prediction"] for row in base_rows},
        qid_list=ids,
        mute=True,
    )
    adapted_metrics = evaluate_triviaqa(
        answer_map,
        {row["question_id"]: row["prediction"] for row in adapted_rows},
        qid_list=ids,
        mute=True,
    )
    for stage, metrics in (("base", base_metrics), ("adapted", adapted_metrics)):
        write_json(
            root / f"metrics/{stage}.json",
            {
                **metrics,
                "stage": stage,
                "questions": len(prompts),
                "run_fingerprint": fingerprint,
                "evaluation_seconds_this_session": 0.1,
            },
        )
    comparison = {
        "status": "complete",
        "development_only": True,
        "questions": len(prompts),
        "base": {"exact_match": base_metrics["exact_match"], "f1": base_metrics["f1"]},
        "adapted": {
            "exact_match": adapted_metrics["exact_match"],
            "f1": adapted_metrics["f1"],
        },
        "delta": {
            "exact_match": adapted_metrics["exact_match"] - base_metrics["exact_match"],
            "f1": adapted_metrics["f1"] - base_metrics["f1"],
        },
        "changed_predictions": 1,
        "profile": profile,
        "arm": "natural_noisy",
        "model": "Qwen/Qwen3-4B-Instruct-2507",
        "model_revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
        "run_fingerprint": fingerprint,
        "completed_at_utc": "2026-11-08T00:01:00Z",
    }
    write_json(root / "comparison.json", comparison)
    adapter_config = root / "adapter/adapter_config.json"
    adapter_config.parent.mkdir()
    adapter_config_value = {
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
    write_json(adapter_config, adapter_config_value)
    adapter_hash = "b" * 64
    adapter_config_hash = sha256_file(adapter_config)
    adapter_manifest = {
        "fingerprint": fingerprint,
        "source_checkpoint": f"/content/drive/MyDrive/{spec['run_name']}/checkpoints/checkpoint-{spec['max_steps']}",
        "adapter_model_sha256": adapter_hash,
        "adapter_config_sha256": adapter_config_hash,
        "tensor_count": 1,
    }
    write_json(root / "adapter_manifest.json", adapter_manifest)
    checkpoint_steps = (1, 2) if profile == "smoke" else (120, 125)
    required_files = {
        "README.md": "c" * 64,
        "adapter_config.json": adapter_config_hash,
        "adapter_model.safetensors": adapter_hash,
        "optimizer.pt": "d" * 64,
        "rng_state.pth": "e" * 64,
        "scaler.pt": "f" * 64,
        "scheduler.pt": "1" * 64,
        "training_args.bin": "2" * 64,
    }
    for step in checkpoint_steps:
        checkpoint = root / f"checkpoints/checkpoint-{step}"
        checkpoint.mkdir(parents=True)
        write_json(checkpoint / "adapter_config.json", adapter_config_value)
        successful = step
        skipped = 0
        write_json(
            checkpoint / "amp_progress.json",
            {
                "successful_updates": successful,
                "skipped_updates": skipped,
                "saved_steps": checkpoint_steps[: checkpoint_steps.index(step) + 1],
            },
        )
        write_json(
            checkpoint / "trainer_state.json",
            {"global_step": step, "log_history": [{"step": step}]},
        )
        manifest = {
            "step": step,
            "fingerprint": fingerprint,
            "files": {
                **required_files,
                "adapter_config.json": adapter_config_hash,
                "amp_progress.json": sha256_file(checkpoint / "amp_progress.json"),
                "trainer_state.json": sha256_file(checkpoint / "trainer_state.json"),
            },
        }
        write_json(checkpoint / "checkpoint_manifest.json", manifest)
        write_json(
            checkpoint / "COMPLETE.json",
            {
                "step": step,
                "fingerprint": fingerprint,
                "manifest_sha256": sha256_file(checkpoint / "checkpoint_manifest.json"),
            },
        )
    write_json(
        root / "metrics/training.json",
        {
            "global_steps": spec["max_steps"],
            "successful_updates": spec["max_steps"],
            "skipped_updates": 0,
            "saved_steps": list(checkpoint_steps),
            "run_fingerprint": fingerprint,
            "adapter": adapter_manifest,
            "runtime": {
                "compute_capability": [7, 5],
                "cuda": "13.0",
                "gpu": "Tesla T4",
                "torch": "2.14.1+cu130",
            },
        },
    )
    write_json(
        root / "checkpoint_recovery.json",
        {
            "action": "new_checkpoint_verified",
            "selected_step": spec["max_steps"],
            "rejected": [],
        },
    )
    run_hashes = {
        relative: sha256_file(root / relative)
        for relative in (
            "run_config.json",
            "metrics/training.json",
            "metrics/base.json",
            "metrics/adapted.json",
            "predictions/base.jsonl",
            "predictions/adapted.jsonl",
            "adapter/adapter_config.json",
            "adapter_manifest.json",
            "comparison.json",
        )
    }
    run_hashes.update(
        {
            "input/triviaqa_colab_bundle.zip": inputs["bundle_sha256"],
            "adapter/adapter_model.safetensors": adapter_hash,
        }
    )
    write_json(
        root / "RUN_COMPLETE.json",
        {"status": "complete", "fingerprint": fingerprint, "files": run_hashes},
    )
    if profile == "smoke":
        first = {
            "run_fingerprint": fingerprint,
            "start_step": 0,
            "end_step": 1,
            "status": "checkpointed_stop",
            "successful_updates": 1,
            "skipped_updates": 0,
        }
        resumed = {
            "run_fingerprint": fingerprint,
            "start_step": 1,
            "end_step": 2,
            "status": "complete",
            "successful_updates": 2,
            "skipped_updates": 0,
            "resumed_from": f"/content/drive/MyDrive/{spec['run_name']}/checkpoints/checkpoint-1",
        }
        write_json(root / "receipts/smoke-first-process.json", first)
        write_json(root / "receipts/smoke-resume-process.json", resumed)
        write_json(
            root / "smoke_receipt.json",
            {
                "run_fingerprint": fingerprint,
                "receipt_revalidated_against_artifacts": True,
                "first_process": first,
                "resume_process": resumed,
                "training_progress": {
                    "successful_updates": 2,
                    "skipped_updates": 0,
                },
            },
        )
    files = []
    for item in sorted(root.rglob("*")):
        if not item.is_file():
            continue
        files.append(
            {
                "path": item.relative_to(root).as_posix(),
                "bytes": item.stat().st_size,
                "sha256": sha256_file(item),
            }
        )
    write_json(
        root / "export_manifest.json",
        {"run_name": spec["run_name"], "run_fingerprint": fingerprint, "files": files},
    )
    archive = tmp_path / f"{profile}.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for item in sorted(root.rglob("*")):
            if item.is_file():
                handle.write(item, item.relative_to(root))
    return archive, tmp_path / f"{profile}-audit"


def rebuild_archive(
    source: Path,
    archive: Path,
    *,
    manifest_run_name: str | None = None,
    manifest_fingerprint: str | None = None,
) -> Path:
    manifest_path = source / "export_manifest.json"
    if manifest_path.exists():
        manifest_path.unlink()
    config = json.loads((source / "run_config.json").read_text(encoding="utf-8"))
    files = []
    for item in sorted(source.rglob("*")):
        if item.is_file():
            files.append(
                {
                    "path": item.relative_to(source).as_posix(),
                    "bytes": item.stat().st_size,
                    "sha256": sha256_file(item),
                }
            )
    write_json(
        manifest_path,
        {
            "run_name": manifest_run_name or config["run_name"],
            "run_fingerprint": manifest_fingerprint or config["fingerprint"],
            "files": files,
        },
    )
    archive.unlink(missing_ok=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for item in sorted(source.rglob("*")):
            if item.is_file():
                handle.write(item, item.relative_to(source))
    return archive


def test_smoke_audit_persists_raw_evidence_and_recomputes_metrics(
    tmp_path: Path,
) -> None:
    archive, output = make_fixture(tmp_path, "smoke")
    audit = audit_archive(
        archive_path=archive,
        bundle_dir=BUNDLE_DIR,
        bundle_zip=BUNDLE_ZIP,
        output_dir=output,
        requested_profile="smoke",
    )
    assert audit["status"] == "passed"
    assert audit["attempted_boundaries"] == 2
    assert audit["successful_updates"] == 2
    assert audit["skipped_updates"] == 0
    assert audit["claims"]["independent_scaler_state_equality_verified"] is False
    assert (output / "raw/predictions/base.jsonl").is_file()
    assert (output / "raw/receipts/smoke-first-process.json").is_file()
    assert (output / "raw/export_manifest.json").is_file()
    with (output / "metrics.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["stage"] for row in rows] == ["base", "adapted", "delta"]


def test_pilot_route_audits_125_boundaries_without_inventing_results(
    tmp_path: Path,
) -> None:
    archive, output = make_fixture(tmp_path, "pilot")
    audit = audit_archive(
        archive_path=archive,
        bundle_dir=BUNDLE_DIR,
        bundle_zip=BUNDLE_ZIP,
        output_dir=output,
        requested_profile="pilot",
    )
    assert audit["attempted_boundaries"] == 125
    assert audit["final_checkpoint_step"] == 125
    assert audit["questions"] == 100
    assert audit["claims"]["hundred_question_pilot_development_evidence"] is True
    assert audit["smoke_receipts"] is None


def test_audit_rejects_self_consistent_wrong_canonical_setting(
    tmp_path: Path,
) -> None:
    archive, output = make_fixture(tmp_path, "smoke")
    source = tmp_path / "source"
    config_path = source / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["fingerprint_inputs"]["settings"]["learning_rate"] = 0.5
    config["fingerprint"] = checkpoint_fingerprint(config["fingerprint_inputs"])
    write_json(config_path, config)
    rebuild_archive(source, archive)
    with pytest.raises(AuditError, match="canonical profile settings changed"):
        audit_archive(
            archive_path=archive,
            bundle_dir=BUNDLE_DIR,
            bundle_zip=BUNDLE_ZIP,
            output_dir=output,
            requested_profile="smoke",
        )


@pytest.mark.parametrize(
    ("section", "field", "value", "message"),
    [
        ("training", "run_fingerprint", "f" * 64, "training metrics fingerprint"),
        ("comparison", "model", "other/model", "comparison model"),
        ("comparison", "model_revision", "0" * 40, "comparison model revision"),
        ("comparison", "arm", "lexical_clean", "comparison arm"),
        ("comparison", "development_only", False, "development-only"),
    ],
)
def test_audit_rejects_cross_file_identity_mismatch(
    tmp_path: Path,
    section: str,
    field: str,
    value: object,
    message: str,
) -> None:
    archive, output = make_fixture(tmp_path, "smoke")
    source = tmp_path / "source"
    relative = "metrics/training.json" if section == "training" else "comparison.json"
    path = source / relative
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload[field] = value
    write_json(path, payload)
    rebuild_archive(source, archive)
    with pytest.raises(AuditError, match=message):
        audit_archive(
            archive_path=archive,
            bundle_dir=BUNDLE_DIR,
            bundle_zip=BUNDLE_ZIP,
            output_dir=output,
            requested_profile="smoke",
        )


@pytest.mark.parametrize(
    ("run_name", "fingerprint", "message"),
    [
        (None, "0" * 64, "run fingerprint"),
        ("wrong-run", None, "run name"),
    ],
)
def test_audit_rejects_export_manifest_identity_mismatch(
    tmp_path: Path,
    run_name: str | None,
    fingerprint: str | None,
    message: str,
) -> None:
    archive, output = make_fixture(tmp_path, "smoke")
    rebuild_archive(
        tmp_path / "source",
        archive,
        manifest_run_name=run_name,
        manifest_fingerprint=fingerprint,
    )
    with pytest.raises(AuditError, match=message):
        audit_archive(
            archive_path=archive,
            bundle_dir=BUNDLE_DIR,
            bundle_zip=BUNDLE_ZIP,
            output_dir=output,
            requested_profile="smoke",
        )


def test_audit_rejects_wrong_adapter_source_checkpoint(tmp_path: Path) -> None:
    archive, output = make_fixture(tmp_path, "smoke")
    source = tmp_path / "source"
    adapter_path = source / "adapter_manifest.json"
    adapter = json.loads(adapter_path.read_text(encoding="utf-8"))
    adapter["source_checkpoint"] = adapter["source_checkpoint"].replace(
        "checkpoint-2",
        "checkpoint-1",
    )
    write_json(adapter_path, adapter)
    training_path = source / "metrics/training.json"
    training = json.loads(training_path.read_text(encoding="utf-8"))
    training["adapter"] = adapter
    write_json(training_path, training)
    complete_path = source / "RUN_COMPLETE.json"
    complete = json.loads(complete_path.read_text(encoding="utf-8"))
    complete["files"]["metrics/training.json"] = sha256_file(training_path)
    complete["files"]["adapter_manifest.json"] = sha256_file(adapter_path)
    write_json(complete_path, complete)
    rebuild_archive(source, archive)
    with pytest.raises(AuditError, match="source checkpoint identity"):
        audit_archive(
            archive_path=archive,
            bundle_dir=BUNDLE_DIR,
            bundle_zip=BUNDLE_ZIP,
            output_dir=output,
            requested_profile="smoke",
        )


def test_audit_rejects_run_complete_adapter_hash_disagreement(
    tmp_path: Path,
) -> None:
    archive, output = make_fixture(tmp_path, "smoke")
    source = tmp_path / "source"
    complete_path = source / "RUN_COMPLETE.json"
    complete = json.loads(complete_path.read_text(encoding="utf-8"))
    complete["files"]["adapter/adapter_model.safetensors"] = "9" * 64
    write_json(complete_path, complete)
    rebuild_archive(source, archive)
    with pytest.raises(AuditError, match="RUN_COMPLETE adapter weight hash"):
        audit_archive(
            archive_path=archive,
            bundle_dir=BUNDLE_DIR,
            bundle_zip=BUNDLE_ZIP,
            output_dir=output,
            requested_profile="smoke",
        )


def test_audit_requires_checkpoint_step_integer_agreement(
    tmp_path: Path,
) -> None:
    archive, output = make_fixture(tmp_path, "smoke")
    source = tmp_path / "source"
    checkpoint = source / "checkpoints/checkpoint-2"
    manifest_path = checkpoint / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["step"] = "2"
    write_json(manifest_path, manifest)
    marker_path = checkpoint / "COMPLETE.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["manifest_sha256"] = sha256_file(manifest_path)
    write_json(marker_path, marker)
    rebuild_archive(source, archive)
    with pytest.raises(AuditError, match="integer step fields disagree"):
        audit_archive(
            archive_path=archive,
            bundle_dir=BUNDLE_DIR,
            bundle_zip=BUNDLE_ZIP,
            output_dir=output,
            requested_profile="smoke",
        )


def test_audit_requires_checkpoint_native_json_inventory(
    tmp_path: Path,
) -> None:
    archive, output = make_fixture(tmp_path, "smoke")
    source = tmp_path / "source"
    checkpoint = source / "checkpoints/checkpoint-2"
    manifest_path = checkpoint / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["files"]["amp_progress.json"]
    write_json(manifest_path, manifest)
    marker_path = checkpoint / "COMPLETE.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["manifest_sha256"] = sha256_file(manifest_path)
    write_json(marker_path, marker)
    rebuild_archive(source, archive)
    with pytest.raises(AuditError, match="omits required checkpoint files"):
        audit_archive(
            archive_path=archive,
            bundle_dir=BUNDLE_DIR,
            bundle_zip=BUNDLE_ZIP,
            output_dir=output,
            requested_profile="smoke",
        )


@pytest.mark.parametrize(
    "missing",
    [
        "metrics/base.json",
        "checkpoints/checkpoint-2/trainer_state.json",
        "predictions/adapted.jsonl",
    ],
)
def test_audit_requires_jsonl_and_native_json_evidence(
    tmp_path: Path,
    missing: str,
) -> None:
    archive, output = make_fixture(tmp_path, "smoke")
    source = tmp_path / "source"
    (source / missing).unlink()
    rebuild_archive(source, archive)
    with pytest.raises(AuditError, match="omits required evidence"):
        audit_archive(
            archive_path=archive,
            bundle_dir=BUNDLE_DIR,
            bundle_zip=BUNDLE_ZIP,
            output_dir=output,
            requested_profile="smoke",
        )


@pytest.mark.parametrize("field", ["resumed_from", "run_fingerprint"])
def test_audit_requires_original_resume_identity(
    tmp_path: Path,
    field: str,
) -> None:
    archive, output = make_fixture(tmp_path, "smoke")
    source = tmp_path / "source"
    receipt_path = source / "receipts/smoke-resume-process.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if field == "resumed_from":
        receipt[field] = receipt[field].replace("checkpoint-1", "checkpoint-2")
        message = "does not name"
    else:
        receipt[field] = "0" * 64
        message = "resume receipt fingerprint"
    write_json(receipt_path, receipt)
    aggregate_path = source / "smoke_receipt.json"
    aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
    aggregate["resume_process"] = receipt
    write_json(aggregate_path, aggregate)
    rebuild_archive(source, archive)
    with pytest.raises(AuditError, match=message):
        audit_archive(
            archive_path=archive,
            bundle_dir=BUNDLE_DIR,
            bundle_zip=BUNDLE_ZIP,
            output_dir=output,
            requested_profile="smoke",
        )


def test_audit_rejects_tampered_predictions(tmp_path: Path) -> None:
    archive, output = make_fixture(tmp_path, "smoke")
    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(archive) as source, zipfile.ZipFile(
        tampered,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as destination:
        for info in source.infolist():
            data = source.read(info.filename)
            if info.filename == "predictions/base.jsonl":
                data = data.replace(b'"stage": "base"', b'"stage": "tampered"', 1)
            destination.writestr(info, data)
    with pytest.raises(AuditError, match="export (size|hash) mismatch"):
        audit_archive(
            archive_path=tampered,
            bundle_dir=BUNDLE_DIR,
            bundle_zip=BUNDLE_ZIP,
            output_dir=output,
            requested_profile="smoke",
        )


def test_persisted_smoke_audit_preserves_evidence_and_claim_boundaries() -> None:
    audit = json.loads(
        (ROOT / "results/colab-2026-11-08/smoke/audit.json").read_text(
            encoding="utf-8"
        )
    )
    assert audit["status"] == "passed"
    assert audit["profile"] == "smoke"
    assert audit["attempted_boundaries"] == 2
    assert audit["successful_updates"] == 2
    assert audit["skipped_updates"] == 0
    assert audit["metrics"]["base"]["exact_match"] == 60.0
    assert audit["metrics"]["adapted"]["exact_match"] == 60.0
    assert audit["claims"]["five_question_smoke_is_software_test_only"] is True
    assert audit["claims"]["hundred_question_pilot_development_evidence"] is False
    assert audit["claims"]["independent_scaler_state_equality_verified"] is False
    assert audit["claims"]["vm_browser_drive_reconnection_exercised"] is False
    assert audit["binary_files_absent_from_compact_export"]
    pilot = json.loads(
        (ROOT / "results/colab-2026-11-08/pilot/audit.json").read_text(
            encoding="utf-8"
        )
    )
    assert pilot["profile"] == "pilot"
    assert pilot["claims"]["hundred_question_pilot_development_evidence"] is True


def test_persisted_smoke_receipts_are_original_and_hash_listed() -> None:
    root = ROOT / "results/colab-2026-11-08/smoke/raw"
    manifest = json.loads((root / "export_manifest.json").read_text(encoding="utf-8"))
    listed = {entry["path"]: entry["sha256"] for entry in manifest["files"]}
    for relative in (
        "receipts/smoke-first-process.json",
        "receipts/smoke-resume-process.json",
    ):
        assert listed[relative] == sha256_file(root / relative)
    first = json.loads(
        (root / "receipts/smoke-first-process.json").read_text(encoding="utf-8")
    )
    resumed = json.loads(
        (root / "receipts/smoke-resume-process.json").read_text(encoding="utf-8")
    )
    assert (first["start_step"], first["end_step"]) == (0, 1)
    assert (resumed["start_step"], resumed["end_step"]) == (1, 2)
