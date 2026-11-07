from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.colab_qlora_resume import (
    CHECKPOINT_COMPLETE,
    CHECKPOINT_MANIFEST,
    COMPLETED_RUN_FILES,
    REQUIRED_CHECKPOINT_FILES,
    CheckpointFormatError,
    RunConfigMismatch,
    checkpoint_diagnostics,
    checkpointed_stop_receipt,
    complete_checkpoint,
    make_run_inputs,
    prepare_run_config,
    read_jsonl_repair_tail,
    run as run_qlora,
    select_checkpoint,
    verify_checkpoint,
    verify_complete_run,
    verify_completed_run_reentry,
    verify_persistent_run_dir,
    write_complete_run,
)
from scripts.colab_checkpoint_smoke import (
    parse_args as parse_smoke_args,
    valid_first_receipt,
    validate_existing_smoke_config,
    validate_smoke_config,
    validated_smoke_receipt,
)
from triviaqa_rag.colab_finetuning import CheckpointMismatch, sha256_file


ROOT = Path(__file__).resolve().parents[1]
SCIENTIFIC_HASHES = {
    "train_examples.jsonl": "dcabc2c9e4620791735d521f86c4239a0ace87f4de953429cc848572109c83e3",
    "validation_prompts.jsonl": "839bda53df997ee37307097f028c615a9c64384f2e79c51c7d57ae3e532f742d",
    "validation_answers.jsonl": "5fd747bbe99d93b2ffc5d03e84828ac964ed3f4c2ba0f3bbbf681645c345cf70",
    "validation_retrieval.jsonl": "431732a90b7391ceae24bbc3bfbd971c24994d255399495cc97a9585708f8e5c",
    "tokenizer/tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "scorer/evaluation/triviaqa_evaluation.py": "51785a3bc2e02a8f1ebf9db3aa18834c6a5daa5089ee5d435c99e0babf4be682",
}


def fake_checkpoint(
    root: Path,
    step: int,
    fingerprint: str = "correct",
    *,
    require_scaler: bool = False,
) -> Path:
    path = root / f"checkpoint-{step}"
    path.mkdir(parents=True)
    for name in REQUIRED_CHECKPOINT_FILES[:-1]:
        (path / name).write_text(f"{name}-{step}\n", encoding="utf-8")
    (path / "trainer_state.json").write_text(
        json.dumps({"global_step": step}),
        encoding="utf-8",
    )
    if require_scaler:
        (path / "scaler.pt").write_bytes(b"scaler-state")
    complete_checkpoint(
        path,
        fingerprint=fingerprint,
        progress={
            "successful_updates": step,
            "skipped_updates": 0,
            "saved_steps": [step],
        },
        require_scaler=require_scaler,
    )
    return path


def run_inputs(arm: str = "natural_noisy") -> dict:
    return make_run_inputs(
        run_name="test-run",
        profile="smoke",
        arm=arm,
        bundle_sha256="bundle",
        protocol_sha256="protocol",
        train_ids=["train-a", "train-b"],
        prompt_ids=[f"validation-{index}" for index in range(5)],
        model_revision=(
            "cdbee75f17c01a7cc42f958dc650907174af0554"
        ),
        model_config_sha256="config",
        package_versions={
            "transformers": "5.22.1",
            "peft": "0.20.0",
            "accelerate": "1.15.0",
            "bitsandbytes": "0.50.2",
            "safetensors": "0.8.0",
        },
        train_count=2,
    )


def resign_checkpoint(path: Path) -> None:
    manifest_path = path / CHECKPOINT_MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"] = {
        item.relative_to(path).as_posix(): sha256_file(item)
        for item in sorted(path.rglob("*"))
        if item.is_file()
        and item.name not in {CHECKPOINT_MANIFEST, CHECKPOINT_COMPLETE}
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    marker_path = path / CHECKPOINT_COMPLETE
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["manifest_sha256"] = sha256_file(manifest_path)
    marker_path.write_text(json.dumps(marker), encoding="utf-8")


def notebook_functions(names: set[str], namespace: dict | None = None) -> dict:
    notebook = json.loads(
        (ROOT / "notebooks/02_colab_qlora_resumable.ipynb").read_text(
            encoding="utf-8"
        )
    )
    found = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
                found[node.name] = node
    missing = names - found.keys()
    if missing:
        raise AssertionError(f"notebook definitions missing: {sorted(missing)}")
    module = ast.Module(body=[found[name] for name in sorted(found)], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {} if namespace is None else namespace
    exec(compile(module, "<notebook-definitions>", "exec"), namespace)
    return namespace


def production_completed_run(run_dir: Path) -> tuple[dict, str]:
    config, fingerprint = prepare_run_config(run_dir, run_inputs())
    (run_dir / "input").mkdir()
    (run_dir / "input/triviaqa_colab_bundle.zip").write_bytes(b"bundle")
    (run_dir / "predictions").mkdir()
    for stage in ("base", "adapted"):
        (run_dir / f"predictions/{stage}.jsonl").write_text(
            json.dumps({"question_id": f"{stage}-q", "run_fingerprint": fingerprint})
            + "\n",
            encoding="utf-8",
        )
        (run_dir / "metrics").mkdir(exist_ok=True)
        (run_dir / f"metrics/{stage}.json").write_text(
            json.dumps(
                {
                    "stage": stage,
                    "questions": 5,
                    "run_fingerprint": fingerprint,
                }
            ),
            encoding="utf-8",
        )
    (run_dir / "metrics/training.json").write_text(
        json.dumps({"run_fingerprint": fingerprint, "global_steps": 2}),
        encoding="utf-8",
    )
    (run_dir / "adapter").mkdir()
    (run_dir / "adapter/adapter_config.json").write_text("{}", encoding="utf-8")
    (run_dir / "adapter/adapter_model.safetensors").write_bytes(b"adapter")
    (run_dir / "adapter_manifest.json").write_text(
        json.dumps({"fingerprint": fingerprint}),
        encoding="utf-8",
    )
    (run_dir / "comparison.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "run_fingerprint": fingerprint,
                "questions": 5,
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "checkpoints").mkdir()
    fake_checkpoint(run_dir / "checkpoints", 2, fingerprint, require_scaler=True)
    write_complete_run(run_dir, fingerprint)
    return config, fingerprint


def test_checkpoint_falls_back_from_corrupt_latest(tmp_path: Path) -> None:
    root = tmp_path / "checkpoints"
    root.mkdir()
    first = fake_checkpoint(root, 1)
    second = fake_checkpoint(root, 2, require_scaler=True)
    (second / "adapter_model.safetensors").write_text("changed", encoding="utf-8")
    selected, rejected = select_checkpoint(
        root,
        fingerprint="correct",
        require_scaler=False,
    )
    assert selected is not None
    assert Path(selected["path"]) == first
    assert [path for path, _reason in rejected] == [second]


def test_checkpoint_falls_back_from_incomplete_latest(tmp_path: Path) -> None:
    root = tmp_path / "checkpoints"
    root.mkdir()
    first = fake_checkpoint(root, 1)
    incomplete = root / "checkpoint-2"
    incomplete.mkdir()
    (incomplete / "optimizer.pt").write_bytes(b"partial")
    selected, rejected = select_checkpoint(
        root,
        fingerprint="correct",
        require_scaler=False,
    )
    assert selected is not None
    assert Path(selected["path"]) == first
    assert [path for path, _reason in rejected] == [incomplete]


def test_checkpoint_incompatibility_fails_before_selection(tmp_path: Path) -> None:
    root = tmp_path / "checkpoints"
    root.mkdir()
    path = fake_checkpoint(root, 1)
    marker = json.loads((path / CHECKPOINT_COMPLETE).read_text(encoding="utf-8"))
    marker["fingerprint"] = "other"
    (path / CHECKPOINT_COMPLETE).write_text(json.dumps(marker), encoding="utf-8")
    with pytest.raises(CheckpointMismatch, match="fingerprint mismatch"):
        select_checkpoint(root, fingerprint="correct", require_scaler=False)


def test_checkpoint_manifest_detects_corruption_and_missing_scaler(
    tmp_path: Path,
) -> None:
    root = tmp_path / "checkpoints"
    root.mkdir()
    path = fake_checkpoint(root, 1)
    assert (path / CHECKPOINT_MANIFEST).is_file()
    (path / "optimizer.pt").write_text("corrupt", encoding="utf-8")
    selected, rejected = select_checkpoint(
        root,
        fingerprint="correct",
        require_scaler=False,
    )
    assert selected is None
    assert "hash mismatch" in rejected[0][1]
    other_root = tmp_path / "other"
    other_root.mkdir()
    other = fake_checkpoint(other_root, 1)
    selected, rejected = select_checkpoint(
        other_root,
        fingerprint="correct",
        require_scaler=True,
    )
    assert selected is None
    assert "scaler.pt" in rejected[0][1]
    assert other.is_dir()


def test_checkpoint_rejects_manifest_fingerprint_mismatch(tmp_path: Path) -> None:
    root = tmp_path / "checkpoints"
    root.mkdir()
    path = fake_checkpoint(root, 1)
    manifest_path = path / CHECKPOINT_MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["fingerprint"] = "other"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    marker_path = path / CHECKPOINT_COMPLETE
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["manifest_sha256"] = sha256_file(manifest_path)
    marker_path.write_text(json.dumps(marker), encoding="utf-8")
    with pytest.raises(CheckpointMismatch, match="fingerprint mismatch"):
        verify_checkpoint(path, fingerprint="correct", require_scaler=False)


def test_checkpoint_requires_scaler_in_hash_inventory(tmp_path: Path) -> None:
    root = tmp_path / "checkpoints"
    root.mkdir()
    path = fake_checkpoint(root, 1, require_scaler=True)
    manifest_path = path / CHECKPOINT_MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["files"]["scaler.pt"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    marker_path = path / CHECKPOINT_COMPLETE
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["manifest_sha256"] = sha256_file(manifest_path)
    marker_path.write_text(json.dumps(marker), encoding="utf-8")
    with pytest.raises(CheckpointFormatError, match="scaler.pt"):
        verify_checkpoint(path, fingerprint="correct", require_scaler=True)


@pytest.mark.parametrize(
    "progress",
    [
        {"successful_updates": True, "skipped_updates": 0, "saved_steps": [1]},
        {"successful_updates": 1, "skipped_updates": -1, "saved_steps": [1]},
        {"successful_updates": 0, "skipped_updates": 0, "saved_steps": [1]},
        {"successful_updates": 1, "skipped_updates": 0, "saved_steps": []},
    ],
)
def test_checkpoint_rejects_malformed_progress(
    tmp_path: Path,
    progress: dict,
) -> None:
    root = tmp_path / "checkpoints"
    root.mkdir()
    path = fake_checkpoint(root, 1)
    (path / "amp_progress.json").write_text(json.dumps(progress), encoding="utf-8")
    resign_checkpoint(path)
    with pytest.raises(CheckpointFormatError, match="progress"):
        verify_checkpoint(path, fingerprint="correct", require_scaler=False)


def test_checkpoint_rejects_non_integer_trainer_step(tmp_path: Path) -> None:
    root = tmp_path / "checkpoints"
    root.mkdir()
    path = fake_checkpoint(root, 1)
    (path / "trainer_state.json").write_text(
        json.dumps({"global_step": True}),
        encoding="utf-8",
    )
    resign_checkpoint(path)
    with pytest.raises(CheckpointFormatError, match="trainer state step"):
        verify_checkpoint(path, fingerprint="correct", require_scaler=False)


def test_retention_keeps_two_completed_checkpoints(tmp_path: Path) -> None:
    root = tmp_path / "checkpoints"
    root.mkdir()
    fake_checkpoint(root, 1)
    fake_checkpoint(root, 2)
    fake_checkpoint(root, 3)
    remaining = sorted(
        int(path.name.split("-")[-1])
        for path in root.iterdir()
        if path.is_dir()
    )
    assert remaining == [2, 3]


def test_run_config_mismatch_fails_without_overwrite(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _config, fingerprint = prepare_run_config(run_dir, run_inputs())
    original = (run_dir / "run_config.json").read_bytes()
    assert fingerprint
    with pytest.raises(RunConfigMismatch, match="settings differ|supervision"):
        prepare_run_config(run_dir, run_inputs("lexical_clean"))
    assert (run_dir / "run_config.json").read_bytes() == original


def test_production_completed_run_reentry_verifies_artifacts(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    _config, fingerprint = production_completed_run(run_dir)
    marker = verify_complete_run(run_dir, fingerprint)
    assert set(COMPLETED_RUN_FILES) <= set(marker["files"])
    receipt = verify_completed_run_reentry(run_dir, fingerprint)
    assert receipt["status"] == "already_complete"
    assert receipt["end_step"] == 2
    assert receipt["comparison"]["status"] == "complete"
    assert set(receipt["artifacts_verified"]) == set(COMPLETED_RUN_FILES)


def test_completed_run_rejects_tampered_missing_and_incompatible_artifacts(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    _config, fingerprint = production_completed_run(run_dir)
    (run_dir / "predictions/base.jsonl").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(CheckpointFormatError, match="artifact changed"):
        verify_completed_run_reentry(run_dir, fingerprint)

    prediction = run_dir / "predictions/base.jsonl"
    prediction.write_text(
        json.dumps({"question_id": "base-q", "run_fingerprint": fingerprint}) + "\n",
        encoding="utf-8",
    )
    marker_path = run_dir / "RUN_COMPLETE.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["files"]["predictions/base.jsonl"] = sha256_file(prediction)
    del marker["files"]["metrics/adapted.json"]
    marker_path.write_text(json.dumps(marker), encoding="utf-8")
    with pytest.raises(CheckpointFormatError, match="inventory is incomplete"):
        verify_complete_run(run_dir, fingerprint)

    other = tmp_path / "other"
    _config, other_fingerprint = production_completed_run(other)
    config_path = other / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["fingerprint"] = "incompatible"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(RunConfigMismatch, match="another config"):
        verify_complete_run(other, other_fingerprint)


def test_completed_smoke_receipt_is_revalidated_against_artifacts(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    _config, fingerprint = production_completed_run(run_dir)
    stale = {
        "status": "complete",
        "run_fingerprint": "stale",
        "first_process": {"status": "claimed_only", "run_fingerprint": "stale"},
        "resume_process": {"status": "claimed_only", "run_fingerprint": "stale"},
    }
    receipt = validated_smoke_receipt(run_dir, stale)
    assert receipt["run_fingerprint"] == fingerprint
    assert receipt["receipt_revalidated_against_artifacts"] is True
    assert receipt["checkpoint_selection"]["selected_step"] == 2
    (run_dir / "comparison.json").write_text("{}", encoding="utf-8")
    with pytest.raises(CheckpointFormatError, match="artifact changed"):
        validated_smoke_receipt(run_dir, stale)
    assert validate_smoke_config(run_dir, "natural_noisy") == fingerprint
    with pytest.raises(RunConfigMismatch, match="requested lexical_clean"):
        validate_smoke_config(run_dir, "lexical_clean")


def test_missing_first_receipt_validates_existing_stop_checkpoint(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _config, fingerprint = prepare_run_config(run_dir, run_inputs())
    checkpoint_root = run_dir / "checkpoints"
    checkpoint_root.mkdir()
    fake_checkpoint(checkpoint_root, 1, fingerprint, require_scaler=True)
    receipt = {
        "status": "stop_boundary_already_reached",
        "run_fingerprint": fingerprint,
        "start_step": 1,
        "end_step": 1,
        "boundary_already_reached": True,
    }
    assert valid_first_receipt(run_dir, receipt, "natural_noisy")
    stale = dict(receipt)
    stale["run_fingerprint"] = "stale"
    assert not valid_first_receipt(run_dir, stale, "natural_noisy")


def test_completed_smoke_rechecks_requested_inputs_before_writing_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.colab_checkpoint_smoke as smoke_module

    run_dir = tmp_path / "run"
    production_completed_run(run_dir)
    aggregate = run_dir / "smoke_receipt.json"
    aggregate.write_text('{"preserve": true}\n', encoding="utf-8")
    original = aggregate.read_bytes()
    args = SimpleNamespace(
        bundle_dir=tmp_path / "new-bundle",
        bundle_zip=tmp_path / "new-bundle.zip",
        run_dir=run_dir,
        run_root=None,
        arm="natural_noisy",
    )
    calls = []

    def reject_changed_inputs(runner, **kwargs):
        calls.append((runner, kwargs))
        raise RunConfigMismatch("requested bundle or runtime changed")

    monkeypatch.setattr(smoke_module, "launch_colab_process", reject_changed_inputs)
    with pytest.raises(RunConfigMismatch, match="requested bundle"):
        smoke_module.run_colab_smoke(args)
    assert aggregate.read_bytes() == original
    assert len(calls) == 1
    assert calls[0][1]["bundle_zip"] == args.bundle_zip.resolve()
    assert calls[0][1]["run_dir"] == run_dir.resolve()
    assert calls[0][1]["stop_after"] is None

    monkeypatch.setattr(smoke_module, "launch_colab_process", lambda *a, **k: {})
    receipt = smoke_module.run_colab_smoke(args)
    assert receipt["receipt_revalidated_against_artifacts"] is True
    assert receipt["training_progress"]["successful_updates"] == 2


def test_production_run_stop_retry_never_advances_before_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.colab_qlora_resume as resume_module

    bundle_dir = ROOT / "output/colab/triviaqa_colab_bundle"
    bundle_zip = ROOT / "output/colab/triviaqa_colab_bundle.zip"
    bundle = resume_module.validate_bundle(bundle_dir, bundle_zip)
    run_dir = tmp_path / "run"
    inputs = make_run_inputs(
        run_name=run_dir.name,
        profile="smoke",
        arm="natural_noisy",
        bundle_sha256=bundle["zip_sha256"],
        protocol_sha256=sha256_file(bundle_dir / "protocol.json"),
        train_ids=[row["question_id"] for row in bundle["train"][:2]],
        prompt_ids=[row["question_id"] for row in bundle["prompts"][:5]],
        model_revision="cdbee75f17c01a7cc42f958dc650907174af0554",
        model_config_sha256="fake-config",
        package_versions={
            "transformers": "5.22.1",
            "peft": "0.20.0",
            "accelerate": "1.15.0",
            "bitsandbytes": "0.50.2",
            "safetensors": "0.8.0",
        },
        train_count=len(bundle["train"]),
    )
    _config, fingerprint = prepare_run_config(run_dir, inputs)
    checkpoint_root = run_dir / "checkpoints"
    checkpoint_root.mkdir()
    fake_checkpoint(checkpoint_root, 1, fingerprint, require_scaler=True)
    receipt_path = run_dir / "retry-receipt.json"
    args = SimpleNamespace(
        run_dir=run_dir,
        bundle_dir=bundle_dir,
        bundle_zip=bundle_zip,
        profile="smoke",
        arm="natural_noisy",
        run_name=None,
        stop_after_step=1,
        receipt=receipt_path,
    )
    monkeypatch.setattr(
        resume_module,
        "verify_persistent_run_dir",
        lambda value: Path(value).resolve(),
    )
    monkeypatch.setattr(
        resume_module,
        "resolve_model_config",
        lambda: (SimpleNamespace(to_dict=lambda: {"fake": True}), "fake-config"),
    )
    monkeypatch.setattr(resume_module, "collect_package_versions", lambda: inputs["package_versions"])
    monkeypatch.setattr(
        resume_module,
        "assert_training_runtime",
        lambda: (_ for _ in ()).throw(AssertionError("GPU runtime must not load")),
    )
    first = run_qlora(args)
    second = run_qlora(args)
    assert first["status"] == second["status"] == "stop_boundary_already_reached"
    assert first["end_step"] == second["end_step"] == 1
    assert json.loads(receipt_path.read_text())["boundary_already_reached"] is True
    assert not (checkpoint_root / "checkpoint-2").exists()


def test_prediction_jsonl_drops_only_unterminated_tail(tmp_path: Path) -> None:
    path = tmp_path / "predictions.jsonl"
    path.write_bytes(b'{"question_id":"a"}\n{"question_id":"b"')
    assert read_jsonl_repair_tail(path) == [{"question_id": "a"}]
    assert path.read_bytes() == b'{"question_id":"a"}\n'
    path.write_bytes(b'{"question_id":"a"}\nnot-json\n')
    with pytest.raises(CheckpointFormatError, match="line 2"):
        read_jsonl_repair_tail(path)


def test_prediction_jsonl_preserves_unicode_line_separators(
    tmp_path: Path,
) -> None:
    path = tmp_path / "predictions.jsonl"
    row = {
        "question_id": "unicode",
        "prediction": "alpha\u2028beta\u0085gamma",
    }
    complete = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
    path.write_bytes(complete + b'{"question_id":"interrupted"')
    assert read_jsonl_repair_tail(path) == [row]
    assert path.read_bytes() == complete


def test_jsonl_invalid_complete_record_is_never_truncated(tmp_path: Path) -> None:
    path = tmp_path / "predictions.jsonl"
    original = b"not-json\n{\"question_id\":\"interrupted\""
    path.write_bytes(original)
    with pytest.raises(CheckpointFormatError, match="line 1"):
        read_jsonl_repair_tail(path)
    assert path.read_bytes() == original


def test_drive_enforcement_rejects_plain_local_mydrive(tmp_path: Path) -> None:
    mount_root = tmp_path / "drive"
    run_dir = mount_root / "MyDrive/ATNLP/triviaqa-rag/run"
    run_dir.mkdir(parents=True)
    with pytest.raises(RunConfigMismatch, match="not mounted"):
        verify_persistent_run_dir(
            run_dir,
            mount_root=mount_root,
            is_mount=lambda _path: False,
        )
    assert (
        verify_persistent_run_dir(
            run_dir,
            mount_root=mount_root,
            is_mount=lambda _path: True,
        )
        == run_dir.resolve()
    )
    outside = tmp_path / "local/run"
    outside.mkdir(parents=True)
    with pytest.raises(RunConfigMismatch, match="outside"):
        verify_persistent_run_dir(
            outside,
            mount_root=mount_root,
            is_mount=lambda _path: True,
        )


def test_stop_boundary_retry_is_idempotent_and_caseful(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    checkpoint_root = run_dir / "checkpoints"
    checkpoint_root.mkdir()
    selected = fake_checkpoint(checkpoint_root, 1, "fingerprint")
    rejected = [
        (
            checkpoint_root / "checkpoint-2",
            "missing COMPLETE.json",
        )
    ]
    rejected[0][0].mkdir()
    receipt = checkpointed_stop_receipt(
        run_dir,
        fingerprint="fingerprint",
        profile="smoke",
        arm="natural_noisy",
        selected=verify_checkpoint(
            selected,
            fingerprint="fingerprint",
            require_scaler=False,
        ),
        rejected=rejected,
    )
    assert receipt["status"] == "stop_boundary_already_reached"
    assert receipt["end_step"] == 1
    assert receipt["boundary_already_reached"] is True
    assert receipt["checkpoint_selection"]["selected_step"] == 1
    assert receipt["checkpoint_selection"]["rejected"][0]["reason"].startswith(
        "missing COMPLETE"
    )
    assert not (checkpoint_root / "checkpoint-2").exists()
    assert (run_dir / "rejected_checkpoints").is_dir()
    repeated = checkpointed_stop_receipt(
        run_dir,
        fingerprint="fingerprint",
        profile="smoke",
        arm="natural_noisy",
        selected=verify_checkpoint(
            selected,
            fingerprint="fingerprint",
            require_scaler=False,
        ),
        rejected=[],
    )
    assert repeated["end_step"] == receipt["end_step"] == 1
    assert not (checkpoint_root / "checkpoint-2").exists()


def test_notebook_torch_identity_accepts_same_record_and_rejects_change() -> None:
    namespace = notebook_functions(
        {"torch_identity_record", "verify_torch_identity"}
    )

    class FakeTorch:
        __version__ = "2.11.0"
        __file__ = "/tmp/torch.py"
        class version:
            cuda = "13.0"

    module = FakeTorch()
    before = namespace["torch_identity_record"](module, "2.11.0")
    after = namespace["torch_identity_record"](module, "2.11.0")
    namespace["verify_torch_identity"](before, after, module, module)
    changed = dict(after)
    changed["cuda"] = "12.8"
    with pytest.raises(RuntimeError, match="changed CUDA PyTorch"):
        namespace["verify_torch_identity"](before, changed, module, module)
    with pytest.raises(RuntimeError, match="changed CUDA PyTorch"):
        namespace["verify_torch_identity"](before, after, object(), module)


def test_notebook_bootstrap_loads_actual_zip_in_temp_paths(
    tmp_path: Path,
) -> None:
    import importlib.util

    namespace = notebook_functions(
        {"file_sha256", "bootstrap_verified_bundle"},
        {
            "Path": Path,
            "hashlib": hashlib,
            "zipfile": zipfile,
            "sys": sys,
            "importlib": importlib,
        },
    )
    archive = ROOT / "output/colab/triviaqa_colab_bundle.zip"
    bundle_dir = tmp_path / "bundle"
    bootstrap_path = tmp_path / "bootstrap/colab_finetuning.py"
    sha = sha256_file(archive)
    observed, extracted, manifest = namespace["bootstrap_verified_bundle"](
        archive,
        sha,
        bundle_dir,
        bootstrap_path,
    )
    assert observed == sha
    assert extracted == bundle_dir
    assert set(manifest["portable_files"]) == {
        "colab_checkpoint_smoke.py",
        "colab_qlora_resume.py",
    }
    module_names = [
        name
        for name in sys.modules
        if name.startswith("triviaqa_colab_bootstrap_")
    ]
    assert module_names
    for name in module_names:
        sys.modules.pop(name, None)


def test_notebook_drive_guard_rejects_fake_local_mydrive(tmp_path: Path) -> None:
    namespace = notebook_functions(
        {"verify_drive_run_root"},
        {"Path": Path, "os": os},
    )
    mount_root = tmp_path / "drive"
    run_dir = mount_root / "MyDrive/ATNLP/triviaqa-rag/smoke"
    run_dir.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="not mounted"):
        namespace["verify_drive_run_root"](
            run_dir,
            mount_root,
            lambda _path: False,
        )
    assert namespace["verify_drive_run_root"](
        run_dir,
        mount_root,
        lambda _path: True,
    ) == run_dir.resolve()


def test_notebook_smoke_uses_selected_run_dir_and_config_reentry(
    tmp_path: Path,
) -> None:
    notebook = json.loads(
        (ROOT / "notebooks/02_colab_qlora_resumable.ipynb").read_text(
            encoding="utf-8"
        )
    )
    smoke_cell = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        and 'if TRAIN_PROFILE == "smoke":' in "".join(cell["source"])
    )
    assert '"--run-dir", str(RUN_DIR)' in smoke_cell
    assert '"--arm", TRAIN_ARM' in smoke_cell
    assert '"--run-root"' not in smoke_cell
    args = parse_smoke_args(
        [
            "--bundle-dir",
            "/tmp/bundle",
            "--bundle-zip",
            "/tmp/bundle.zip",
            "--run-dir",
            "/tmp/run",
            "--arm",
            "lexical_clean",
        ]
    )
    assert args.run_dir == Path("/tmp/run")
    assert args.run_root is None
    assert validate_existing_smoke_config(tmp_path / "empty", "natural_noisy") is None
    with pytest.raises(SystemExit):
        parse_smoke_args(
            [
                "--bundle-dir",
                "/tmp/bundle",
                "--bundle-zip",
                "/tmp/bundle.zip",
                "--run-dir",
                "/tmp/run",
                "--run-root",
                "/tmp/root",
            ]
        )
    run_dir = tmp_path / "run"
    _config, fingerprint = prepare_run_config(
        run_dir,
        run_inputs("lexical_clean"),
    )
    assert fingerprint
    with pytest.raises(RunConfigMismatch):
        prepare_run_config(
            run_dir,
            run_inputs("natural_noisy"),
        )


def test_notebook_is_clean_current_and_compiled() -> None:
    path = ROOT / "notebooks/02_colab_qlora_resumable.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert notebook["metadata"]["kernelspec"]["name"] == "python3"
    assert not (ROOT / "notebooks/03_colab_qwen3_qlora.ipynb").exists()
    code_cells = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]
    code_combined = "\n".join(code_cells)
    all_sources = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    assert code_cells
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell.get("outputs", []) == []
            assert cell.get("execution_count") is None
            ast.parse("".join(cell["source"]))
    for marker in (
        "cdbee75f17c01a7cc42f958dc650907174af0554",
        "google.colab import drive",
        "files.upload",
        "colab_checkpoint_smoke.py",
        "colab_qlora_resume.py",
        "run_config.json",
        "verify_completed_run_reentry",
    ):
        assert marker in code_combined
    assert "T4" in all_sources and "Drive" in all_sources
    assert "HF_TOKEN" not in code_combined
    assert "github.com" not in code_combined
    assert "git clone" not in code_combined


def test_notebook_hash_matches_built_bundle() -> None:
    notebook = json.loads(
        (ROOT / "notebooks/02_colab_qlora_resumable.ipynb").read_text(
            encoding="utf-8"
        )
    )
    code = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    summary = json.loads(
        (ROOT / "output/colab/preparation_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["bundle_zip_sha256"] in code
    assert summary["checkpoint_format"].startswith("Transformers Trainer 5.22.1")


def test_bundle_contains_runner_and_keeps_scientific_bytes() -> None:
    bundle = ROOT / "output/colab/triviaqa_colab_bundle"
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads(
        (ROOT / "output/colab/preparation_summary.json").read_text(encoding="utf-8")
    )
    assert sha256_file(ROOT / "output/colab/triviaqa_colab_bundle.zip") == (
        summary["bundle_zip_sha256"]
    )
    with zipfile.ZipFile(ROOT / "output/colab/triviaqa_colab_bundle.zip") as archive:
        assert set(manifest["portable_files"]) <= set(archive.namelist())
    assert set(manifest["portable_files"]) == {
        "colab_qlora_resume.py",
        "colab_checkpoint_smoke.py",
    }
    for relative, expected in SCIENTIFIC_HASHES.items():
        assert sha256_file(bundle / relative) == expected
        assert manifest["files"][relative] == expected
    for name in manifest["portable_files"]:
        assert sha256_file(bundle / name) == manifest["files"][name]
    for source in (
        "colab_qlora_resume.py",
        "colab_checkpoint_smoke.py",
    ):
        assert sha256_file(ROOT / "scripts" / source) == sha256_file(bundle / source)


def test_runner_uses_native_trainer_contract() -> None:
    source = (ROOT / "scripts/colab_qlora_resume.py").read_text(encoding="utf-8")
    for marker in (
        "from transformers import Trainer, TrainingArguments",
        "save_only_model=False",
        "ignore_data_skip=False",
        'optim="adamw_torch"',
        "save_total_limit=None",
        "GradScalerKwargs(init_scale=AMP_INITIAL_SCALE)",
        "trainer.train(",
        "step_was_skipped",
    ):
        assert marker in source
    for forbidden in (
        "scaler.step(optimizer",
        "optimizer.zero_grad(",
        "optimizer.step()",
    ):
        assert forbidden not in source
    assert source.index("verify_persistent_run_dir(args.run_dir)") < source.index(
        "prepare_run_config(run_dir, inputs)"
    )
    assert source.index("receipt = checkpointed_stop_receipt(") < source.index(
        "trainer.train("
    )


def test_first_test_and_pilot_profiles_are_separate() -> None:
    source = (ROOT / "scripts/colab_qlora_resume.py").read_text(encoding="utf-8")
    for marker in (
        '"gradient_accumulation": 1',
        '"gradient_accumulation": 8',
        '"train_examples": 2',
        '"train_examples": 1_000',
        '"eval_questions": 5',
        '"eval_questions": 100',
        '"save_every": 1',
        '"save_every": 5',
    ):
        assert marker in source

