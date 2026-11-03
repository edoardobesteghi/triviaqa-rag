from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import zipfile
from pathlib import Path

import pytest

from triviaqa_rag.colab_finetuning import (
    CheckpointMismatch,
    ColabPreparationError,
    SequenceBudgetError,
    apply_chat_template_ids,
    build_answer_only_tokenization,
    read_jsonl,
    build_validation_prompt,
    checkpoint_fingerprint,
    make_padded_batch,
    require_checkpoint_compatible,
    safe_archive_member_name,
    safe_extract_zip,
    select_training_questions,
    validate_split_selection,
)


ROOT = Path(__file__).resolve().parents[1]


def question(qid: str, text: str = "Who wrote the notes?") -> dict:
    return {
        "QuestionId": qid,
        "QuestionText": text,
        "Answer": {
            "Value": "Ada Lovelace",
            "NormalizedAliases": ["ada lovelace", "augusta ada king"],
            "HumanAnswers": [],
        },
        "EntityPages": [
            {"Filename": "Ada_Lovelace.txt", "Title": "Ada Lovelace"}
        ],
        "SearchResults": [],
    }


def test_training_selection_is_deterministic_and_order_independent() -> None:
    questions = [question(f"q-{index}") for index in range(50)]
    first = select_training_questions(questions, limit=10, seed=42)
    second = select_training_questions(list(reversed(questions)), limit=10, seed=42)
    assert [item["QuestionId"] for item in first] == [
        item["QuestionId"] for item in second
    ]
    assert len({item["QuestionId"] for item in first}) == 10


def test_validation_slice_is_original_order_and_disjoint() -> None:
    validation = [question(f"v-{index}") for index in range(120)]
    training = [question(f"t-{index}") for index in range(20)]
    development, selected_train = validate_split_selection(
        validation,
        training,
        validation_offset=0,
        validation_limit=100,
    )
    assert [item["QuestionId"] for item in development] == [
        f"v-{index}" for index in range(100)
    ]
    assert selected_train == training
    assert not ({item["QuestionId"] for item in development} & {
        item["QuestionId"] for item in selected_train
    })


def test_eval_prompt_does_not_change_when_labels_change() -> None:
    base = question("same-id")
    altered = json.loads(json.dumps(base))
    altered["Answer"] = {
        "Value": "Different answer",
        "NormalizedAliases": ["different answer"],
        "HumanAnswers": [],
    }
    documents = {
        "Ada_Lovelace.txt": (
            "Ada Lovelace wrote notes for the Analytical Engine. "
            "The text is long enough to form a deterministic chunk."
        )
    }

    first_prompt, _ = build_validation_prompt(base, 0, documents)
    second_prompt, _ = build_validation_prompt(altered, 0, documents)

    assert first_prompt["messages"] == second_prompt["messages"]
    assert first_prompt["supplied_chunk_ids"] == second_prompt["supplied_chunk_ids"]
    assert first_prompt["prompt_sha256"] == second_prompt["prompt_sha256"]


class FakeTokenizer:
    eos_token_id = 99

    def apply_chat_template(
        self,
        messages: list[dict],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> dict:
        assert tokenize is True
        prompt = [101, 102, 103, 104]
        if add_generation_prompt:
            return {"input_ids": prompt}
        target = messages[-1]["content"]
        answer_tokens = [ord(character) % 50_000 + 10 for character in target]
        return {"input_ids": prompt + answer_tokens + [99]}


def test_answer_only_tokenization_masks_prompt_and_supervises_eos() -> None:
    encoded = build_answer_only_tokenization(
        FakeTokenizer(),
        [{"role": "user", "content": "Question?"}],
        "Ada",
        max_length=100,
    )
    assert encoded["labels"][:4] == [-100] * 4
    assert all(label != -100 for label in encoded["labels"][4:])
    assert encoded["labels"][-1] == 99


class EosNewlineTokenizer(FakeTokenizer):
    def apply_chat_template(
        self,
        messages: list[dict],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> dict:
        encoded = super().apply_chat_template(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
        )
        if add_generation_prompt:
            return encoded
        return {"input_ids": encoded["input_ids"] + [198]}


def test_answer_only_tokenization_trims_after_assistant_eos() -> None:
    encoded = build_answer_only_tokenization(
        EosNewlineTokenizer(),
        [{"role": "user", "content": "Question?"}],
        "Ada",
    )
    assert encoded["input_ids"][-1] == 99
    assert 198 not in encoded["input_ids"]
    assert encoded["labels"][-1] == 99


def test_batch_encoding_ids_are_unwrapped() -> None:
    tokenizer = FakeTokenizer()
    ids = apply_chat_template_ids(
        tokenizer,
        [{"role": "user", "content": "Question?"}],
        add_generation_prompt=True,
    )
    assert ids == [101, 102, 103, 104]


def test_budget_error_is_narrow_and_explicit() -> None:
    with pytest.raises(SequenceBudgetError):
        build_answer_only_tokenization(
            FakeTokenizer(),
            [{"role": "user", "content": "Question?"}],
            "Ada",
            max_length=3,
        )


def test_padding_masks_padding_labels() -> None:
    features = [
        {
            "input_ids": [1, 2, 3],
            "attention_mask": [1, 1, 1],
            "labels": [-100, 2, 3],
        },
        {
            "input_ids": [1, 2],
            "attention_mask": [1, 1],
            "labels": [-100, 2],
        },
    ]
    batch = make_padded_batch(features, pad_token_id=0)
    assert batch["input_ids"] == [[1, 2, 3], [1, 2, 0]]
    assert batch["attention_mask"] == [[1, 1, 1], [1, 1, 0]]
    assert batch["labels"] == [[-100, 2, 3], [-100, 2, -100]]


@pytest.mark.parametrize(
    "name",
    ["../outside.txt", "/absolute.txt", "evidence/../../outside.txt"],
)
def test_archive_member_rejects_traversal(name: str) -> None:
    with pytest.raises(ColabPreparationError, match="unsafe"):
        safe_archive_member_name(name)


def test_safe_zip_rejects_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "bundle.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("../escape.txt", "no")
    with pytest.raises(ColabPreparationError, match="unsafe"):
        safe_extract_zip(archive, tmp_path / "extracted")
    assert not (tmp_path / "escape.txt").exists()


def test_checkpoint_rejects_changed_data_or_revision() -> None:
    current = {
        "bundle_sha256": "bundle",
        "model_id": "model",
        "model_revision": "revision-a",
        "package_versions": {"transformers": "5.22.1"},
        "arm": "natural_noisy",
        "seed": 42,
        "train_ids_sha256": "ids",
        "protocol_sha256": "protocol",
        "settings": {"learning_rate": 0.0002},
    }
    fingerprint = checkpoint_fingerprint(current)
    assert require_checkpoint_compatible({"fingerprint": fingerprint}, current) == fingerprint
    changed = dict(current)
    changed["model_revision"] = "revision-b"
    with pytest.raises(CheckpointMismatch):
        require_checkpoint_compatible({"fingerprint": fingerprint}, changed)


def test_colab_helper_is_standalone_and_portable() -> None:
    path = ROOT / "triviaqa_rag/colab_finetuning.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    relative_imports = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.level > 0
    ]
    assert relative_imports == []


def test_notebook_schema_and_code_compile_when_present() -> None:
    path = ROOT / "notebooks/03_colab_qwen3_qlora.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert notebook["metadata"]["kernelspec"]["name"] == "python3"
    code_cells = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]
    assert code_cells
    for index, source in enumerate(code_cells):
        ast.parse(source, filename=f"notebook-code-cell-{index}")
    combined = "\n".join(code_cells)
    for marker in (
        "Qwen/Qwen3-4B-Instruct-2507",
        "BitsAndBytesConfig",
        "prepare_model_for_kbit_training",
        "build_answer_only_tokenization",
        "validate_bundle",
        "checkpoint",
        "evaluate_triviaqa",
        "torch.isfinite",
        "safetensors",
    ):
        assert marker in combined
    assert "mlx" not in combined.lower()
    assert "HF_TOKEN" not in combined


def test_notebook_bundle_hash_matches_prepared_artifact() -> None:
    notebook = json.loads(
        (ROOT / "notebooks/03_colab_qwen3_qlora.ipynb").read_text(
            encoding="utf-8"
        )
    )
    code = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    match = re.search(
        r"EXPECTED_BUNDLE_ZIP_SHA256 = \(\n\s+\"([0-9a-f]{64})\"",
        code,
    )
    assert match is not None
    summary = json.loads(
        (ROOT / "output/colab/preparation_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert match.group(1) == summary["bundle_zip_sha256"]


def test_bundled_helper_matches_local_verified_helper() -> None:
    local = ROOT / "triviaqa_rag/colab_finetuning.py"
    bundled = (
        ROOT / "output/colab/triviaqa_colab_bundle/colab_finetuning.py"
    )
    assert hashlib.sha256(local.read_bytes()).digest() == hashlib.sha256(
        bundled.read_bytes()
    ).digest()


def notebook_function(name: str) -> ast.FunctionDef:
    notebook = json.loads(
        (ROOT / "notebooks/03_colab_qwen3_qlora.ipynb").read_text(
            encoding="utf-8"
        )
    )
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return node
    raise AssertionError(f"notebook function not found: {name}")


def execute_notebook_functions(names: set[str], namespace: dict) -> None:
    nodes = [notebook_function(name) for name in sorted(names)]
    module = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, "<notebook-functions>", "exec"), namespace)


def test_actual_notebook_fingerprint_round_trip() -> None:
    namespace: dict = {"checkpoint_fingerprint": checkpoint_fingerprint}
    execute_notebook_functions({"build_run_manifest_inputs"}, namespace)
    build = namespace["build_run_manifest_inputs"]
    inputs = build(
        bundle_sha256="bundle",
        protocol_sha256="protocol",
        train_ids_sha256="train-ids",
        prompt_set_sha256="prompts",
        model_id="model",
        model_revision="revision-a",
        model_config_sha256="config",
        package_versions={"transformers": "5.22.1"},
        runtime={"torch": "2.11.0", "cuda": "13.0"},
        arm="natural_noisy",
        seed=42,
        settings={"train_profile": "full_pilot"},
    )
    fingerprint = checkpoint_fingerprint(inputs)
    stored = {"fingerprint": fingerprint}
    assert require_checkpoint_compatible(stored, dict(inputs)) == fingerprint
    assert inputs["bundle_sha256"] == "bundle"
    assert inputs["protocol_sha256"] == "protocol"
    changed = dict(inputs)
    changed["model_revision"] = "revision-b"
    with pytest.raises(CheckpointMismatch):
        require_checkpoint_compatible(stored, changed)


def test_actual_notebook_resume_merge_preserves_training_state() -> None:
    namespace = {
        "CheckpointMismatch": CheckpointMismatch,
        "json": json,
    }
    execute_notebook_functions({"merge_resume_manifest"}, namespace)
    merge = namespace["merge_resume_manifest"]
    stored = {
        "fingerprint": "same",
        "training": {"optimizer_steps": 40, "last_loss": 1.25},
        "adapter": {"trainable_parameters": 123},
    }
    restored = merge(
        stored,
        "same",
        {"name": "fresh T4"},
        "2026-11-02T00:00:00Z",
    )
    assert restored["training"] == stored["training"]
    assert restored["adapter"] == stored["adapter"]
    assert restored["resume_history"][-1]["gpu"]["name"] == "fresh T4"
    with pytest.raises(CheckpointMismatch):
        merge(stored, "changed", {}, "2026-11-02T00:00:00Z")


def test_actual_notebook_profile_counts_epoch_tail() -> None:
    namespace = {"math": math}
    execute_notebook_functions(
        {
            "accumulation_sizes",
            "expected_examples_for_profile",
            "optimizer_step_target",
        },
        namespace,
    )
    sizes = namespace["accumulation_sizes"]
    target = namespace["optimizer_step_target"]
    expected = namespace["expected_examples_for_profile"]
    assert sizes(19, 8) == [(0, 8), (8, 8), (16, 3)]
    assert sizes(1_000, 8)[-1] == (992, 8)
    assert len(sizes(1_000, 8)) == 125
    assert target("pilot20", 1_000, 8) == 20
    assert target("full_pilot", 1_000, 8) == 125
    assert target("full_pilot", 995, 8) == 125
    assert expected("pilot20", 20, 8, 1_000) == 160
    assert expected("full_pilot", 125, 8, 1_000) == 1_000
    assert expected("full_pilot", 125, 8, 995) == 995


def test_actual_notebook_torch_identity_guard() -> None:
    namespace: dict = {}
    execute_notebook_functions({"verify_torch_identity"}, namespace)
    verify = namespace["verify_torch_identity"]
    before = {"version": "2.11.0", "cuda": "13.0", "file": "torch.py"}
    after = {
        "version": "2.11.0",
        "loaded_version": "2.11.0",
        "cuda": "13.0",
        "file": "torch.py",
        "same_loaded_module": True,
    }
    verify(before, after)
    after["version"] = "2.12.0"
    with pytest.raises(RuntimeError, match="changed the CUDA PyTorch environment"):
        verify(before, after)


def test_actual_notebook_manifest_verification_precedes_import(
    tmp_path: Path,
) -> None:
    namespace = {"json": json, "sha256_file": lambda path: hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()}
    execute_notebook_functions({"verify_extracted_manifest"}, namespace)
    verify = namespace["verify_extracted_manifest"]
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    payload = bundle / "data.txt"
    payload.write_text("verified", encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "files": {"data.txt": hashlib.sha256(payload.read_bytes()).hexdigest()},
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert verify(bundle)["files"]["data.txt"] == manifest["files"]["data.txt"]
    payload.write_text("changed", encoding="utf-8")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        verify(bundle)


def test_notebook_uses_canonical_peft_and_restore_contract() -> None:
    notebook = json.loads(
        (ROOT / "notebooks/03_colab_qwen3_qlora.ipynb").read_text(
            encoding="utf-8"
        )
    )
    code = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    for marker in (
        "get_peft_model_state_dict",
        "set_peft_model_state_dict",
        "Adapter tensor did not round-trip",
        "run_manifest = merge_resume_manifest(",
        "RESTORE_RUN_DIR",
        "No checkpoint exists yet",
        "Torch identity preserved",
        "Always discard any prior extraction",
        "if module_name == \"colab_finetuning\"",
    ):
        assert marker in code
    assert "model.state_dict().items()\n            if \"lora_\" in name" not in code
    assert code.index("verify_extracted_manifest") < code.index(
        "from colab_finetuning import"
    )


def test_real_qwen_tokenizer_fits_all_shipped_examples() -> None:
    transformers = pytest.importorskip("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        ROOT / "output/colab/triviaqa_colab_bundle/tokenizer",
        trust_remote_code=False,
        use_fast=True,
    )
    bundle = ROOT / "output/colab/triviaqa_colab_bundle"
    prompts = read_jsonl(bundle / "validation_prompts.jsonl")
    training = read_jsonl(bundle / "train_examples.jsonl")
    for row in prompts:
        observed = len(
            apply_chat_template_ids(
                tokenizer,
                row["messages"],
                add_generation_prompt=True,
            )
        )
        assert observed == row["input_tokens"]
        assert observed <= 1512
    for row in training:
        for arm in ("noisy", "clean"):
            encoded = build_answer_only_tokenization(
                tokenizer,
                row[f"{arm}_messages"],
                row["target"],
                max_length=1536,
            )
            assert len(encoded["input_ids"]) == row[f"{arm}_input_tokens"]
            assert sum(label != -100 for label in encoded["labels"]) == row[
                f"{arm}_answer_label_tokens"
            ]
            assert encoded["input_ids"][-1] == tokenizer.eos_token_id


def test_notebook_dependency_check_scopes_and_validates_transitive_requirements():
    from importlib.metadata import PackageNotFoundError
    namespace = {}
    execute_notebook_functions({"verify_training_dependencies"}, namespace)
    verify = namespace["verify_training_dependencies"]

    class Packages:
        versions = {"training": "1", "shared": "2", "extra": "1", "unrelated": "1"}
        requirements = {
            "training": ['shared[fast]>=2', 'absent; python_version < "2"'],
            "shared": ['extra>=1; extra == "fast"'],
            "unrelated": ['missing>=9'],
        }
        @classmethod
        def version(cls, name):
            if name not in cls.versions:
                raise PackageNotFoundError(name)
            return cls.versions[name]
        @classmethod
        def requires(cls, name):
            return cls.requirements.get(name, [])
    Packages.PackageNotFoundError = PackageNotFoundError
    assert verify(["training"], Packages) == ["extra", "shared", "training"]
    Packages.versions["extra"] = "0.5"
    with pytest.raises(RuntimeError, match="shared requires extra"):
        verify(["training"], Packages)
    del Packages.versions["extra"]
    with pytest.raises(RuntimeError, match="missing"):
        verify(["training"], Packages)
