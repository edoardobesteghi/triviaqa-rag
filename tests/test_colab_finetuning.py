from __future__ import annotations

import ast
import json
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


