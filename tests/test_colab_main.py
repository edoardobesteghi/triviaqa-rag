from __future__ import annotations

import copy
import ast
import csv
import json
import os
import subprocess
import sys
import types
import zipfile
from pathlib import Path
from contextlib import nullcontext

import pytest

import triviaqa_rag.colab_main_5000 as main5000
import scripts.colab_qlora_main as main_runner
from scripts.colab_qlora_main import (
    COMPLETE_FILES,
    EVAL_VERSIONS,
    PAIR_VERSIONS,
    MainRunError,
    as_pair_role,
    combine_course_test_analyses,
    evaluate_version,
    load_verified_adapter,
    main_inputs,
    read_predictions,
    tokenized_training_rows,
    validate_final_training_progress,
    validate_bundle,
    verify_main_completion,
    verify_pilot_adapter,
    write_course_test_tables,
)
from triviaqa_rag.colab_finetuning import (
    ColabPreparationError,
    atomic_write_json,
    stable_hash,
)
from triviaqa_rag.colab_main import (
    CONDITIONS,
    MainPreparationError,
    audit_artifact_exposure,
    build_evaluation_prompts,
    normalize_question_text,
    select_main_splits,
)
from triviaqa_rag.colab_main_analysis import (
    MainAnalysisError,
    analyze_main_results,
    paired_bootstrap,
)
from triviaqa_rag.colab_main_5000 import (
    EvidenceConstructionError,
    _distinct_evidence,
    _support_position,
    build_supported_training_example,
    rank_training_candidates,
)


ROOT = Path(__file__).resolve().parents[1]


def question(qid: str, text: str, answer: str = "answer") -> dict:
    return {
        "QuestionId": qid,
        "QuestionText": text,
        "Answer": {
            "Value": answer,
            "NormalizedAliases": [answer.casefold()],
            "HumanAnswers": [],
        },
        "EntityPages": [{"Filename": f"{qid}.txt", "Title": qid}],
        "SearchResults": [],
    }


def test_exposure_inventory_reads_json_jsonl_and_csv(tmp_path: Path) -> None:
    project = tmp_path / "project"
    runs = project / "outputs/runs"
    runs.mkdir(parents=True)
    (runs / "manifest.json").write_text(
        json.dumps({"selected": ["v_1"]}),
        encoding="utf-8",
    )
    (runs / "rows.jsonl").write_text(
        json.dumps({"question_id": "v_2"}) + "\n",
        encoding="utf-8",
    )
    (runs / "table.csv").write_text("question_id\nv_3\n", encoding="utf-8")
    validation = [question(f"v_{index}", f"validation {index}") for index in range(1, 5)]
    test = [question("t_1", "test")]
    audit = audit_artifact_exposure(project, validation, test)
    assert audit["validation_exposure_ids"] == ["v_1", "v_2", "v_3"]
    assert audit["artifact_count"] == 3
    assert audit["raw_split_files_treated_as_exposure"] is False


def test_split_selection_excludes_exposure_and_training_text_duplicates() -> None:
    training = [
        question(f"t_{index}", f"training question {index}")
        for index in range(10_000)
    ]
    validation = [
        question(f"v_{index}", f"validation question {index}")
        for index in range(2_402)
    ]
    validation[1_410] = question(
        validation[1_410]["QuestionId"],
        normalize_question_text("TRAINING QUESTION 9999"),
    )
    exposure = {
        "validation_exposure_ids": [validation[1_401]["QuestionId"]],
    }
    selected = select_main_splits(training, validation, [question("test_1", "test")], exposure)
    selected_positions = [row["source_position"] for row in selected["reserve_entries"]]
    assert selected_positions[0] == 1_400
    assert 1_401 not in selected_positions
    assert selected["exclusion_counts"]["normalized_training_text_duplicate"] == 1
    assert selected["exclusion_counts"]["observed_in_local_artifacts"] == 1
    assert len(selected["reserve_ids"]) == 1_000
    assert min(selected_positions) >= 1_400


def test_split_selection_fails_when_too_few_reserve_ids() -> None:
    training = [question(f"t_{index}", "duplicate") for index in range(10_000)]
    validation = [
        question(f"v_{index}", "duplicate") for index in range(2_400)
    ]
    with pytest.raises(MainPreparationError, match="only 0 eligible"):
        select_main_splits(
            training,
            validation,
            [question("test_1", "test")],
            {"validation_exposure_ids": []},
        )


class ShortTokenizer:
    eos_token_id = 3

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        if tokenize:
            return {"input_ids": list(range(1, 11 + len(messages)))}
        return "\n".join(message["content"] for message in messages)


def test_evaluation_conditions_have_shared_prompt_records() -> None:
    item = question("v_1", "Who wrote the notes?", "Ada Lovelace")
    prompts, retrieval = build_evaluation_prompts(
        item,
        1_400,
        "validation",
        {
            "v_1.txt": (
                "Ada Lovelace wrote the notes for the Analytical Engine. "
                "The note describes a method for calculating Bernoulli numbers."
            )
        },
        ShortTokenizer(),
    )
    assert [row["condition"] for row in prompts] == list(CONDITIONS)
    assert prompts[0]["supplied_chunk_ids"] == []
    assert prompts[1]["condition_uses_gold_for_context"] is False
    assert prompts[2]["condition_uses_gold_for_context"] is True
    assert prompts[2]["oracle_available"] is True
    assert len({row["prompt_sha256"] for row in prompts}) == 2
    assert prompts[1]["prompt_sha256"] == prompts[2]["prompt_sha256"]
    assert retrieval["source_index"] == 1_400


def prediction_rows(version: str, predictions: list[str]) -> list[dict]:
    rows = []
    for index, prediction in enumerate(predictions):
        for condition in CONDITIONS:
            rows.append(
                {
                    "schema_version": 1,
                    "question_id": f"v_{index}",
                    "source_index": index,
                    "condition": condition,
                    "version": version,
                    "prediction": prediction,
                    "prediction_raw": prediction,
                    "prompt_sha256": stable_hash(
                        {"question_id": f"v_{index}", "condition": condition, "version": version}
                    ),
                    "input_tokens": 4,
                    "generated_tokens": 1,
                    "seconds": 0.1,
                    "peak_allocated_gib": 1.0,
                    "run_fingerprint": "fingerprint",
                    "error": None,
                }
            )
    return rows


def prompt_rows_for(questions: list[dict]) -> list[dict]:
    prompts = []
    for index, item in enumerate(questions):
        for condition in CONDITIONS:
            prompts.append(
                {
                    "question_id": item["QuestionId"],
                    "source_index": index,
                    "condition": condition,
                    "prompt_sha256": stable_hash(
                        {
                            "question_id": item["QuestionId"],
                            "condition": condition,
                            "version": "shared",
                        }
                    ),
                    "supplied_alias_present": condition == "rag" and index % 2 == 0,
                }
            )
    return prompts


def test_main_analysis_recomputes_metrics_and_paired_uncertainty() -> None:
    questions = [
        question(f"v_{index}", f"question {index}", answer)
        for index, answer in enumerate(("Alpha", "Beta", "Gamma", "Delta", "Epsilon"))
    ]
    answers = [
        {
            "question_id": item["QuestionId"],
            "answer_object": item["Answer"],
        }
        for item in questions
    ]
    prompts = prompt_rows_for(questions)
    base = prediction_rows("base", ["wrong", "Beta", "wrong", "wrong", "Epsilon"])
    adapted = prediction_rows("adapted", ["Alpha", "Beta", "wrong", "Delta", "Epsilon"])
    prompt_by_key = {
        (row["question_id"], row["condition"]): row for row in prompts
    }
    for row in [*base, *adapted]:
        row["prompt_sha256"] = prompt_by_key[
            (row["question_id"], row["condition"])
        ]["prompt_sha256"]
    retrieval = [
        {
            "question_id": item["QuestionId"],
            "recall": {"1": True, "5": True, "10": True},
        }
        for item in questions
    ]
    analysis = analyze_main_results(
        base_rows=base,
        adapted_rows=adapted,
        answer_rows=answers,
        prompt_rows=prompts,
        retrieval_rows=retrieval,
        bootstrap_seed=7,
        bootstrap_resamples=100,
        model_id="model",
        model_revision="revision",
        run_fingerprint="fingerprint",
    )
    assert analysis["metrics"]["base"]["rag"]["exact_match"] == 40.0
    assert analysis["metrics"]["adapted"]["rag"]["exact_match"] == 80.0
    assert analysis["deltas"]["rag"]["exact_match"] == 40.0
    assert analysis["paired"]["rag"]["exact_transitions"]["gained"] == 2
    assert analysis["paired"]["rag"]["exact_transitions"]["both_correct"] == 2
    assert analysis["retrieval"]["alias_recall_at_5"] == 1.0


def test_bootstrap_is_deterministic_and_paired() -> None:
    first = paired_bootstrap([0, 1, 0, 1], [1, 1, 0, 1], seed=11, resamples=100)
    second = paired_bootstrap([0, 1, 0, 1], [1, 1, 0, 1], seed=11, resamples=100)
    assert first == second
    assert first["delta"] == 25.0


def test_analysis_rejects_missing_condition_and_prompt_mismatch() -> None:
    questions = [question("v_1", "question", "answer")]
    answers = [
        {"question_id": "v_1", "answer_object": questions[0]["Answer"]}
    ]
    prompts = prompt_rows_for(questions)
    base = prediction_rows("base", ["wrong"])
    adapted = prediction_rows("adapted", ["answer"])
    for rows in (base, adapted):
        for row in rows:
            row["question_id"] = "v_1"
            row["prompt_sha256"] = next(
                prompt["prompt_sha256"]
                for prompt in prompts
                if prompt["condition"] == row["condition"]
            )
    base = [row for row in base if row["condition"] != "oracle"]
    with pytest.raises(MainAnalysisError, match="exact row matrix"):
        analyze_main_results(
            base_rows=base,
            adapted_rows=adapted,
            answer_rows=answers,
            prompt_rows=prompts,
            retrieval_rows=[{"question_id": "v_1", "recall": {"1": True, "5": True, "10": True}}],
            bootstrap_seed=1,
            bootstrap_resamples=10,
            model_id="model",
            model_revision="revision",
            run_fingerprint="fingerprint",
        )


def test_prediction_file_resume_rejects_duplicate_and_wrong_prompt(tmp_path: Path) -> None:
    prompts = [
        {
            "question_id": "v_1",
            "condition": condition,
            "prompt_sha256": f"hash-{condition}",
        }
        for condition in CONDITIONS
    ]
    path = tmp_path / "predictions.jsonl"
    row = {
        "question_id": "v_1",
        "condition": "rag",
        "version": "base",
        "prompt_sha256": "hash-rag",
        "run_fingerprint": "run-fingerprint",
        "error": None,
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert ("v_1", "rag") in read_predictions(
        path,
        "base",
        [prompts[1]],
        "run-fingerprint",
    )
    stale = dict(row)
    stale["run_fingerprint"] = "stale"
    path.write_text(json.dumps(stale) + "\n", encoding="utf-8")
    with pytest.raises(MainRunError, match="stale or missing run fingerprint"):
        read_predictions(path, "base", [prompts[1]], "run-fingerprint")
    missing = dict(row)
    missing.pop("run_fingerprint")
    path.write_text(json.dumps(missing) + "\n", encoding="utf-8")
    with pytest.raises(MainRunError, match="stale or missing run fingerprint"):
        read_predictions(path, "base", [prompts[1]], "run-fingerprint")
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    path.write_text(
        json.dumps(row) + "\n" + json.dumps(row) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(MainRunError, match="duplicate"):
        read_predictions(path, "base", [prompts[1]], "run-fingerprint")


def test_adapter_switch_rejects_silently_missing_peft_tensors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Tensor:
        def __init__(self, value: int):
            self.value = value

        def detach(self):
            return self

        def cpu(self):
            return self

    torch_module = types.ModuleType("torch")
    torch_module.equal = lambda left, right: left.value == right.value
    peft_module = types.ModuleType("peft")
    safetensors_module = types.ModuleType("safetensors")
    safetensors_torch = types.ModuleType("safetensors.torch")
    loaded = {"base_model.model.q_proj": Tensor(1)}
    returned = {}
    safetensors_torch.load_file = lambda _path: loaded
    peft_module.set_peft_model_state_dict = lambda _model, _state: None
    peft_module.get_peft_model_state_dict = lambda _model: returned.copy()
    monkeypatch.setitem(sys.modules, "torch", torch_module)
    monkeypatch.setitem(sys.modules, "peft", peft_module)
    monkeypatch.setitem(sys.modules, "safetensors", safetensors_module)
    monkeypatch.setitem(sys.modules, "safetensors.torch", safetensors_torch)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    returned.update(loaded)
    load_verified_adapter(object(), adapter)
    returned.clear()
    returned["different.key"] = Tensor(2)
    with pytest.raises(MainRunError, match="keys do not match"):
        load_verified_adapter(object(), adapter)


def test_evaluation_resets_peak_and_reads_each_condition_once_after_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts = []
    for index in range(2):
        for condition in CONDITIONS:
            row = {
                "question_id": f"test_{index}",
                "source_index": index,
                "condition": condition,
                "rendered_prompt": f"{index}:{condition}",
                "input_tokens": 7,
            }
            row["rendered_prompt_sha256"] = stable_hash(row["rendered_prompt"])
            row["prompt_sha256"] = stable_hash([index, condition])
            prompts.append(row)
    fingerprint = "run-fingerprint"
    for condition in CONDITIONS:
        path = tmp_path / "predictions/course_test/base" / f"{condition}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for prompt in [row for row in prompts if row["condition"] == condition]:
            rows.append(
                {
                    "question_id": prompt["question_id"],
                    "condition": condition,
                    "version": "base",
                    "prompt_sha256": prompt["prompt_sha256"],
                    "run_fingerprint": fingerprint,
                    "prediction": "answer",
                    "error": None,
                }
            )
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )

    class Model:
        config = types.SimpleNamespace(use_cache=False)

        def eval(self):
            return self

        def disable_adapter(self):
            return nullcontext()

    fake_torch = types.ModuleType("torch")
    fake_torch.inference_mode = nullcontext
    reset_calls = []
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        reset_peak_memory_stats=lambda: reset_calls.append(True),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    original_read = main_runner.read_jsonl_repair_tail
    read_calls = []

    def counted_read(path):
        read_calls.append(Path(path))
        return original_read(path)

    monkeypatch.setattr(main_runner, "read_jsonl_repair_tail", counted_read)
    rows = evaluate_version(
        model=Model(),
        tokenizer=object(),
        version="base",
        adapter_dir=None,
        label="test base",
        namespace="course_test",
        prompts=prompts,
        run_dir=tmp_path,
        fingerprint=fingerprint,
    )
    assert len(rows) == 6
    assert reset_calls == [True]
    assert len(read_calls) == 6


def test_main_inputs_use_fresh_main_lineage_and_frozen_hashes() -> None:
    bundle = {
        "zip_sha256": "a" * 64,
        "manifest": {
            "hashes": {
                "protocol": "b" * 64,
                "training_ids": "c" * 64,
                "course_test_prompts": "d" * 64,
            }
        },
        "protocol": {},
    }
    inputs = main_inputs(
        bundle=bundle,
        model_config_sha256="e" * 64,
        package_versions={"transformers": "5.22.1"},
    )
    assert inputs["settings"]["profile"] == "main_5k"
    assert inputs["settings"]["max_steps"] == 625
    assert inputs["settings"]["course_test_questions"] == 318
    assert inputs["settings"]["evaluation_versions"] == list(EVAL_VERSIONS)
    assert inputs["settings"]["lora_target_modules"] == list(
        main_runner.LORA_TARGET_MODULES
    )
    assert inputs["settings"]["training_context"] == (
        "gold_support_with_bm25_distractors"
    )
    assert inputs["settings"]["fresh_adapter_from_base"] is True
    assert inputs["train_ids_sha256"] == "c" * 64
    assert inputs["prompt_set_sha256"] == "d" * 64


def test_5k_candidate_ranking_rejects_test_and_duplicate_text() -> None:
    training = [
        question("train_1", "A unique question"),
        question("train_2", "A unique question"),
        question("train_3", "Course test question"),
        question("train_4", "Another unique question"),
    ]
    test = [question("course_1", "COURSE TEST QUESTION")]
    accepted, rejected, stats = rank_training_candidates(training, test)
    assert [row["question"]["QuestionId"] for row in accepted] == [
        training[0]["QuestionId"],
        training[3]["QuestionId"],
    ]
    assert stats["preliminary_rejection_counts"] == {
        "course_test_question_text": 1,
        "normalized_training_duplicate": 1,
    }
    assert {row["reason"] for row in rejected} == {
        "course_test_question_text",
        "normalized_training_duplicate",
    }


def test_5k_candidate_ranking_fails_on_missing_or_duplicate_ids() -> None:
    with pytest.raises(ColabPreparationError, match="missing question id"):
        rank_training_candidates([{"QuestionId": None}], [])
    duplicate = [question("train_1", "one"), question("train_1", "two")]
    with pytest.raises(ColabPreparationError, match="duplicate question ids"):
        rank_training_candidates(duplicate, [])


class EvidenceTokenizer:
    eos_token_id = 2

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize,
        add_generation_prompt,
    ):
        assert tokenize is True
        text = "\n".join(message["content"] for message in messages)
        return list(range(1, 40 + len(text) // 12))


def evidence_text(*contexts: str) -> str:
    return "\n".join(contexts)


def test_5k_evidence_requires_support_and_distractor_and_dedupes() -> None:
    item = question("train_1", "Who wrote the notes?", "Ada Lovelace")
    item["EntityPages"] = [
        {"Filename": "support.txt", "Title": "Support"},
        {"Filename": "distractor.txt", "Title": "Distractor"},
    ]
    row = build_supported_training_example(
        item,
        7_901,
        {
            "support.txt": "Ada Lovelace wrote the notes.",
            "distractor.txt": "The notes survive in a museum.",
        },
        EvidenceTokenizer(),
        max_length=100,
    )
    assert row["support_chunk_id"] == "support.txt#0"
    assert row["distractor_count"] == 1
    assert [context["role"] for context in row["contexts"]].count("support") == 1
    assert row["prompt_sha256"] == stable_hash(row["messages"])

    with pytest.raises(EvidenceConstructionError, match="support passage"):
        build_supported_training_example(
            item,
            7_901,
            {
                "support.txt": "No answer occurs here.",
                "distractor.txt": "The notes survive in a museum.",
            },
            EvidenceTokenizer(),
            max_length=100,
        )
    with pytest.raises(EvidenceConstructionError, match="alias-negative"):
        build_supported_training_example(
            item,
            7_901,
            {
                "support.txt": "Ada Lovelace wrote the notes.",
                "distractor.txt": "Ada Lovelace appears again.",
            },
            EvidenceTokenizer(),
            max_length=100,
        )
    with pytest.raises(EvidenceConstructionError, match="does not fit"):
        build_supported_training_example(
            item,
            7_901,
            {
                "support.txt": "Ada Lovelace wrote the notes.",
                "distractor.txt": "The notes survive in a museum.",
            },
            EvidenceTokenizer(),
            max_length=10,
        )


def test_5k_support_position_is_deterministic_and_balanced() -> None:
    positions = {
        _support_position(f"train_{index}", 42, 2)
        for index in range(100)
    }
    assert positions == {0, 1}
    assert _support_position("train_1", 42, 3) == _support_position(
        "train_1",
        42,
        3,
    )


class ContextBudgetTokenizer:
    eos_token_id = 2

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize,
        add_generation_prompt,
    ):
        text = "\n".join(message["content"] for message in messages)
        evidence_count = text.count("\n\n[") + (1 if "[1]" in text else 0)
        length = 50 + 20 * evidence_count
        if tokenize:
            return list(range(length))
        return text


def test_5k_token_fit_drops_lowest_priority_distractors_first() -> None:
    item = question("train_1", "Who wrote the notes?", "Ada Lovelace")
    filenames = ["support.txt"] + [f"distractor_{index}.txt" for index in range(4)]
    item["EntityPages"] = [
        {"Filename": filename, "Title": filename}
        for filename in filenames
    ]
    documents = {
        "support.txt": "Ada Lovelace wrote the notes.",
        **{
            filename: f"Unrelated museum catalogue {index}."
            for index, filename in enumerate(filenames[1:])
        },
    }
    row = build_supported_training_example(
        item,
        7_901,
        documents,
        ContextBudgetTokenizer(),
        max_length=140,
    )
    assert row["available_distractor_count"] == 4
    assert 1 <= row["distractor_count"] < row["available_distractor_count"]
    assert any(context["role"] == "support" for context in row["contexts"])


def test_5k_bm25_rank_preserves_original_position_after_deduplication() -> None:
    from triviaqa_rag.colab_finetuning import Chunk, RankedChunk

    def chunk(chunk_id: str, text: str) -> Chunk:
        return Chunk(
            filename="question.txt",
            title="Question",
            doc_source="test",
            doc_index=0,
            chunk_index=chunk_id,
            start_word=0,
            end_word=1,
            text=text,
        )

    distractor = chunk("1", "An unrelated museum sentence.")
    support = chunk("2", "Ada Lovelace is present.")
    selected = _distinct_evidence(
        [
            RankedChunk(distractor, 9.0),
            RankedChunk(distractor, 8.0),
            RankedChunk(support, 7.0),
        ],
        ["Ada Lovelace"],
    )
    assert selected is not None
    supports, distractors = selected
    assert supports[0]["rank"] == 3
    assert distractors[0]["rank"] == 1


def test_5k_training_refills_after_an_evidence_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidates = [
        {"question": question(f"train_{index}", f"question {index}"), "training_rank": index}
        for index in range(1, 4)
    ]
    monkeypatch.setattr(main5000, "TRAIN_LIMIT", 1)
    monkeypatch.setattr(
        main5000,
        "load_selected_documents",
        lambda _archive, _questions: {},
    )

    def build(question_row, source_index, _documents, _tokenizer):
        if question_row["QuestionId"] == "train_1":
            raise EvidenceConstructionError("synthetic rejection")
        return {
            "question_id": question_row["QuestionId"],
            "source_index": source_index,
        }

    monkeypatch.setattr(main5000, "build_supported_training_example", build)
    accepted, rejected, stats = main5000._build_training_rows(
        archive_path=Path("unused"),
        candidates=candidates,
        source_index_by_id={f"train_{index}": 7_900 + index for index in range(1, 4)},
        course_test=[],
        tokenizer=None,
    )
    assert [row["question_id"] for row in accepted] == ["train_2"]
    assert len(rejected) == 1
    assert stats["evidence_rejected"] == 1
    assert stats["loaded_candidate_pool"] == 3
    assert stats["candidates_examined"] == 2


def test_5k_rag_context_is_invariant_to_alias_mutation() -> None:
    item = question("course_1", "Who wrote the notes?", "Ada Lovelace")
    item["EntityPages"] = [{"Filename": "course_1.txt", "Title": "Notes"}]
    documents = {
        "course_1.txt": (
            "Ada Lovelace wrote the notes. "
            "An unrelated paragraph describes the museum catalogue."
        )
    }
    original, _ = build_evaluation_prompts(
        item,
        0,
        "test",
        documents,
        ShortTokenizer(),
    )
    changed_item = copy.deepcopy(item)
    changed_item["Answer"]["NormalizedAliases"] = ["unrelated"]
    changed_item["Answer"]["HumanAnswers"] = ["unrelated"]
    changed, _ = build_evaluation_prompts(
        changed_item,
        0,
        "test",
        documents,
        ShortTokenizer(),
    )
    original_rag = next(row for row in original if row["condition"] == "rag")
    changed_rag = next(row for row in changed if row["condition"] == "rag")
    assert original_rag["messages"] == changed_rag["messages"]
    assert original_rag["prompt_sha256"] == changed_rag["prompt_sha256"]


def test_three_version_analysis_writes_all_pairwise_rows(
    tmp_path: Path,
) -> None:
    questions = [question("course_1", "question", "answer")]
    answers = [
        {"question_id": "course_1", "answer_object": questions[0]["Answer"]}
    ]
    prompts = prompt_rows_for(questions)
    versions = {}
    for version, prediction in (
        ("base", "wrong"),
        ("pilot_1k", "answer"),
        ("main_5k", "wrong"),
    ):
        rows = prediction_rows("base", [prediction])
        for row in rows:
            row["version"] = version
            row["question_id"] = "course_1"
            row["prompt_sha256"] = next(
                prompt["prompt_sha256"]
                for prompt in prompts
                if prompt["condition"] == row["condition"]
            )
        versions[version] = rows
    retrieval = [
        {
            "question_id": "course_1",
            "recall": {"1": True, "5": True, "10": True},
        }
    ]

    def pair(left: str, right: str) -> dict:
        return analyze_main_results(
            base_rows=as_pair_role(versions[left], "base"),
            adapted_rows=as_pair_role(versions[right], "adapted"),
            answer_rows=answers,
            prompt_rows=prompts,
            retrieval_rows=retrieval,
            bootstrap_seed=7,
            bootstrap_resamples=10,
            model_id="model",
            model_revision="revision",
            run_fingerprint="fingerprint",
        )

    combined = combine_course_test_analyses(
        analyses={
            "base_vs_pilot_1k": pair("base", "pilot_1k"),
            "base_vs_main_5k": pair("base", "main_5k"),
            "pilot_vs_main_5k": pair("pilot_1k", "main_5k"),
        },
        retrieval_metrics=pair("base", "pilot_1k")["retrieval"],
        fingerprint="fingerprint",
    )
    assert combined["versions"] == ["base", "pilot_1k", "main_5k"]
    assert combined["version_metrics"]["pilot_1k"]["rag"]["exact_match"] == 100.0
    assert set(combined["pairwise"]) == {
        "base_vs_pilot_1k",
        "base_vs_main_5k",
        "pilot_vs_main_5k",
    }
    write_course_test_tables(
        tmp_path,
        analysis=combined,
        rows_by_version=versions,
    )
    with (tmp_path / "course_test_paired.csv").open(
        newline="",
        encoding="utf-8",
    ) as handle:
        paired_rows = list(csv.DictReader(handle))
    with (tmp_path / "course_test_metrics.csv").open(
        newline="",
        encoding="utf-8",
    ) as handle:
        metric_rows = list(csv.DictReader(handle))
    assert len(paired_rows) == 9
    assert len(metric_rows) == 9
    assert {row["pair"] for row in paired_rows} == set(PAIR_VERSIONS)
    assert {
        (row["left_version"], row["right_version"])
        for row in paired_rows
    } == set(PAIR_VERSIONS.values())
    assert {row["condition"] for row in paired_rows} == set(CONDITIONS)
    assert {row["version"] for row in metric_rows} == set(EVAL_VERSIONS)


def test_actual_5k_bundle_has_required_data_and_hash_links(
    published_main_bundle: Path,
) -> None:
    output = ROOT / "output/colab-main-5000"
    bundle_dir = published_main_bundle
    zip_path = output / "triviaqa_colab_main_5000_bundle.zip"
    summary = json.loads(
        (output / "preparation_summary.json").read_text(encoding="utf-8")
    )
    bundle = validate_bundle(bundle_dir, zip_path)
    assert bundle["zip_sha256"] == summary["bundle_zip_sha256"]
    assert len(bundle["training"]) == 5_000
    prompts = [
        json.loads(line)
        for line in (bundle_dir / "course_test_prompts.jsonl")
        .read_text(encoding="utf-8")
        .split("\n")
        if line
    ]
    answers = [
        json.loads(line)
        for line in (bundle_dir / "course_test_answers.jsonl")
        .read_text(encoding="utf-8")
        .split("\n")
        if line
    ]
    assert len(prompts) == 954
    assert len(answers) == 318
    assert {row["question_id"] for row in answers} == {
        row["question_id"] for row in prompts
    }
    assert len(answers) * len(CONDITIONS) * len(EVAL_VERSIONS) == 2_862
    assert all(
        row["rendered_prompt_sha256"] == stable_hash(row["rendered_prompt"])
        for row in prompts
    )
    assert bundle["manifest"]["hashes"]["training_ids"] == main_inputs(
        bundle=bundle,
        model_config_sha256="a" * 64,
        package_versions={"transformers": "5.22.1"},
    )["train_ids_sha256"]
    assert summary["bundle_zip_sha256"] in (
        ROOT / "notebooks/03_colab_qlora_main.ipynb"
    ).read_text(encoding="utf-8")
    portable_sources = {
        "colab_qlora_main.py": ROOT / "scripts/colab_qlora_main.py",
        "colab_main_analysis.py": ROOT / "triviaqa_rag/colab_main_analysis.py",
        "colab_qlora_resume.py": ROOT / "scripts/colab_qlora_resume.py",
    }
    from triviaqa_rag.colab_finetuning import sha256_file

    for name, source in portable_sources.items():
        assert sha256_file(bundle_dir / name) == sha256_file(source)
    with zipfile.ZipFile(zip_path) as archive:
        file_members = {
            info.filename
            for info in archive.infolist()
            if not info.is_dir()
        }
        assert file_members == {*bundle["manifest"]["files"], "manifest.json"}
    isolated = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os, pathlib, colab_main_analysis, colab_qlora_main; "
                "root=pathlib.Path(os.environ['BUNDLE_DIR']).resolve(); "
                "assert pathlib.Path(colab_main_analysis.__file__).resolve().parent == root; "
                "assert pathlib.Path(colab_qlora_main.__file__).resolve().parent == root; "
                "print(colab_main_analysis.CONDITIONS)"
            ),
        ],
        cwd=bundle_dir.parent,
        env={
            **os.environ,
            "BUNDLE_DIR": str(bundle_dir),
            "PYTHONPATH": str(bundle_dir),
        },
        text=True,
        capture_output=True,
    )
    assert isolated.returncode == 0, isolated.stderr
    assert "closed_book" in isolated.stdout


def test_pilot_adapter_missing_fails_before_use(tmp_path: Path) -> None:
    with pytest.raises(MainRunError, match="missing"):
        verify_pilot_adapter(tmp_path / "absent-pilot")


def test_pilot_adapter_verification_checks_known_hashes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from triviaqa_rag.colab_finetuning import sha256_file

    pilot = tmp_path / main_runner.PILOT_RUN_NAME
    adapter = pilot / "adapter"
    adapter.mkdir(parents=True)
    model_path = adapter / "adapter_model.safetensors"
    config_path = adapter / "adapter_config.json"
    model_path.write_bytes(b"model")
    atomic_write_json(
        config_path,
        {
            "base_model_name_or_path": main_runner.MODEL_ID,
            "r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "target_modules": list(main_runner.LORA_TARGET_MODULES),
        },
    )
    atomic_write_json(
        pilot / "run_config.json",
        {
            "fingerprint": main_runner.PILOT_RUN_FINGERPRINT,
            "fingerprint_inputs": {
                "model_revision": main_runner.MODEL_REVISION,
                "settings": {
                    "profile": "pilot",
                    "selected_train_examples": 1_000,
                    "max_steps": 125,
                },
            },
        },
    )
    monkeypatch.setattr(
        main_runner,
        "PILOT_ADAPTER_CONFIG_SHA256",
        sha256_file(config_path),
    )
    monkeypatch.setattr(
        main_runner,
        "PILOT_ADAPTER_MODEL_SHA256",
        sha256_file(model_path),
    )
    checkpoint = pilot / "checkpoints/checkpoint-125"
    checkpoint.mkdir(parents=True)
    monkeypatch.setattr(
        main_runner,
        "verify_complete_run",
        lambda _run_dir, _fingerprint: {"completed_at_utc": "now"},
    )
    monkeypatch.setattr(
        main_runner,
        "select_checkpoint",
        lambda *_args, **_kwargs: (
            {"step": 125, "path": str(checkpoint), "progress": {}},
            [],
        ),
    )
    receipt = verify_pilot_adapter(pilot)
    assert receipt["adapter_model_sha256"] == sha256_file(model_path)
    assert receipt["final_checkpoint"] == str(checkpoint)


def test_main_completion_requires_linked_training_adapter_and_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from triviaqa_rag.colab_finetuning import sha256_file

    fingerprint = "f" * 64
    monkeypatch.setattr(main_runner, "COMPLETE_FILES", ("artifact.txt",))
    monkeypatch.setattr(main_runner, "EVAL_QUESTIONS", 1)
    checkpoint = tmp_path / "checkpoints/checkpoint-625"
    checkpoint.mkdir(parents=True)
    (tmp_path / "artifact.txt").write_text("artifact", encoding="utf-8")
    (tmp_path / "adapter").mkdir()
    (tmp_path / "adapter/adapter_model.safetensors").write_bytes(b"adapter")
    (tmp_path / "adapter/adapter_config.json").write_text("{}\n", encoding="utf-8")
    atomic_write_json(
        tmp_path / "adapter_manifest.json",
        {
            "fingerprint": fingerprint,
            "source_checkpoint": str(checkpoint),
            "adapter_model_sha256": sha256_file(
                tmp_path / "adapter/adapter_model.safetensors"
            ),
            "adapter_config_sha256": sha256_file(
                tmp_path / "adapter/adapter_config.json"
            ),
        },
    )
    for version in main_runner.EVAL_VERSIONS:
        for condition in CONDITIONS:
            path = (
                tmp_path
                / "predictions/course_test"
                / version
                / f"{condition}.jsonl"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {
                        "question_id": "course_1",
                        "condition": condition,
                        "version": version,
                        "run_fingerprint": fingerprint,
                        "error": None,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
    atomic_write_json(
        tmp_path / "metrics/training.json",
        {
            "run_fingerprint": fingerprint,
            "global_steps": 625,
            "successful_updates": 624,
            "skipped_updates": 1,
        },
    )
    atomic_write_json(
        tmp_path / "course_test_analysis.json",
        {
            "run_fingerprint": fingerprint,
            "model_id": main_runner.MODEL_ID,
            "model_revision": main_runner.MODEL_REVISION,
            "arm": "gold_support_with_bm25_distractors",
            "versions": list(EVAL_VERSIONS),
        },
    )
    atomic_write_json(
        tmp_path / "MAIN_COMPLETE.json",
        {
            "status": "complete",
            "fingerprint": fingerprint,
            "completed_at_utc": "now",
            "files": {"artifact.txt": sha256_file(tmp_path / "artifact.txt")},
        },
    )
    monkeypatch.setattr(
        main_runner,
        "select_checkpoint",
        lambda *_args, **_kwargs: (
            {
                "step": 625,
                "path": str(checkpoint),
                "progress": {"successful_updates": 624, "skipped_updates": 1},
            },
            [],
        ),
    )
    receipt = verify_main_completion(tmp_path, fingerprint=fingerprint)
    assert receipt["successful_updates"] == 624
    assert receipt["skipped_updates"] == 1
    metrics_path = tmp_path / "metrics/training.json"
    training = json.loads(metrics_path.read_text())
    training["successful_updates"] = 625
    atomic_write_json(metrics_path, training)
    with pytest.raises(MainRunError, match="progress mismatch"):
        verify_main_completion(tmp_path, fingerprint=fingerprint)


def test_5k_notebook_is_clean_and_wired_to_full_comparison() -> None:
    path = ROOT / "notebooks/03_colab_qlora_main.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert notebook["nbformat_minor"] >= 4
    assert len({c["id"] for c in notebook["cells"]}) == len(notebook["cells"])
    code_cells = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]
    assert code_cells
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
            ast.parse("".join(cell["source"]))
    source = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    for marker in (
        "EXPECTED_BUNDLE_ZIP_SHA256",
        "triviaqa_colab_main_5000_bundle.zip",
        "google.colab import drive",
        "drive.mount",
        "is_mount",
        'RUN_NAME = "qwen3-4b-instruct-2507-nf4-fp16-main-5k-balanced-evidence-v1"',
        "RUN_DIR = RUN_ROOT / RUN_NAME",
        '"--run-dir", str(RUN_DIR)',
        "verify_main_completion",
        "318 * 3 * 3",
        'path != manifest_path',
    ):
        assert marker in source
    for forbidden in (
        "HF_TOKEN",
        "github.com",
        "git clone",
        "--course-test",
        "colab_checkpoint_smoke.py",
        "reserve_prompts.jsonl",
    ):
        assert forbidden not in source


def test_notebook_child_cleanup_escalates_and_allows_rerun() -> None:
    notebook = json.loads(
        (ROOT / "notebooks/03_colab_qlora_main.ipynb").read_text(
            encoding="utf-8"
        )
    )
    cell_source = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        and "def run_with_cleanup" in "".join(cell["source"])
    )
    tree = ast.parse(cell_source)
    function = next(
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "run_with_cleanup"
    )
    events = []

    class FakeProcess:
        interrupted = False
        terminated = False
        killed = False
        short_waits = 0

        def __init__(self, *_args, **_kwargs):
            pass

        def wait(self, timeout=None):
            if timeout is None:
                raise KeyboardInterrupt
            if timeout == 10:
                raise subprocess.TimeoutExpired("trainer", timeout)
            if timeout == 5:
                self.short_waits += 1
                if self.short_waits == 1:
                    raise subprocess.TimeoutExpired("trainer", timeout)
            return -9

        def poll(self):
            return -9 if self.killed else None

        def send_signal(self, value):
            self.interrupted = True
            events.append(("signal", value))

        def terminate(self):
            self.terminated = True
            events.append(("terminate", None))

        def kill(self):
            self.killed = True
            events.append(("kill", None))

    fake_subprocess = types.ModuleType("subprocess")
    fake_subprocess.Popen = FakeProcess
    fake_subprocess.CalledProcessError = subprocess.CalledProcessError
    fake_subprocess.TimeoutExpired = subprocess.TimeoutExpired
    fake_signal = types.SimpleNamespace(SIGINT=2)
    namespace = {
        "subprocess": fake_subprocess,
        "signal": fake_signal,
    }
    exec(
        compile(
            ast.Module(body=[function], type_ignores=[]),
            "<notebook-run-with-cleanup>",
            "exec",
        ),
        namespace,
    )
    with pytest.raises(KeyboardInterrupt):
        namespace["run_with_cleanup"](["trainer"], {})
    assert events == [
        ("signal", 2),
        ("terminate", None),
        ("kill", None),
    ]
    assert "start_new_session=True" in cell_source


def test_final_progress_requires_a_successful_update_before_evaluation() -> None:
    assert validate_final_training_progress(
        {"successful_updates": 624, "skipped_updates": 1}
    )["successful_updates"] == 624
    with pytest.raises(MainRunError, match="fixed progress contract"):
        validate_final_training_progress(
            {"successful_updates": 0, "skipped_updates": 625}
        )
    source = (ROOT / "scripts/colab_qlora_main.py").read_text(encoding="utf-8")
    assert source.index("progress = validate_final_training_progress") < source.index(
        "course = load_course_test_data"
    )
