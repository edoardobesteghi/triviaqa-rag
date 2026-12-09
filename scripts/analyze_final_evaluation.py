from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from xml.sax.saxutils import escape

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from triviaqa_rag.bm25 import BM25Index
from triviaqa_rag.config import (
    DATA_ARCHIVE,
    FINAL_TEST_EVIDENCE_DIR,
    FINAL_TEST_EVIDENCE_MANIFEST,
    OUTPUT_DIR,
    SPLIT_DIR,
)
from triviaqa_rag.data import load_evidence
from triviaqa_rag.evidence import chunk_documents
from triviaqa_rag.final_evaluation import (
    audit_final_evaluation,
    expected_questions,
    load_frozen_protocol,
)
from triviaqa_rag.metrics import (
    aggregate_official,
    chunk_has_answer,
    oracle_chunks,
    retrieval_aliases,
    retrieval_hits,
    score_prediction,
)
from triviaqa_rag.provenance import (
    atomic_write_json,
    read_jsonl,
    sha256_file,
    stable_hash,
    text_hash,
)
from triviaqa_rag.prompts import build_messages
from triviaqa_rag.runner import DataPaths


CONDITIONS = ("closed_book", "rag", "oracle")
MODEL_LABELS = {
    "qwen2.5_1.5b_instruct_4bit": "Qwen2.5 1.5B Instruct 4-bit",
    "smollm2_1.7b_instruct_mlx_4bit": "SmolLM2 1.7B Instruct 4-bit",
}
CONDITION_LABELS = {
    "closed_book": "Closed book",
    "rag": "RAG",
    "oracle": "Oracle",
}
COLORS = ("#176B87", "#D97706", "#2B8A3E", "#B42318", "#6B4C9A", "#6B7280")


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentage(value: float) -> float:
    return 100.0 * value


def md_cell(value: object) -> str:
    text = str(value).replace("|", "\\|").replace("\n", " ")
    return text if text else "[empty]"


def bootstrap_mean_ci(
    values: list[float],
    samples: int,
    seed: int,
) -> tuple[float, float]:
    rng = random.Random(seed)
    size = len(values)
    estimates = sorted(
        sum(values[rng.randrange(size)] for _ in range(size)) / size
        for _ in range(samples)
    )
    lower = estimates[int(0.025 * (samples - 1))]
    upper = estimates[int(0.975 * (samples - 1))]
    return lower, upper


def grouped_bar_svg(
    path: Path,
    title: str,
    categories: list[str],
    series: list[tuple[str, list[float]]],
    y_label: str,
    *,
    percent: bool = False,
) -> None:
    width = 1000
    height = 1000
    left = 70
    right = 30
    top = 80
    bottom = 180
    plot_width = width - left - right
    plot_height = height - top - bottom
    max_value = max(
        [1.0]
        + [value for _, values in series for value in values]
    )
    max_value = min(100.0, max_value) if percent else max_value
    ticks = 5
    nice_max = max_value * 1.1
    group_width = plot_width / max(1, len(categories))
    bar_width = group_width * 0.72 / max(1, len(series))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left}" y="36" font-family="Arial, sans-serif" font-size="24" font-weight="700" fill="#17212b">{escape(title)}</text>',
    ]
    for index in range(ticks + 1):
        value = nice_max * index / ticks
        y = top + plot_height - plot_height * index / ticks
        label = f"{value:.0f}" + ("%" if percent else "")
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#d9dee3" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="12" fill="#52606d">{label}</text>'
        )
    parts.append(
        f'<text x="24" y="{top+plot_height/2:.1f}" transform="rotate(-90 24 {top+plot_height/2:.1f})" text-anchor="middle" font-family="Arial, sans-serif" font-size="13" fill="#52606d">{escape(y_label)}</text>'
    )
    for cat_index, category in enumerate(categories):
        group_left = left + cat_index * group_width
        total_series_width = bar_width * len(series)
        bar_start = group_left + (group_width - total_series_width) / 2
        for series_index, (name, values) in enumerate(series):
            value = values[cat_index]
            bar_height = plot_height * value / nice_max
            x = bar_start + series_index * bar_width
            y = top + plot_height - bar_height
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width-5:.1f}" height="{bar_height:.1f}" fill="{COLORS[series_index % len(COLORS)]}" rx="2"/>'
            )
            display = f"{value:.1f}%" if percent else f"{value:.0f}"
            parts.append(
                f'<text x="{x+(bar_width-5)/2:.1f}" y="{y-5:.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" fill="#17212b">{display}</text>'
            )
        for line_index, label_line in enumerate(category.split("\n")):
            parts.append(
                f'<text x="{group_left+group_width/2:.1f}" y="{top+plot_height+24+line_index*17}" text-anchor="middle" font-family="Arial, sans-serif" font-size="13" fill="#17212b">{escape(label_line)}</text>'
            )
    legend_y = height - 62
    legend_x = left
    for index, (name, _) in enumerate(series):
        x = legend_x + index * 225
        parts.append(
            f'<rect x="{x}" y="{legend_y-13}" width="16" height="16" fill="{COLORS[index % len(COLORS)]}" rx="2"/>'
        )
        parts.append(
            f'<text x="{x+24}" y="{legend_y}" font-family="Arial, sans-serif" font-size="13" fill="#17212b">{escape(name)}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _replay_checks(
    protocol,
    questions: list[dict],
    paths: DataPaths,
    plan_rows: list[dict],
    result_rows: dict[tuple[str, str, str], dict],
) -> tuple[list[dict], dict]:
    plan_by_key = {
        (row["question_id"], row["condition"]): row for row in plan_rows
    }
    replay_rows = []
    rank_checks = 0
    prompt_checks = 0
    context_chunk_checks = 0
    shared_context_checks = 0
    max_tokens = 0
    missing_evidence = 0
    for question in questions:
        qid = question["QuestionId"]
        documents, missing = load_evidence(paths.evidence_dir, question)
        missing_evidence += len(missing)
        chunks = chunk_documents(documents, protocol.chunk)
        chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
        ranked = BM25Index(chunks, k1=1.5, b=0.75).search(
            question["QuestionText"],
            protocol.retrieval_k,
        )
        ranked_chunks = [item.chunk for item in ranked]
        hit_1, hit_5, hit_10, positions = retrieval_hits(question, ranked_chunks)
        aliases = retrieval_aliases(question)
        oracle_candidates = oracle_chunks(question, chunks)
        row = {
            "question_id": qid,
            "question": question["QuestionText"],
            "gold_value": question["Answer"]["Value"],
            "normalized_aliases": " | ".join(aliases),
            "evidence_files": len(documents),
            "missing_evidence_files": len(missing),
            "hit_at_1": hit_1,
            "hit_at_5": hit_5,
            "hit_at_10": hit_10,
            "first_hit_positions": "|".join(str(item) for item in positions),
            "oracle_candidate_chunks": len(oracle_candidates),
        }
        for condition in CONDITIONS:
            plan = plan_by_key[(qid, condition)]
            stored_ranked = plan["retrieved_chunks"]
            if len(stored_ranked) != len(ranked):
                raise ValueError(f"rank count mismatch for {qid}")
            for expected, stored in zip(ranked, stored_ranked, strict=True):
                rank_checks += 1
                if expected.chunk.chunk_id != stored["chunk_id"]:
                    raise ValueError(f"rank id mismatch for {qid}")
                if abs(expected.score - stored["bm25_score"]) > 1e-12:
                    raise ValueError(f"BM25 score mismatch for {qid}")
            if condition == "closed_book":
                candidates = []
            elif condition == "rag":
                candidates = ranked_chunks[: protocol.rag_k]
            else:
                candidates = oracle_candidates
            included_ids = plan["context_chunk_ids"]
            if len(included_ids) > len(candidates) or included_ids != [
                item.chunk_id for item in candidates[: len(included_ids)]
            ]:
                raise ValueError(f"context is not a candidate prefix for {qid}/{condition}")
            context_chunks = []
            for stored_chunk in plan["context_chunks"]:
                actual = chunk_by_id.get(stored_chunk["chunk_id"])
                if actual is None or actual.provenance(include_text=True) != stored_chunk:
                    raise ValueError(f"context chunk mismatch for {qid}/{condition}")
                context_chunks.append(actual)
                context_chunk_checks += 1
            expected_messages = build_messages(
                question["QuestionText"],
                condition,
                context_chunks,
                prompt_version=protocol.prompt_version,
            )
            if plan["messages"] != expected_messages:
                raise ValueError(f"shared message mismatch for {qid}/{condition}")
            if stable_hash(expected_messages) != plan["context_messages_sha256"]:
                raise ValueError(f"shared message hash mismatch for {qid}/{condition}")
            alias_hit = any(
                chunk_has_answer(item, aliases) for item in context_chunks
            )
            if alias_hit != plan["alias_recall_in_supplied_context"]:
                raise ValueError(f"supplied alias coverage mismatch for {qid}/{condition}")
            row[f"{condition}_included_chunks"] = len(context_chunks)
            row[f"{condition}_dropped_chunks"] = plan["dropped_chunk_count"]
            row[f"{condition}_truncated"] = plan["context_truncated"]
            row[f"{condition}_supplied_alias_hit"] = alias_hit
            row[f"{condition}_context_available"] = bool(context_chunks)
            if condition == "rag" and len(context_chunks) > protocol.rag_k:
                raise ValueError(f"RAG context exceeds top-5 for {qid}")
            for model in protocol.models:
                result = result_rows[(model.model_id, condition, qid)]
                if result["retrieval"] != plan["retrieval"]:
                    raise ValueError(f"stored retrieval differs for {qid}/{condition}")
                if result["alias_recall_in_supplied_context"] != alias_hit:
                    raise ValueError(f"stored alias coverage differs for {qid}/{condition}")
                if (
                    result["shared_context_sha256"]
                    != plan["evidence_context_sha256"]
                    or result["context_messages_sha256"]
                    != plan["context_messages_sha256"]
                    or result["user_context_sha256"]
                    != plan["user_context_sha256"]
                ):
                    raise ValueError(
                        f"shared result context mismatch for {qid}/{condition}"
                    )
                shared_context_checks += 1
                prompt = plan["model_prompts"][model.model_id]
                prompt_checks += 1
                max_tokens = max(max_tokens, prompt["token_count"])
                if prompt["token_count"] > protocol.generation.max_input_tokens:
                    raise ValueError(f"prompt exceeds budget for {qid}/{condition}")
                if text_hash(prompt["prompt"]) != prompt["prompt_sha256"]:
                    raise ValueError(f"prompt hash mismatch for {qid}/{condition}")
                if result["prompt_sha256"] != prompt["prompt_sha256"]:
                    raise ValueError(f"result prompt mismatch for {qid}/{condition}")
                if result["context_tokens"] != prompt["token_count"]:
                    raise ValueError(f"result token mismatch for {qid}/{condition}")
        replay_rows.append(row)
    checks = {
        "retrieval_rank_checks": rank_checks,
        "context_chunk_checks": context_chunk_checks,
        "shared_context_checks": shared_context_checks,
        "prompt_checks": prompt_checks,
        "missing_evidence_files": missing_evidence,
        "maximum_input_tokens": max_tokens,
        "budget_violations": 0,
    }
    return replay_rows, checks


def _official_groups(
    questions: list[dict],
    results: dict[tuple[str, str, str], dict],
    models,
) -> list[dict]:
    question_by_id = {question["QuestionId"]: question for question in questions}
    groups = []
    for model in models:
        for condition in CONDITIONS:
            rows = [
                results[(model.model_id, condition, question["QuestionId"])]
                for question in questions
            ]
            for row in rows:
                expected = score_prediction(
                    question_by_id[row["question_id"]],
                    row["prediction"],
                )
                if row["official"] != {
                    "exact_match": expected[0],
                    "f1": expected[1],
                }:
                    raise ValueError(f"row official mismatch for {row['question_id']}")
            predictions = {row["question_id"]: row["prediction"] for row in rows}
            official = aggregate_official(questions, predictions)
            groups.append(
                {
                    "model_id": model.model_id,
                    "model": MODEL_LABELS.get(model.model_id, model.model_id),
                    "condition": condition,
                    "questions": len(rows),
                    "exact_match_percent": official["exact_match"],
                    "f1_percent": official["f1"],
                    "errors": sum(bool(row["error"]) for row in rows),
                    "empty_predictions": sum(not row["prediction"] for row in rows),
                    "mean_context_tokens": mean(
                        [float(row["context_tokens"]) for row in rows]
                    ),
                    "mean_generation_ms": mean(
                        [float(row["timing"]["generation_ms"]) for row in rows]
                    ),
                }
            )
    return groups


def _transition_analysis(
    protocol,
    questions: list[dict],
    results: dict[tuple[str, str, str], dict],
    replay_by_id: dict[str, dict],
) -> tuple[list[dict], list[dict]]:
    matrix_rows = []
    examples = []
    for model in protocol.models:
        candidates = []
        for question in questions:
            qid = question["QuestionId"]
            closed = results[(model.model_id, "closed_book", qid)]
            rag = results[(model.model_id, "rag", qid)]
            if closed["official"]["exact_match"] == 1 and rag["official"]["exact_match"] == 1:
                transition = "both_correct"
            elif closed["official"]["exact_match"] == 0 and rag["official"]["exact_match"] == 1:
                transition = "rag_helped"
            elif closed["official"]["exact_match"] == 1 and rag["official"]["exact_match"] == 0:
                transition = "rag_hurt"
            else:
                transition = "both_incorrect"
            record = {
                "model_id": model.model_id,
                "model": MODEL_LABELS.get(model.model_id, model.model_id),
                "question_id": qid,
                "question": question["QuestionText"],
                "gold": question["Answer"]["Value"],
                "transition": transition,
                "closed_prediction": closed["prediction"],
                "rag_prediction": rag["prediction"],
                "closed_em": closed["official"]["exact_match"],
                "rag_em": rag["official"]["exact_match"],
                "closed_f1": closed["official"]["f1"],
                "rag_f1": rag["official"]["f1"],
                "f1_delta_percent": percentage(
                    rag["official"]["f1"] - closed["official"]["f1"]
                ),
                "retrieval_hit_at_5": replay_by_id[qid]["hit_at_5"],
                "rag_supplied_alias_hit": replay_by_id[qid][
                    "rag_supplied_alias_hit"
                ],
            }
            candidates.append(record)
        for transition in (
            "both_correct",
            "rag_helped",
            "rag_hurt",
            "both_incorrect",
        ):
            selected = [row for row in candidates if row["transition"] == transition]
            matrix_rows.append(
                {
                    "model_id": model.model_id,
                    "model": MODEL_LABELS.get(model.model_id, model.model_id),
                    "transition": transition,
                    "count": len(selected),
                    "percent": percentage(len(selected) / len(questions)),
                    "mean_f1_delta_percent": mean(
                        [row["f1_delta_percent"] for row in selected]
                    ),
                }
            )
        for transition in ("rag_helped", "rag_hurt"):
            selected = [
                row for row in candidates if row["transition"] == transition
            ]
            reverse = transition == "rag_helped"
            selected.sort(
                key=lambda row: (
                    -row["f1_delta_percent"]
                    if reverse
                    else row["f1_delta_percent"]
                )
            )
            examples.extend(selected[:3])
    return matrix_rows, examples


def _paired_model_analysis(
    protocol,
    questions: list[dict],
    results: dict[tuple[str, str, str], dict],
    bootstrap_samples: int,
    seed: int,
) -> list[dict]:
    qwen, smol = protocol.models
    rows = []
    for index, condition in enumerate(CONDITIONS):
        qwen_em = []
        smol_em = []
        qwen_f1 = []
        smol_f1 = []
        qwen_only = 0
        smol_only = 0
        both_correct = 0
        both_incorrect = 0
        for question in questions:
            qid = question["QuestionId"]
            qrow = results[(qwen.model_id, condition, qid)]
            srow = results[(smol.model_id, condition, qid)]
            qe = qrow["official"]["exact_match"]
            se = srow["official"]["exact_match"]
            qwen_em.append(qe)
            smol_em.append(se)
            qwen_f1.append(qrow["official"]["f1"])
            smol_f1.append(srow["official"]["f1"])
            if qe == 1 and se == 0:
                qwen_only += 1
            elif qe == 0 and se == 1:
                smol_only += 1
            elif qe == se == 1:
                both_correct += 1
            else:
                both_incorrect += 1
        em_differences = [
            q - s for q, s in zip(qwen_em, smol_em, strict=True)
        ]
        f1_differences = [
            q - s for q, s in zip(qwen_f1, smol_f1, strict=True)
        ]
        em_ci = bootstrap_mean_ci(
            em_differences,
            bootstrap_samples,
            seed + index * 2,
        )
        f1_ci = bootstrap_mean_ci(
            f1_differences,
            bootstrap_samples,
            seed + index * 2 + 1,
        )
        rows.append(
            {
                "condition": condition,
                "qwen_em_percent": percentage(mean(qwen_em)),
                "smol_em_percent": percentage(mean(smol_em)),
                "em_delta_percent": percentage(mean(em_differences)),
                "em_delta_ci95_low_percent": percentage(em_ci[0]),
                "em_delta_ci95_high_percent": percentage(em_ci[1]),
                "qwen_f1_percent": percentage(mean(qwen_f1)),
                "smol_f1_percent": percentage(mean(smol_f1)),
                "f1_delta_percent": percentage(mean(f1_differences)),
                "f1_delta_ci95_low_percent": percentage(f1_ci[0]),
                "f1_delta_ci95_high_percent": percentage(f1_ci[1]),
                "both_correct": both_correct,
                "qwen_only_correct": qwen_only,
                "smol_only_correct": smol_only,
                "both_incorrect": both_incorrect,
            }
        )
    return rows


def _context_rows(
    plan_rows: list[dict],
    protocol,
) -> list[dict]:
    rows = []
    for condition in CONDITIONS:
        selected = [row for row in plan_rows if row["condition"] == condition]
        rows.append(
            {
                "condition": condition,
                "questions": len(selected),
                "candidate_chunks_total": sum(
                    row["candidate_chunk_count"] for row in selected
                ),
                "included_chunks_total": sum(
                    row["included_chunk_count"] for row in selected
                ),
                "dropped_chunks_total": sum(
                    row["dropped_chunk_count"] for row in selected
                ),
                "maximum_dropped_chunks": max(
                    row["dropped_chunk_count"] for row in selected
                ),
                "truncated_questions": sum(
                    bool(row["context_truncated"]) for row in selected
                ),
                **{
                    f"{model.model_id}_mean_tokens": mean(
                        [
                            float(
                                row["model_prompts"][model.model_id]["token_count"]
                            )
                            for row in selected
                        ]
                    )
                    for model in protocol.models
                },
                **{
                    f"{model.model_id}_maximum_tokens": max(
                        row["model_prompts"][model.model_id]["token_count"]
                        for row in selected
                    )
                    for model in protocol.models
                },
            }
        )
    return rows


def _paired_results_export(
    protocol,
    questions: list[dict],
    results: dict[tuple[str, str, str], dict],
    replay_by_id: dict[str, dict],
) -> list[dict]:
    rows = []
    for question in questions:
        qid = question["QuestionId"]
        diagnostic = replay_by_id[qid]
        row = {
            "question_id": qid,
            "question": question["QuestionText"],
            "gold_value": question["Answer"]["Value"],
            "normalized_aliases": diagnostic["normalized_aliases"],
            "hit_at_1": diagnostic["hit_at_1"],
            "hit_at_5": diagnostic["hit_at_5"],
            "hit_at_10": diagnostic["hit_at_10"],
            "first_hit_positions": diagnostic["first_hit_positions"],
            "rag_supplied_alias_hit": diagnostic["rag_supplied_alias_hit"],
            "oracle_supplied_alias_hit": diagnostic["oracle_supplied_alias_hit"],
            "rag_truncated": diagnostic["rag_truncated"],
            "oracle_truncated": diagnostic["oracle_truncated"],
        }
        for model in protocol.models:
            for condition in CONDITIONS:
                result = results[(model.model_id, condition, qid)]
                prefix = f"{model.model_id}_{condition}"
                row[f"{prefix}_prediction"] = result["prediction"]
                row[f"{prefix}_em"] = result["official"]["exact_match"]
                row[f"{prefix}_f1"] = result["official"]["f1"]
                row[f"{prefix}_context_tokens"] = result["context_tokens"]
        rows.append(row)
    return rows


def _cleanup_rows(result_rows: dict[tuple[str, str, str], dict]) -> list[dict]:
    rows = []
    for (model_id, condition, qid), row in sorted(result_rows.items()):
        if row["raw_generated_text"] == row["prediction"]:
            continue
        rows.append(
            {
                "model_id": model_id,
                "model": MODEL_LABELS.get(model_id, model_id),
                "condition": condition,
                "question_id": qid,
                "question": row["question"],
                "raw_generated_text": row["raw_generated_text"],
                "cleaned_prediction": row["prediction"],
                "exact_match": row["official"]["exact_match"],
                "f1": row["official"]["f1"],
            }
        )
    return rows


def _markdown_report(
    protocol_document: dict,
    manifest: dict,
    summary: dict,
    raw_hashes: dict,
    groups: list[dict],
    retrieval_summary: dict,
    transitions: list[dict],
    examples: list[dict],
    model_comparisons: list[dict],
    context_rows: list[dict],
    cleanup_rows: list[dict],
    checks: dict,
    audit: dict,
) -> str:
    lines = [
        "# Frozen TriviaQA two-model final test",
        "",
        "We evaluated two local instruction models on the 318 questions in the course test.",
        "The prompt and retrieval settings were fixed before this run. Later experiments reused",
        "these questions. The oracle scores below use the original selection rule, which",
        "matches normalized aliases and normalized human answers. For results using only",
        "the dataset’s normalized aliases, see the [oracle replay](alias-only-oracle.md).",
        "",
        "## Protocol and provenance",
        "",
        f"- Frozen protocol fingerprint: `{protocol_document['fingerprint']}`",
        f"- Run fingerprint: `{manifest['run_fingerprint']}`",
        f"- Context plan SHA-256: `{manifest['context_plan_sha256']}`",
        "- Questions: all 318 `verified-wikipedia-dev` questions.",
        "- Logical outputs: 318 questions x 2 models x 3 conditions = 1,908.",
        "- Generation: legacy prompt, greedy decoding, 24 new tokens, 3,072-token",
        "  maximum planned input, and a shared message prefix across model pairs.",
        f"- Execution: {summary['elapsed_seconds_current_execution']:.2f} seconds; "
        f"peak MLX allocation "
        f"{summary['memory']['mlx_gpu_peak_bytes'] / 1024**3:.2f} GiB; final active "
        f"MLX memory {summary['memory']['mlx_gpu_active_bytes']} bytes.",
        f"- Summary SHA-256: `{raw_hashes['summary']}`",
        f"- Audit SHA-256: `{raw_hashes['audit']}`",
        "",
        "The run audit passed with "
        f"{audit['logical_outputs']} logical outputs, {audit['errors']} errors, "
        f"{checks['retrieval_rank_checks']} independently checked BM25 ranks, "
        f"{checks['context_chunk_checks']} context chunks, and "
        f"{checks['shared_context_checks']} shared-context rows, and "
        f"{checks['prompt_checks']} stored prompt hash/count checks. "
        f"The maximum planned input was {checks['maximum_input_tokens']} tokens.",
        f"Raw output was nonempty in {checks['raw_nonempty_outputs']} rows and "
        f"cleaned predictions were nonempty in {checks['cleaned_predictions']} rows; "
        f"the cleaner changed {checks['raw_changed_by_cleaner']} "
        f"{'row' if checks['raw_changed_by_cleaner'] == 1 else 'rows'}.",
        "",
        "## Official scores",
        "",
        "| Model | Condition | EM | F1 | Mean input tokens |",
        "|---|---|---:|---:|---:|",
    ]
    for group in groups:
        lines.append(
            f"| {group['model']} | {CONDITION_LABELS[group['condition']]} | "
            f"{group['exact_match_percent']:.2f} | {group['f1_percent']:.2f} | "
            f"{group['mean_context_tokens']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Figures",
            "",
            "![Six frozen-test score groups](final-test-318/six-group-em-f1.svg)",
            "",
            "![Retrieval and supplied-context coverage](final-test-318/retrieval-coverage.svg)",
            "",
            "![Closed-book to RAG transitions](final-test-318/closed-rag-transitions.svg)",
            "",
            "![Paired model exact-match differences](final-test-318/model-paired-counts.svg)",
            "",
            "## Raw and cleaned predictions",
            "",
            f"The answer-independent cleaner changed {len(cleanup_rows)} of 1,908",
            "raw outputs. Every row retains both forms.",
            "",
            "| Model | Condition | Question | Raw | Cleaned | EM | F1 |",
            "|---|---|---|---|---|---:|---:|",
        ]
    )
    for row in cleanup_rows:
        lines.append(
            f"| {row['model']} | {CONDITION_LABELS[row['condition']]} | "
            f"{md_cell(row['question'])} | {md_cell(row['raw_generated_text'])} | "
            f"{md_cell(row['cleaned_prediction'])} | {row['exact_match']:.0f} | "
            f"{row['f1']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Retrieval and supplied context",
            "",
            "Retrieval is the same for both models because it uses the question and",
            "question-associated evidence only. Alias hit@K means at least one",
            "normalized answer alias occurs in a chunk ranked at or above K.",
            "",
            "| Measure | Value |",
            "|---|---:|",
            f"| Alias hit@1 / Recall@1 | {retrieval_summary['hit_at_1']:.2%} |",
            f"| Alias hit@5 / Recall@5 | {retrieval_summary['hit_at_5']:.2%} |",
            f"| Alias hit@10 / Recall@10 | {retrieval_summary['hit_at_10']:.2%} |",
            f"| Closed-book supplied-context alias coverage | {retrieval_summary['closed_book_supplied_alias_coverage']:.2%} |",
            f"| RAG supplied-context alias coverage | {retrieval_summary['rag_supplied_alias_coverage']:.2%} |",
            f"| Oracle supplied-context alias coverage | {retrieval_summary['oracle_supplied_alias_coverage']:.2%} |",
            f"| Oracle candidate coverage | {retrieval_summary['oracle_candidate_coverage']:.2%} |",
            f"| Oracle question-level context coverage | {retrieval_summary['oracle_context_coverage']:.2%} |",
            f"| Missing evidence files | {retrieval_summary['missing_evidence_files']} |",
            "",
            "The lexical oracle is supporting evidence, not a strict upper bound.",
            "For one of the 318 questions, a candidate was selected by the existing",
            "official ground-truth rule but had no match under the narrower",
            "normalized-alias coverage replay; this difference is retained rather",
            "than hidden.",
            "",
            "## Closed book to RAG transitions",
            "",
            "Parentheses in each exact-match transition cell report the mean",
            "question-level F1 delta for that cell. They are not transition rates.",
            "",
        ]
    )
    for model_id in MODEL_LABELS:
        selected = {row["transition"]: row for row in transitions if row["model_id"] == model_id}
        if not selected:
            continue
        lines.extend(
            [
                f"### {MODEL_LABELS[model_id]}",
                "",
                "| Closed book \\ RAG | RAG correct | RAG incorrect |",
                "|---|---:|---:|",
            ]
        )
        lines.append(
            f"| Correct | {selected['both_correct']['count']} both correct | "
            f"{selected['rag_hurt']['count']} hurt; mean F1 delta "
            f"{selected['rag_hurt']['mean_f1_delta_percent']:+.2f} pp |"
        )
        lines.append(
            f"| Incorrect | {selected['rag_helped']['count']} helped; "
            f"mean F1 delta "
            f"{selected['rag_helped']['mean_f1_delta_percent']:+.2f} pp | "
            f"{selected['both_incorrect']['count']} both incorrect |"
        )
        lines.append("")
    lines.extend(
        [
            "### Actual transition examples",
            "",
            "| Model | Transition | Question | Gold | Closed prediction | RAG prediction | F1 change | RAG alias context |",
            "|---|---|---|---|---|---|---:|---|",
        ]
    )
    for row in examples:
        lines.append(
            f"| {row['model']} | {row['transition'].replace('_', ' ')} | "
            f"{md_cell(row['question'])} | {md_cell(row['gold'])} | "
            f"{md_cell(row['closed_prediction'])} | {md_cell(row['rag_prediction'])} | "
            f"{row['f1_delta_percent']:+.2f} pp | "
            f"{row['rag_supplied_alias_hit']} |"
        )
    lines.extend(
        [
            "",
            "## Paired model comparison",
            "",
            "Deltas are Qwen minus SmolLM2. Confidence intervals use a deterministic",
            "paired question bootstrap with 5,000 resamples and are descriptive for",
            "this fixed 318-question test set.",
            "",
            "| Condition | Qwen EM | Smol EM | EM delta (95% CI) | Qwen F1 | Smol F1 | F1 delta (95% CI) | Qwen only | Smol only |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in model_comparisons:
        lines.append(
            f"| {CONDITION_LABELS[row['condition']]} | "
            f"{row['qwen_em_percent']:.2f} | {row['smol_em_percent']:.2f} | "
            f"{row['em_delta_percent']:+.2f} "
            f"[{row['em_delta_ci95_low_percent']:+.2f}, "
            f"{row['em_delta_ci95_high_percent']:+.2f}] | "
            f"{row['qwen_f1_percent']:.2f} | {row['smol_f1_percent']:.2f} | "
            f"{row['f1_delta_percent']:+.2f} "
            f"[{row['f1_delta_ci95_low_percent']:+.2f}, "
            f"{row['f1_delta_ci95_high_percent']:+.2f}] | "
            f"{row['qwen_only_correct']} | {row['smol_only_correct']} |"
        )
    lines.extend(
        [
            "",
            "## Context use and truncation",
            "",
            "| Condition | Candidate chunks | Included | Dropped | Truncated questions | Max dropped |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in context_rows:
        lines.append(
            f"| {CONDITION_LABELS[row['condition']]} | "
            f"{row['candidate_chunks_total']} | {row['included_chunks_total']} | "
            f"{row['dropped_chunks_total']} | {row['truncated_questions']} | "
            f"{row['maximum_dropped_chunks']} |"
        )
    lines.extend(
        [
            "",
            "## Findings",
            "",
            "- On this frozen test set, Qwen had higher F1 than SmolLM2 under RAG",
            "  and oracle and higher EM under every condition except that SmolLM2",
            "  had higher closed-book EM.",
            "- Both models improved strongly from closed book to RAG. The transition",
            "  tables show substantial help alongside a smaller number of hurt cases.",
            "- SmolLM2 degraded from RAG to oracle in EM and F1, whereas Qwen improved.",
            "  This is an oracle-condition difference; input length is a possible",
            "  confound, and the experiment does not isolate a causal explanation.",
            "- Oracle supplied alias coverage was slightly below 100% even though every",
            "  question had at least one lexical oracle candidate. The difference",
            "  reflects the existing official ground-truth candidate rule versus the",
            "  narrower normalized-alias replay.",
            "",
            "## Interpretation boundaries",
            "",
            "- The corpus contains only evidence supplied with each question. These",
            "  results do not evaluate global Wikipedia retrieval.",
            "- Oracle uses lexical normalized-answer matching and is not a strict",
            "  model upper bound.",
            "- Both models are small and locally 4-bit quantized. Results do not",
            "  generalize to larger or differently quantized versions.",
            "- Possible pretraining contamination cannot be ruled out with this setup.",
            "- The test was run once with a frozen protocol. Validation prompt and",
            "  retrieval studies informed the design before the test; no test-driven",
            "  tuning was performed.",
            "- Native chat templates differ by model, although each pair consumes",
            "  identical system and user message content.",
            "",
            "## Reproduction",
            "",
            "```bash",
            ".venv/bin/python -m triviaqa_rag.cli final-evaluation-audit \\",
            "  --phase test \\",
            "  --frozen docs/protocols/final-evaluation.frozen.json \\",
            "  --run-dir outputs/runs/final-evaluation-test-318-two-models",
            "",
            ".venv/bin/python scripts/analyze_final_evaluation.py",
            "```",
            "",
            "The analysis script re-reads the test evidence and recomputes BM25 ranks,",
            "context prefixes, stored prompt hash/count checks, official per-row",
            "scores, and group aggregates before writing these artifacts. Runtime",
            "inference separately verified actual rendered prompts against the plans.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=OUTPUT_DIR / "final-evaluation-test-318-two-models",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=PROJECT_ROOT
        / "docs/protocols/final-evaluation.frozen.json",
    )
    parser.add_argument(
        "--analysis-dir",
        type=Path,
        default=PROJECT_ROOT / "docs/analysis/final-test-318",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "docs/analysis/final-test-318.md",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261031)
    args = parser.parse_args(argv)

    paths = DataPaths(
        split_dir=SPLIT_DIR,
        evidence_dir=FINAL_TEST_EVIDENCE_DIR,
        evidence_manifest=FINAL_TEST_EVIDENCE_MANIFEST,
        archive_path=DATA_ARCHIVE,
    )
    protocol = load_frozen_protocol(args.protocol, paths)
    questions = expected_questions(protocol, "test", paths)
    if len(questions) != 318:
        raise ValueError(f"expected 318 test questions, got {len(questions)}")
    manifest = json.loads((args.run_dir / "run_manifest.json").read_text())
    summary = json.loads((args.run_dir / "summary.json").read_text())
    plan_rows = read_jsonl(args.run_dir / "context_plan.jsonl")
    result_rows = {}
    for model in protocol.models:
        for condition in CONDITIONS:
            path = args.run_dir / "results" / model.model_id / f"{condition}.jsonl"
            for row in read_jsonl(path):
                result_rows[
                    (model.model_id, condition, row["question_id"])
                ] = row
    expected_keys = {
        (model.model_id, condition, question["QuestionId"])
        for model in protocol.models
        for condition in CONDITIONS
        for question in questions
    }
    if set(result_rows) != expected_keys or len(result_rows) != 1908:
        raise ValueError("result key set is not the frozen 1,908-output contract")
    if any(row["error"] for row in result_rows.values()):
        raise ValueError("analysis requires an error-free frozen run")

    audit = audit_final_evaluation(
        protocol,
        "test",
        questions,
        paths,
        args.run_dir,
    )
    if not audit["passed"] or summary["actual_output_count"] != 1908:
        raise ValueError("frozen run audit did not pass")

    replay_rows, checks = _replay_checks(
        protocol,
        questions,
        paths,
        plan_rows,
        result_rows,
    )
    checks.update(
        {
            "raw_outputs": len(result_rows),
            "raw_nonempty_outputs": sum(
                bool(row["raw_generated_text"]) for row in result_rows.values()
            ),
            "cleaned_predictions": sum(
                bool(row["prediction"]) for row in result_rows.values()
            ),
            "raw_changed_by_cleaner": sum(
                row["raw_generated_text"] != row["prediction"]
                for row in result_rows.values()
            ),
            "generation_errors": sum(
                bool(row["error"]) for row in result_rows.values()
            ),
        }
    )
    replay_by_id = {row["question_id"]: row for row in replay_rows}
    groups = _official_groups(questions, result_rows, protocol.models)
    transitions, examples = _transition_analysis(
        protocol,
        questions,
        result_rows,
        replay_by_id,
    )
    model_comparisons = _paired_model_analysis(
        protocol,
        questions,
        result_rows,
        args.bootstrap_samples,
        args.seed,
    )
    context_rows = _context_rows(plan_rows, protocol)
    paired_results = _paired_results_export(
        protocol,
        questions,
        result_rows,
        replay_by_id,
    )
    cleanup_rows = _cleanup_rows(result_rows)
    retrieval_summary = {
        "questions": len(questions),
        "hit_at_1": mean([float(row["hit_at_1"]) for row in replay_rows]),
        "hit_at_5": mean([float(row["hit_at_5"]) for row in replay_rows]),
        "hit_at_10": mean([float(row["hit_at_10"]) for row in replay_rows]),
        "closed_book_supplied_alias_coverage": mean(
            [float(row["closed_book_supplied_alias_hit"]) for row in replay_rows]
        ),
        "rag_supplied_alias_coverage": mean(
            [float(row["rag_supplied_alias_hit"]) for row in replay_rows]
        ),
        "oracle_supplied_alias_coverage": mean(
            [float(row["oracle_supplied_alias_hit"]) for row in replay_rows]
        ),
        "oracle_context_coverage": mean(
            [float(row["oracle_context_available"]) for row in replay_rows]
        ),
        "oracle_candidate_coverage": mean(
            [float(row["oracle_candidate_chunks"] > 0) for row in replay_rows]
        ),
        "missing_evidence_files": checks["missing_evidence_files"],
    }

    args.analysis_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.analysis_dir / "six-group-summary.csv",
        groups,
    )
    write_csv(
        args.analysis_dir / "paired-results.csv",
        paired_results,
    )
    write_csv(
        args.analysis_dir / "retrieval-replay.csv",
        replay_rows,
    )
    write_csv(
        args.analysis_dir / "closed-rag-transitions.csv",
        transitions,
    )
    write_csv(
        args.analysis_dir / "model-paired-comparisons.csv",
        model_comparisons,
    )
    write_csv(
        args.analysis_dir / "context-truncation.csv",
        context_rows,
    )
    write_csv(
        args.analysis_dir / "raw-cleanup-changes.csv",
        cleanup_rows,
    )
    atomic_write_json(
        args.analysis_dir / "retrieval-summary.json",
        retrieval_summary,
    )
    atomic_write_json(
        args.analysis_dir / "replay-validation.json",
        {
            "audit": audit,
            "checks": checks,
            "result_rows": len(result_rows),
            "question_ids_sha256": stable_hash(
                [question["QuestionId"] for question in questions]
            ),
            "replay_rows_sha256": stable_hash(replay_rows),
        },
    )
    raw_hashes = {
        "protocol": sha256_file(args.protocol),
        "run_manifest": sha256_file(args.run_dir / "run_manifest.json"),
        "context_plan": sha256_file(args.run_dir / "context_plan.jsonl"),
        "summary": sha256_file(args.run_dir / "summary.json"),
        "audit": sha256_file(args.run_dir / "audit.json"),
        "results": {
            f"{model.model_id}/{condition}": sha256_file(
                args.run_dir
                / "results"
                / model.model_id
                / f"{condition}.jsonl"
            )
            for model in protocol.models
            for condition in CONDITIONS
        },
    }
    atomic_write_json(
        args.analysis_dir / "artifact-hashes.json",
        raw_hashes,
    )

    grouped_bar_svg(
        args.analysis_dir / "six-group-em-f1.svg",
        "Frozen test: exact match and F1",
        [
            (
                "Qwen2.5\n"
                if row["model_id"].startswith("qwen")
                else "SmolLM2\n"
            )
            + CONDITION_LABELS[row["condition"]]
            for row in groups
        ],
        [
            ("EM", [row["exact_match_percent"] for row in groups]),
            ("F1", [row["f1_percent"] for row in groups]),
        ],
        "Percent",
        percent=True,
    )
    grouped_bar_svg(
        args.analysis_dir / "retrieval-coverage.svg",
        "Retrieval and supplied-context alias coverage",
        [
            "Hit@1",
            "Hit@5",
            "Hit@10",
            "RAG context",
            "Oracle context",
            "Oracle candidate",
        ],
        [
            (
                "Coverage",
                [
                    percentage(retrieval_summary["hit_at_1"]),
                    percentage(retrieval_summary["hit_at_5"]),
                    percentage(retrieval_summary["hit_at_10"]),
                    percentage(retrieval_summary["rag_supplied_alias_coverage"]),
                    percentage(
                        retrieval_summary["oracle_supplied_alias_coverage"]
                    ),
                    percentage(retrieval_summary["oracle_candidate_coverage"]),
                ],
            )
        ],
        "Percent",
        percent=True,
    )
    transition_categories = ["Qwen2.5\n1.5B", "SmolLM2\n1.7B"]
    transition_series = []
    for transition in (
        "both_correct",
        "rag_helped",
        "rag_hurt",
        "both_incorrect",
    ):
        transition_series.append(
            (
                transition.replace("_", " "),
                [
                    next(
                        row["count"]
                        for row in transitions
                        if row["model_id"] == model_id
                        and row["transition"] == transition
                    )
                    for model_id in MODEL_LABELS
                ],
            )
        )
    grouped_bar_svg(
        args.analysis_dir / "closed-rag-transitions.svg",
        "Closed-book to RAG exact-match transitions",
        transition_categories,
        transition_series,
        "Questions",
    )
    grouped_bar_svg(
        args.analysis_dir / "model-paired-counts.svg",
        "Paired exact-match model differences",
        ["Qwen\nonly correct", "SmolLM2\nonly correct"],
        [
            (
                CONDITION_LABELS[row["condition"]],
                [
                    row["qwen_only_correct"],
                    row["smol_only_correct"],
                ],
            )
            for row in model_comparisons
        ],
        "Questions",
    )
    protocol_document = json.loads(args.protocol.read_text(encoding="utf-8"))
    report = _markdown_report(
        protocol_document,
        manifest,
        summary,
        raw_hashes,
        groups,
        retrieval_summary,
        transitions,
        examples,
        model_comparisons,
        context_rows,
        cleanup_rows,
        checks,
        audit,
    )
    args.report.write_text(report, encoding="utf-8")
    print(
        json.dumps(
            {
                "analysis_dir": str(args.analysis_dir),
                "report": str(args.report),
                "questions": len(questions),
                "logical_outputs": len(result_rows),
                "audit_passed": audit["passed"],
                "replay_checks": checks,
                "max_em_group": max(
                    groups,
                    key=lambda row: row["exact_match_percent"],
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
