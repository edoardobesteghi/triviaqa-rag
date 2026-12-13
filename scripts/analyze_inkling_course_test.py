#!/usr/bin/env python3
"""Score the Inkling 2 Mini course-test runs and compare them with Qwen3.

Runs offline on CPU after the session archive from the GPU machine has been
unpacked. It scores every answer with the same cleaner and official TriviaQA
scorer as the archived Qwen3 runs, and it stops if rescoring the archived
Qwen3 answers does not reproduce their published metrics.

  .venv/bin/python scripts/analyze_inkling_course_test.py \\
      --raw results/inkling-2-mini-2026-12-17/raw/inkling-run \\
      --out results/inkling-2-mini-2026-12-17/analysis

Outputs: metrics.csv, latency.csv, paired.csv, alias_subgroups.csv,
per_question.csv, summary.json, summary.md and report_table.tex.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from triviaqa_rag.colab_finetuning import clean_prediction  # noqa: E402
from triviaqa_rag.colab_main_analysis import (  # noqa: E402
    CONDITIONS,
    paired_bootstrap,
    score_condition,
)
from triviaqa_rag.official_scorer import get_ground_truths, normalize_answer  # noqa: E402


DEFAULT_PROTOCOL = PROJECT_ROOT / "docs/protocols/inkling-2-mini-course-test.json"
ARCHIVED_PREDICTIONS = (
    PROJECT_ROOT / "results/colab-main-2026-11-08/main-audit/raw/predictions/course_test"
)
ARCHIVED_METRICS = PROJECT_ROOT / "results/colab-main-2026-11-08/main-audit/metrics.csv"

ARCHIVED = {
    "qwen3-base-archived": ("base", "Qwen3-4B base, archived (T4, 4-bit)"),
    "qwen3-1k-archived": ("pilot_1k", "Qwen3-4B + 1k QLoRA, archived"),
    "qwen3-5k-archived": ("main_5k", "Qwen3-4B + 5k QLoRA, archived"),
}
CONDITION_NAMES = {"closed_book": "closed book", "rag": "RAG", "oracle": "oracle"}
PRIMARY = ("inkling-none", "qwen3-base-archived", "rag")


class AnalysisError(RuntimeError):
    """The inputs break the frozen protocol, so no table is written."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AnalysisError(message)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    require(path.exists(), f"missing file: {path}")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").split("\n")
        if line.strip()
    ]


def latest_by_key(rows: list[dict]) -> dict[tuple[str, str], dict]:
    latest = {}
    for row in rows:
        latest[(row["question_id"], row["condition"])] = row
    return latest


def display_name(system: str) -> str:
    if system in ARCHIVED:
        return ARCHIVED[system][1]
    if system.startswith("inkling-"):
        return f"Inkling 2 Mini (effort {system.split('-', 1)[1]})"
    if system == "qwen3":
        return "Qwen3-4B base, same H100 (BF16)"
    return system


def mcnemar_exact(gained: int, lost: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    total = gained + lost
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, k) for k in range(min(gained, lost) + 1)) / 2**total
    return min(1.0, 2 * tail)


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


# --------------------------------------------------------------------------
# Inputs


def load_bundle(protocol: dict) -> dict:
    path = PROJECT_ROOT / protocol["input_bundle"]["path"]
    require(
        sha256_file(path) == protocol["input_bundle"]["sha256"],
        f"{path} does not match the protocol's bundle hash",
    )
    with zipfile.ZipFile(path) as archive:
        def rows(member: str) -> list[dict]:
            data = archive.read(member)
            require(
                hashlib.sha256(data).hexdigest() == protocol["input_bundle"]["members"][member],
                f"bundle member {member} does not match the protocol",
            )
            return [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]

        answers = {row["question_id"]: row["answer_object"] for row in rows("course_test_answers.jsonl")}
        prompts = {(row["question_id"], row["condition"]): row for row in rows("course_test_prompts.jsonl")}
    require(len(answers) == 318 and len(prompts) == 954, "the bundle does not hold 318 questions x 3 conditions")
    return {"answers": answers, "prompts": prompts}


def load_archived(bundle: dict) -> dict[str, dict]:
    """Archived Qwen3 answers, rescored here and checked against the archived metrics."""
    archived_metrics = {}
    with ARCHIVED_METRICS.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            archived_metrics[(row["version"], row["condition"])] = row
    systems = {}
    for system, (version, _) in ARCHIVED.items():
        rows = {}
        for condition in CONDITIONS:
            for row in read_jsonl(ARCHIVED_PREDICTIONS / version / f"{condition}.jsonl"):
                key = (row["question_id"], row["condition"])
                require(key not in rows, f"{system}: duplicate archived row {key}")
                require(
                    row["prompt_sha256"] == bundle["prompts"][key]["prompt_sha256"],
                    f"{system}: archived prompt differs from the bundle at {key}",
                )
                rows[key] = {
                    "prediction": row["prediction"],
                    "content": row.get("prediction_raw"),
                    "prompt_tokens": row.get("input_tokens"),
                    "completion_tokens": row.get("generated_tokens"),
                    "reasoning_tokens": None,
                    "finish_reason": None,
                    "seconds": row.get("seconds"),
                }
        require(len(rows) == 954, f"{system}: archived matrix is incomplete")
        systems[system] = {"rows": rows, "source": "archived"}
        for condition in CONDITIONS:
            scored = score_condition(rows, bundle["answers"], condition)
            expected = archived_metrics[(version, condition)]
            for metric in ("exact_match", "f1"):
                require(
                    abs(scored[metric] - float(expected[metric])) < 1e-9,
                    f"rescoring archived {version}/{condition} gives {metric} {scored[metric]}, "
                    f"but the archived audit says {expected[metric]}. The scoring path has changed.",
                )
    return systems


def protocol_labels(protocol: dict) -> list[str]:
    labels = [f"inkling-{effort}" for effort in protocol["models"]["inkling"]["reasoning_efforts"]]
    return labels + [key for key in protocol["run_order"] if key != "inkling"]


def load_new_runs(
    raw: Path,
    protocol: dict,
    protocol_sha: str,
    bundle: dict,
    *,
    allow_partial: bool,
    allow_protocol_mismatch: bool,
) -> tuple[dict[str, dict], list[str]]:
    deviations = []
    systems = {}
    latency_ids = protocol["latency_runs"]["question_ids"]
    for label in protocol_labels(protocol):
        base = raw / "runs" / label
        if not base.exists() and allow_partial:
            deviations.append(f"{label} has no run directory")
            continue
        manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
        if manifest["protocol_sha256"] != protocol_sha:
            message = (
                f"{label} ran under protocol {manifest['protocol_sha256']}, "
                f"but {DEFAULT_PROTOCOL.name} is {protocol_sha}"
            )
            require(allow_protocol_mismatch, message + ". Pass --allow-protocol-mismatch to record this as a deviation.")
            deviations.append(message)
        if manifest.get("debug_max_questions") is not None:
            require(allow_partial, f"{label} is a debug run limited to {manifest['debug_max_questions']} questions")
            deviations.append(f"{label} is a debug run limited to {manifest['debug_max_questions']} questions")
        if manifest.get("extra_serve_args"):
            deviations.append(f"{label} added server flags: {' '.join(manifest['extra_serve_args'])}")
        accuracy = latest_by_key(read_jsonl(base / "accuracy.jsonl"))
        rows = {}
        for key, prompt in bundle["prompts"].items():
            row = accuracy.get(key)
            if row is None or row.get("error") is not None:
                require(allow_partial, f"{label} has no successful answer for {key}")
                continue
            require(row["prompt_sha256"] == prompt["prompt_sha256"], f"{label}: prompt hash differs at {key}")
            rows[key] = {
                "prediction": clean_prediction(row.get("content") or ""),
                "content": row.get("content"),
                "prompt_tokens": row.get("prompt_tokens"),
                "completion_tokens": row.get("completion_tokens"),
                "reasoning_tokens": row.get("reasoning_tokens"),
                "finish_reason": row.get("finish_reason"),
                "seconds": row.get("seconds"),
                "request": row.get("request"),
            }
        latency_rows = latest_by_key(read_jsonl(base / "latency.jsonl")) if (base / "latency.jsonl").exists() else {}
        timed = {}
        for qid in latency_ids:
            for condition in CONDITIONS:
                row = latency_rows.get((qid, condition))
                if row is None or row.get("error") is not None:
                    require(allow_partial, f"{label} is missing the timed request {qid}/{condition}")
                    continue
                timed[(qid, condition)] = row
        systems[label] = {"rows": rows, "timed": timed, "manifest": manifest, "source": "new"}
    return systems, deviations


# --------------------------------------------------------------------------
# Analysis


def score_systems(systems: dict[str, dict], answers: dict) -> dict[str, dict]:
    scores = {}
    for system, data in systems.items():
        scores[system] = {}
        for condition in CONDITIONS:
            present = {key: row for key, row in data["rows"].items() if key[1] == condition}
            if not present:
                continue
            scores[system][condition] = score_condition(present, answers, condition)
    return scores


def is_verbose_miss(prediction: str, aliases: list[str]) -> bool:
    """An exact-match miss whose answer still contains an accepted alias as whole words."""
    normalized = f" {normalize_answer(prediction)} "
    return any(
        alias_text and f" {alias_text} " in normalized
        for alias_text in (normalize_answer(alias) for alias in aliases)
    )


def metric_rows(systems: dict, scores: dict, answers: dict, decision: dict) -> list[dict]:
    rows = []
    for system, data in systems.items():
        for condition in CONDITIONS:
            if condition not in scores[system]:
                continue
            score = scores[system][condition]
            selected = {key: row for key, row in data["rows"].items() if key[1] == condition}
            per_question = score["per_question"]
            empty = sum(not row["prediction"] for row in selected.values())
            caps = sum(row.get("finish_reason") == "length" for row in selected.values())
            caps_without_answer = sum(
                row.get("finish_reason") == "length" and not row["prediction"]
                for row in selected.values()
            )
            verbose = sum(
                1 for (qid, _), row in selected.items()
                if not per_question[qid]["exact_match"]
                and row["prediction"]
                and is_verbose_miss(row["prediction"], get_ground_truths(answers[qid]))
            )
            prompt_tokens = [row["prompt_tokens"] for row in selected.values() if row.get("prompt_tokens") is not None]
            generated = [row["completion_tokens"] for row in selected.values() if row.get("completion_tokens") is not None]
            reasoning = [row["reasoning_tokens"] for row in selected.values() if row.get("reasoning_tokens") is not None]
            effort = system.split("-", 1)[1] if system.startswith("inkling-") else None
            rows.append({
                "system": system,
                "name": display_name(system),
                "source": data["source"],
                "condition": condition,
                "questions": score["questions"],
                "exact_answers": sum(bool(value["exact_match"]) for value in per_question.values()),
                "exact_match": score["exact_match"],
                "f1": score["f1"],
                "empty_answers": empty,
                "token_limit_hits": caps,
                "limit_without_answer": caps_without_answer,
                "verbose_misses": verbose,
                "mean_prompt_tokens": mean(prompt_tokens),
                "mean_generated_tokens": mean(generated),
                "median_generated_tokens": percentile(generated, 0.5),
                "mean_reasoning_tokens": mean(reasoning),
                "decoding": decision.get(effort, {}).get("decoding") if effort else "greedy",
            })
    return rows


def latency_rows(systems: dict) -> list[dict]:
    rows = []
    for system, data in systems.items():
        if data["source"] != "new":
            continue
        groups = {condition: [] for condition in CONDITIONS}
        for (_, condition), row in data["timed"].items():
            groups[condition].append(row)
        groups["all"] = [row for condition in CONDITIONS for row in groups[condition]]
        for condition, selected in groups.items():
            seconds = [row["seconds"] for row in selected if row.get("seconds") is not None]
            tokens = [row["completion_tokens"] for row in selected if row.get("completion_tokens") is not None]
            rows.append({
                "system": system,
                "name": display_name(system),
                "condition": condition,
                "requests": len(selected),
                "median_seconds": percentile(seconds, 0.5),
                "mean_seconds": mean(seconds),
                "p90_seconds": percentile(seconds, 0.9),
                "mean_generated_tokens": mean(tokens),
                "generated_tokens_per_second": (sum(tokens) / sum(seconds)) if seconds and sum(seconds) > 0 else None,
            })
    return rows


def paired_rows(scores: dict, references: list[str], targets: list[str], seed: int, resamples: int) -> list[dict]:
    rows = []
    for target in targets:
        for reference in references:
            if target == reference or target not in scores or reference not in scores:
                continue
            for condition in CONDITIONS:
                if condition not in scores[target] or condition not in scores[reference]:
                    continue
                target_q = scores[target][condition]["per_question"]
                reference_q = scores[reference][condition]["per_question"]
                ids = sorted(set(target_q) & set(reference_q))
                em = paired_bootstrap(
                    [float(reference_q[qid]["exact_match"]) for qid in ids],
                    [float(target_q[qid]["exact_match"]) for qid in ids],
                    seed=seed, resamples=resamples,
                )
                f1 = paired_bootstrap(
                    [float(reference_q[qid]["f1"]) for qid in ids],
                    [float(target_q[qid]["f1"]) for qid in ids],
                    seed=seed, resamples=resamples,
                )
                gained = sum(bool(target_q[q]["exact_match"]) and not reference_q[q]["exact_match"] for q in ids)
                lost = sum(not target_q[q]["exact_match"] and bool(reference_q[q]["exact_match"]) for q in ids)
                both = sum(bool(target_q[q]["exact_match"]) and bool(reference_q[q]["exact_match"]) for q in ids)
                rows.append({
                    "system": target,
                    "reference": reference,
                    "condition": condition,
                    "questions": len(ids),
                    "system_exact_match": 100 * sum(bool(target_q[q]["exact_match"]) for q in ids) / len(ids),
                    "reference_exact_match": 100 * sum(bool(reference_q[q]["exact_match"]) for q in ids) / len(ids),
                    "em_delta": em["delta"],
                    "em_ci95_low": em["ci95_low"],
                    "em_ci95_high": em["ci95_high"],
                    "f1_delta": f1["delta"],
                    "f1_ci95_low": f1["ci95_low"],
                    "f1_ci95_high": f1["ci95_high"],
                    "gained": gained,
                    "lost": lost,
                    "both_correct": both,
                    "both_wrong": len(ids) - gained - lost - both,
                    "mcnemar_p": mcnemar_exact(gained, lost),
                })
    return rows


def alias_rows(scores: dict, bundle: dict) -> list[dict]:
    rows = []
    groups = {
        present: [qid for (qid, condition), prompt in bundle["prompts"].items()
                  if condition == "rag" and prompt["supplied_alias_present"] is present]
        for present in (True, False)
    }
    for system, by_condition in scores.items():
        if "rag" not in by_condition:
            continue
        per_question = by_condition["rag"]["per_question"]
        for present, ids in groups.items():
            ids = [qid for qid in ids if qid in per_question]
            if not ids:
                continue
            rows.append({
                "system": system,
                "name": display_name(system),
                "answer_string_in_passages": present,
                "questions": len(ids),
                "exact_match": 100 * sum(bool(per_question[q]["exact_match"]) for q in ids) / len(ids),
                "f1": 100 * sum(per_question[q]["f1"] for q in ids) / len(ids),
            })
    return rows


# --------------------------------------------------------------------------
# Writing


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: float | None, digits: int = 1, signed: bool = False) -> str:
    if value is None:
        return "–"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def fmt_p(value: float) -> str:
    return "< 0.001" if value < 0.001 else f"{value:.3f}"


def find(rows: list[dict], **match: object) -> dict | None:
    for row in rows:
        if all(row.get(key) == value for key, value in match.items()):
            return row
    return None


def verdict(row: dict) -> str:
    if row["em_ci95_low"] > 0:
        return "ahead, and the 95% interval excludes zero"
    if row["em_ci95_high"] < 0:
        return "behind, and the 95% interval excludes zero"
    return "the 95% interval includes zero, so these 318 questions cannot separate the two"


def plain_findings(metrics: list[dict], latency: list[dict], paired: list[dict], new_systems: list[str]) -> list[str]:
    lines = []
    primary = find(paired, system=PRIMARY[0], reference=PRIMARY[1], condition=PRIMARY[2])
    if primary:
        lines.append(
            f"Primary comparison (RAG exact match). {display_name(PRIMARY[0])} answered "
            f"{fmt(primary['system_exact_match'])}% exactly; {display_name(PRIMARY[1])} answered "
            f"{fmt(primary['reference_exact_match'])}%. Difference {fmt(primary['em_delta'], signed=True)} points "
            f"(95% interval {fmt(primary['em_ci95_low'], signed=True)} to {fmt(primary['em_ci95_high'], signed=True)}; "
            f"McNemar p {fmt_p(primary['mcnemar_p'])}; {primary['gained']} questions gained, {primary['lost']} lost): "
            f"{verdict(primary)}."
        )
    closed = find(paired, system=PRIMARY[0], reference=PRIMARY[1], condition="closed_book")
    if closed:
        lines.append(
            f"Closed book, which tests stored knowledge: {fmt(closed['system_exact_match'])}% against "
            f"{fmt(closed['reference_exact_match'])}%, difference {fmt(closed['em_delta'], signed=True)} points "
            f"(95% interval {fmt(closed['em_ci95_low'], signed=True)} to {fmt(closed['em_ci95_high'], signed=True)}): "
            f"{verdict(closed)}."
        )
    adapter = find(paired, system=PRIMARY[0], reference="qwen3-5k-archived", condition="rag")
    if adapter:
        lines.append(
            f"Against the fine-tuned 5k adapter with RAG: {fmt(adapter['em_delta'], signed=True)} points "
            f"(95% interval {fmt(adapter['em_ci95_low'], signed=True)} to {fmt(adapter['em_ci95_high'], signed=True)}): "
            f"{verdict(adapter)}."
        )
    inkling = [system for system in new_systems if system.startswith("inkling-")]
    if len(inkling) > 1:
        parts = []
        for system in inkling:
            accuracy = find(metrics, system=system, condition="rag")
            timing = find(latency, system=system, condition="rag")
            if accuracy and timing:
                parts.append(
                    f"{system.split('-', 1)[1]}: {fmt(accuracy['exact_match'])}% EM, "
                    f"median {fmt(accuracy['median_generated_tokens'], 0)} generated tokens "
                    f"(mean {fmt(accuracy['mean_generated_tokens'], 0)}), "
                    f"median {fmt(timing['median_seconds'], 2)} s per question"
                )
        if parts:
            lines.append(
                "Reasoning effort on RAG (accuracy over all 318, time on the 50 timed questions; "
                "means are pulled up by the few answers that ran to the token limit): "
                + "; ".join(parts) + "."
            )
        speeds = [
            row["generated_tokens_per_second"] for row in latency
            if row["system"] in inkling and row["condition"] == "all" and row["generated_tokens_per_second"]
        ]
        if speeds:
            lines.append(
                f"Inkling generated {min(speeds):.0f}–{max(speeds):.0f} tokens per second at every effort level, "
                "so its time per question follows how many tokens it writes."
            )
    control = find(latency, system="qwen3", condition="rag")
    fastest = find(latency, system="inkling-none", condition="rag")
    if control and fastest and control["median_seconds"]:
        ratio = fastest["median_seconds"] / control["median_seconds"]
        lines.append(
            f"Same GPU, one request at a time: Qwen3-4B needs {fmt(control['median_seconds'], 2)} s per RAG question "
            f"and Inkling at effort none {fmt(fastest['median_seconds'], 2)} s ({ratio:.1f}x)."
        )
    harness = find(paired, system="qwen3", reference="qwen3-base-archived", condition="rag")
    if harness:
        gap = harness["em_delta"]
        lines.append(
            f"Harness check: Qwen3-4B on the H100 (BF16, vLLM) scores {fmt(harness['system_exact_match'])}% RAG EM, "
            f"against {fmt(harness['reference_exact_match'])}% archived (4-bit, T4), a gap of {fmt(gap, signed=True)} points. "
            + (
                "That is within what the precision and software change can explain."
                if abs(gap) <= 5
                else "That gap is larger than a precision change explains; check the setup before using these results."
            )
        )
    unfinished, cut_short = [], []
    for system in new_systems:
        by_condition = {row["condition"]: row for row in metrics if row["system"] == system}
        if not by_condition:
            continue
        empty = [by_condition[c]["limit_without_answer"] for c in CONDITIONS if c in by_condition]
        cut = [by_condition[c]["token_limit_hits"] - by_condition[c]["limit_without_answer"] for c in CONDITIONS if c in by_condition]
        if any(empty):
            unfinished.append(f"{display_name(system)} {' / '.join(map(str, empty))}")
        if any(cut):
            cut_short.append(f"{display_name(system)} {' / '.join(map(str, cut))}")
    if unfinished:
        lines.append(
            "Answers that ran out of tokens while still reasoning, so there was no answer to score "
            "(counted as wrong; closed book / RAG / oracle): " + "; ".join(unfinished) + "."
        )
    if cut_short:
        lines.append(
            "Answers cut off at the token limit but scored on the text produced "
            "(closed book / RAG / oracle; Qwen3's limit is 24 tokens, as in the archived runs): "
            + "; ".join(cut_short) + "."
        )
    return lines


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def write_summary(
    out: Path,
    *,
    metrics: list[dict],
    latency: list[dict],
    paired: list[dict],
    aliases: list[dict],
    findings: list[str],
    provenance: dict,
    deviations: list[str],
) -> None:
    accuracy_table = markdown_table(
        ["Model", "Closed book EM", "RAG EM", "Oracle EM", "RAG F1"],
        [
            [
                display_name(system),
                fmt(find(metrics, system=system, condition="closed_book")["exact_match"]),
                fmt(find(metrics, system=system, condition="rag")["exact_match"]),
                fmt(find(metrics, system=system, condition="oracle")["exact_match"]),
                fmt(find(metrics, system=system, condition="rag")["f1"]),
            ]
            for system in dict.fromkeys(row["system"] for row in metrics)
            if find(metrics, system=system, condition="rag")
        ],
    )
    cost_table = markdown_table(
        ["Model", "Condition", "Median / mean generated tokens", "Token-limit stops (no answer)", "Median s/question", "p90 s/question"],
        [
            [
                row["name"],
                CONDITION_NAMES[row["condition"]],
                f"{fmt(row['median_generated_tokens'], 0)} / {fmt(row['mean_generated_tokens'], 0)}",
                f"{row['token_limit_hits']} ({row['limit_without_answer']})",
                fmt((find(latency, system=row["system"], condition=row["condition"]) or {}).get("median_seconds"), 2),
                fmt((find(latency, system=row["system"], condition=row["condition"]) or {}).get("p90_seconds"), 2),
            ]
            for row in metrics
            if row["source"] == "new"
        ],
    )
    paired_table = markdown_table(
        ["Model", "Against", "Condition", "EM difference (95% CI)", "Gained / lost", "McNemar p"],
        [
            [
                display_name(row["system"]),
                display_name(row["reference"]),
                CONDITION_NAMES[row["condition"]],
                f"{fmt(row['em_delta'], signed=True)} ({fmt(row['em_ci95_low'], signed=True)} to {fmt(row['em_ci95_high'], signed=True)})",
                f"{row['gained']} / {row['lost']}",
                fmt_p(row["mcnemar_p"]),
            ]
            for row in paired
        ],
    )
    alias_table = markdown_table(
        ["Model", "Answer string in passages", "Questions", "RAG EM"],
        [
            [row["name"], "yes" if row["answer_string_in_passages"] else "no", str(row["questions"]), fmt(row["exact_match"])]
            for row in aliases
        ],
    )
    text = f"""# Inkling 2 Mini on the 318 course-test questions

Generated by `scripts/analyze_inkling_course_test.py`. Do not edit by hand.

## Setup

- GPU: {provenance['gpu']}
- vLLM: {provenance['vllm']}
- Inkling 2 Mini revision `{provenance['inkling_revision']}`; Qwen3-4B-Instruct-2507 revision `{provenance['qwen3_revision']}`
- Protocol `docs/protocols/inkling-2-mini-course-test.json`, sha256 `{provenance['protocol_sha256']}`
- Code commit on the GPU machine: `{provenance['git_commit']}`
- Decoding chosen from the smoke test, before any course-test prompt: {provenance['decoding']}
- Deviations from the protocol: {'; '.join(deviations) if deviations else 'none'}

## Results in plain words

{chr(10).join('- ' + line for line in findings)}

## Accuracy (exact match and F1, percent, all 318 questions)

{accuracy_table}

## Compute per question (new runs only)

Generated tokens include the hidden reasoning. Seconds come from the 50 timed
questions per condition, sent one at a time on the same GPU with no prompt reuse.

{cost_table}

## Paired comparisons

Each row compares the same 318 questions. The interval comes from 2,000 paired
bootstrap resamples. McNemar's test uses only the questions where exactly one
of the two models is right ("gained" and "lost").

{paired_table}

## RAG by whether an accepted answer string appears in the supplied passages

{alias_table}

## How to read this

- **EM** counts answers that match an accepted answer after normalization. **F1** gives partial credit for word overlap.
- An interval that includes zero means this test set cannot tell the two models apart. Report the difference and the interval, not only the point estimate.
- With 318 questions, the interval spans roughly ±4 points, so differences of 2–3 points are not resolvable here.
- "Verbose misses" in metrics.csv are wrong answers that still contain an accepted answer, i.e. the right answer in too many words. Many of them point to formatting, not knowledge.
- Generated tokens are the most hardware-independent cost measure; seconds hold only for this GPU and vLLM build.
- Closed book measures what the model remembers; RAG measures reading the retrieved passages; oracle gives passages that contain the answer string.
- The archived Qwen3 rows ran on a T4 in 4-bit, so compare their accuracy, not their speed. The same-H100 Qwen3 row is the speed reference.

## Caveats

- The 318 course-test questions were inspected and reused in earlier experiments; this is not fresh confirmation.
- One run per setting. Greedy decoding with concurrent requests is not bit-for-bit reproducible.
- Inkling's training data may include TriviaQA; contamination is unknown for every model here.
- Inkling always loops its middle layers three times, so these runs cannot separate looping from model size.
"""
    (out / "summary.md").write_text(text, encoding="utf-8")


def write_report_table(out: Path, metrics: list[dict], latency: list[dict]) -> None:
    systems = [
        "qwen3-base-archived", "qwen3-5k-archived", "qwen3",
        *[row["system"] for row in metrics if row["system"].startswith("inkling-") and row["condition"] == "rag"],
    ]
    lines = [
        "% Generated by scripts/analyze_inkling_course_test.py. Do not edit by hand.",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Model & CB EM & RAG EM & Oracle EM & RAG tokens & RAG s/q \\\\",
        "\\midrule",
    ]
    for system in systems:
        if not find(metrics, system=system, condition="rag"):
            continue
        rag = find(metrics, system=system, condition="rag")
        timing = find(latency, system=system, condition="rag") or {}
        tokens = fmt(rag["mean_generated_tokens"], 0) if rag["source"] == "new" else "--"
        seconds = fmt(timing.get("median_seconds"), 2) if rag["source"] == "new" else "--"
        lines.append(
            f"{display_name(system).replace('%', '')} & "
            f"{fmt(find(metrics, system=system, condition='closed_book')['exact_match'])} & "
            f"{fmt(rag['exact_match'])} & "
            f"{fmt(find(metrics, system=system, condition='oracle')['exact_match'])} & "
            f"{tokens} & {seconds} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    (out / "report_table.tex").write_text("\n".join(lines), encoding="utf-8")


def per_question_rows(systems: dict, scores: dict) -> list[dict]:
    rows = []
    for system, data in systems.items():
        for (qid, condition), row in sorted(data["rows"].items()):
            score = scores[system][condition]["per_question"][qid]
            rows.append({
                "question_id": qid,
                "condition": condition,
                "system": system,
                "prediction": row["prediction"],
                "exact_match": int(bool(score["exact_match"])),
                "f1": score["f1"],
                "generated_tokens": row.get("completion_tokens"),
                "finish_reason": row.get("finish_reason"),
            })
    return rows


def analyze(args: argparse.Namespace) -> dict:
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    protocol_sha = sha256_file(args.protocol)
    bundle = load_bundle(protocol)
    archived = load_archived(bundle)
    new, deviations = load_new_runs(
        args.raw, protocol, protocol_sha, bundle,
        allow_partial=args.allow_partial,
        allow_protocol_mismatch=args.allow_protocol_mismatch,
    )
    require(new, f"no runs found under {args.raw / 'runs'}")
    systems = {**archived, **new}
    scores = score_systems(systems, bundle["answers"])
    decision_path = args.raw / "decoding_decision.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))["efforts"] if decision_path.exists() else {}
    environment_path = args.raw / "environment.json"
    environment = json.loads(environment_path.read_text(encoding="utf-8")) if environment_path.exists() else {}

    metrics = metric_rows(systems, scores, bundle["answers"], decision)
    latency = latency_rows(systems)
    bootstrap = protocol["analysis"]["bootstrap"]
    references = ["qwen3-base-archived", "qwen3-5k-archived", "qwen3"]
    targets = [label for label in new if label.startswith("inkling-")] + ["qwen3"]
    paired = paired_rows(scores, references, targets, bootstrap["seed"], bootstrap["resamples"])
    paired = [row for row in paired if not (row["system"] == "qwen3" and row["reference"] != "qwen3-base-archived")]
    if "inkling-none" in new:
        paired += paired_rows(
            scores, ["inkling-none"], [label for label in new if label in ("inkling-low", "inkling-high")],
            bootstrap["seed"], bootstrap["resamples"],
        )
    aliases = alias_rows(scores, bundle)
    findings = plain_findings(metrics, latency, paired, list(new))
    provenance = {
        "gpu": ", ".join(environment.get("gpus") or ["not recorded"]),
        "vllm": environment.get("vllm_version") or "not recorded",
        "inkling_revision": protocol["models"]["inkling"]["revision"],
        "qwen3_revision": protocol["models"]["qwen3"]["revision"],
        "protocol_sha256": protocol_sha,
        "git_commit": environment.get("git_commit") or "not recorded",
        "decoding": ", ".join(f"{effort} {choice['decoding']}" for effort, choice in decision.items()) or "not recorded",
    }

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "metrics.csv", metrics)
    write_csv(out / "latency.csv", latency)
    write_csv(out / "paired.csv", paired)
    write_csv(out / "alias_subgroups.csv", aliases)
    write_csv(out / "per_question.csv", per_question_rows(systems, scores))
    summary = {
        "schema_version": 1,
        "provenance": provenance,
        "deviations": deviations,
        "findings": findings,
        "metrics": metrics,
        "latency": latency,
        "paired": paired,
        "alias_subgroups": aliases,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_summary(out, metrics=metrics, latency=latency, paired=paired, aliases=aliases,
                  findings=findings, provenance=provenance, deviations=deviations)
    write_report_table(out, metrics, latency)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, required=True, help="the unpacked session work directory")
    parser.add_argument("--out", type=Path, required=True, help="where to write the tables")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--allow-partial", action="store_true", help="score incomplete or debug runs (not reportable)")
    parser.add_argument("--allow-protocol-mismatch", action="store_true")
    args = parser.parse_args(argv)
    try:
        summary = analyze(args)
    except AnalysisError as failure:
        print(f"STOPPED: {failure}", file=sys.stderr)
        return 2
    print(f"Wrote {args.out}/summary.md and the CSV tables.")
    for line in summary["findings"]:
        print("- " + line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
