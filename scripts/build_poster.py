#!/usr/bin/env python3
"""Build the A2 project poster from the archived, audited results.

The copy lives in docs/poster/source/poster.template.html. Every number and
chart on the poster is computed here from committed result files, so the
build needs no dataset, model weights or GPU:

    .venv/bin/python scripts/build_poster.py

This writes docs/poster/poster.html. When Chrome or Chromium is available
(on PATH, in the usual macOS location, in $CHROME or given with --chrome),
it also prints docs/poster/poster.pdf at A2 (420 x 594 mm), writes a PNG
preview and fails if any poster content overflows the sheet. With Ghostscript
it also writes docs/poster/poster-print.pdf, the same page with every glyph
converted to outlines, which is the file to send to a print shop.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triviaqa_rag.official_scorer import normalize_answer  # noqa: E402

POSTER = ROOT / "docs/poster"
SOURCE = POSTER / "source"
TEMPLATE = SOURCE / "poster.template.html"
QR_SVG = SOURCE / "repo-qr.svg"
OUT_HTML = POSTER / "poster.html"
OUT_PDF = POSTER / "poster.pdf"
OUT_PNG = POSTER / "poster-preview.png"
OUT_PRINT = POSTER / "poster-print.pdf"
SHEET_PX = (1587, 2245)  # 420 x 594 mm at 96 px per inch

FILES = {
    "baseline": "docs/analysis/final-test-318/six-group-summary.csv",
    "paired_local": "docs/analysis/final-test-318/paired-results.csv",
    "transitions_local": "docs/analysis/final-test-318/closed-rag-transitions.csv",
    "truncation": "docs/analysis/final-test-318/context-truncation.csv",
    "alias_groups": "docs/analysis/report-analysis-completion/qa-alias-groups.csv",
    "retrieval": "docs/analysis/report-analysis-completion/retrieval-metrics.csv",
    "qwen3_metrics": "results/colab-main-2026-11-08/main-audit/metrics.csv",
    "qwen3_pairs": "results/colab-main-2026-11-08/main-audit/paired_transitions.csv",
    "qwen3_audit": "results/colab-main-2026-11-08/main-audit/audit.json",
    "qwen3_export": "results/colab-main-2026-11-08/exports/triviaqa-main-compact-results.zip",
    "kev": "results/kev-evidence-tests-2026-11-11/metrics.csv",
}

QWEN25 = "qwen2.5_1.5b_instruct_4bit"
SMOL = "smollm2_1.7b_instruct_mlx_4bit"
CONDITIONS = ("closed_book", "rag", "oracle")

# A marked exam script: graphite on white paper, blue ballpoint for the open book,
# a highlighter for the cheat sheet and the examiner's red pen for wrong answers.
# These mirror the CSS variables in the template.
C = {
    "ink": "#1F1E1C", "ink2": "#55514B", "ink3": "#75706A",
    "rule": "#D6D2CA", "grid": "#E5E2DC", "track": "#EEEBE6", "pencil": "#B4AFA6",
    "closed": "#9A958C", "closed_hl": "#E4E1DA",
    "open": "#2346C8", "open_hl": "#CFDAFF",
    "cheat": "#E8A800", "cheat_hl": "#FFE45C",
    "red": "#D2321F",
}
SANS = "'Plex Sans', sans-serif"
MONO = "'Plex Mono', monospace"
SERIF = "'Fraunces', serif"


# ----------------------------------------------------------------- helpers

def read_csv(key: str) -> list[dict[str, str]]:
    with (ROOT / FILES[key]).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def count_of(percent: float, total: int) -> int:
    """Turn an exact-match percentage back into a whole number of questions."""
    count = round(percent * total / 100)
    if abs(count * 100 / total - percent) > 1e-6:
        raise ValueError(f"{percent} is not a whole number of {total} questions")
    return count


def check(label: str, actual, expected) -> None:
    if actual != expected:
        raise ValueError(f"{label}: archived results give {actual!r}, expected {expected!r}")


def t(x, y, text, size, family=SANS, weight=400, fill=C["ink"], anchor="start", extra="") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{extra}>{esc(text)}</text>')


def rect(x, y, w, h, fill, rx=0, extra="") -> str:
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"{extra}/>'


def line(x1, y1, x2, y2, stroke, width=2, extra="") -> str:
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
            f'stroke-width="{width}"{extra}/>')


def svg(width, height, body: list[str], label: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height:.0f}" '
            f'viewBox="0 0 {width} {height:.0f}" role="img" aria-label="{esc(label)}">'
            + "".join(body) + "</svg>")


def marker_blob(x, y, w, h, fill, tilt=-0.8) -> str:
    """A highlighter stroke, slightly tilted like the ones in the title."""
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="5" fill="{fill}" '
            f'transform="rotate({tilt} {x + w / 2:.1f} {y + h / 2:.1f})"/>')


def tick_icon(ok: bool) -> str:
    """A pen tick in graphite or a cross in red, drawn so no symbol font is needed."""
    colour = C["ink"] if ok else C["red"]
    path = "M3 11 L8 16 L17 4" if ok else "M4 4 L16 16 M16 4 L4 16"
    word = "right" if ok else "wrong"
    return (f'<svg class="mark" width="20" height="20" viewBox="0 0 20 20" role="img" aria-label="{word}">'
            f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="3.2" stroke-linecap="round" '
            f'stroke-linejoin="round"/></svg>')


# -------------------------------------------------------------------- data

def load_facts() -> dict:
    facts: dict = {}

    baseline = {(r["model_id"], r["condition"]): (float(r["exact_match_percent"]), float(r["f1_percent"]))
                for r in read_csv("baseline")}
    qwen3 = {(r["version"], r["condition"]): (float(r["exact_match"]), float(r["f1"]))
             for r in read_csv("qwen3_metrics")}
    paired = {r["question_id"]: r for r in read_csv("paired_local")}
    n_test = len(paired)
    check("test questions", n_test, 318)
    facts["n_test"] = n_test

    facts["groups"] = [
        ("Laptop · 4-bit MLX, inference only", [
            ("SmolLM2-1.7B", [baseline[SMOL, c] for c in CONDITIONS]),
            ("Qwen2.5-1.5B", [baseline[QWEN25, c] for c in CONDITIONS]),
        ]),
        ("Tesla T4 · Qwen3-4B-Instruct-2507", [
            ("Qwen3-4B", [qwen3["base", c] for c in CONDITIONS]),
            ("+ QLoRA, 1k", [qwen3["pilot_1k", c] for c in CONDITIONS]),
            ("+ QLoRA, 5k", [qwen3["main_5k", c] for c in CONDITIONS]),
        ]),
    ]
    gains = [rows[1][0] - rows[0][0] for _, group in facts["groups"] for _, rows in group]
    facts["gain_min"] = f"{min(gains):.1f}"
    facts["gain_max"] = f"{max(gains):.1f}"

    # Retrieval on the test set (strict normalized aliases, as the course defines Recall@k).
    facts["recall"] = [(k, sum(r[f"hit_at_{k}"] == "True" for r in paired.values())) for k in (1, 5, 10)]
    check("Recall@1/5/10 counts", [c for _, c in facts["recall"]], [216, 290, 299])
    facts["recall5_count"] = facts["recall"][1][1]
    facts["absent_count"] = n_test - facts["recall5_count"]

    retrieval = {(r["slice"], r["method"]): r for r in read_csv("retrieval")}
    dev = "development_[0:200]"
    hold = "holdout_[200:400]"
    facts["tfidf_r5"] = f'{float(retrieval[dev, "tfidf_cosine"]["recall_at_5_percent"]):.1f}'
    facts["bm25_r5"] = f'{float(retrieval[dev, "baseline_bm25"]["recall_at_5_percent"]):.1f}'
    holdout = {float(retrieval[hold, m]["rag_exact_match_percent"]) for m in ("baseline_bm25", "tfidf_cosine")}
    check("held-out RAG EM tie", len(holdout), 1)
    facts["holdout_em"] = f"{holdout.pop():.1f}"

    groups = {(r["model_id"], r["alias_in_supplied_context"]): r for r in read_csv("alias_groups")}
    present = groups[QWEN25, "True"]
    absent = groups[QWEN25, "False"]
    check("alias-present questions", int(present["questions"]), facts["recall5_count"])
    facts["q25_present_right"] = int(present["exact_match_correct"])
    facts["q25_present_wrong"] = int(present["exact_match_wrong"])
    facts["q25_absent_right"] = int(absent["exact_match_correct"])

    # The local truncation table covers both laptop readers, which share one evidence prefix.
    truncation = {r["condition"]: r for r in read_csv("truncation")}
    facts["oracle_truncated"] = int(truncation["oracle"]["truncated_questions"])
    check("truncated RAG prompts", int(truncation["rag"]["truncated_questions"]), 0)


    transitions = {(r["model_id"], r["transition"]): int(r["count"]) for r in read_csv("transitions_local")}
    facts["q25_transitions"] = [transitions[QWEN25, k] for k in ("both_correct", "rag_helped", "rag_hurt", "both_incorrect")]
    check("Qwen2.5 transitions", sum(facts["q25_transitions"]), n_test)
    facts["q25_fixed"], facts["q25_broken"] = facts["q25_transitions"][1:3]
    facts["smol_fixed"] = transitions[SMOL, "rag_helped"]
    facts["smol_broken"] = transitions[SMOL, "rag_hurt"]
    check("Qwen2.5 RAG right", facts["q25_transitions"][0] + facts["q25_fixed"],
          count_of(baseline[QWEN25, "rag"][0], n_test))

    # Qwen3 fine-tuning.
    audit = json.loads((ROOT / FILES["qwen3_audit"]).read_text(encoding="utf-8"))
    facts["ft_train_questions"] = f'{audit["training_rows"]:,}'
    facts["ft_updates"] = audit["successful_updates"]
    check("skipped updates", audit["skipped_updates"], 0)
    check("final checkpoint", audit["final_checkpoint_step"], facts["ft_updates"])
    pairwise = audit["analysis"]["pairwise"]
    rag_em = pairwise["base_vs_main_5k"]["paired"]["rag"]["exact_match"]
    # One decimal everywhere on the poster; the result notes keep two.
    facts["ft_delta_em"] = f'{rag_em["delta"]:.1f}'
    facts["ft_ci_low"] = f'{rag_em["ci95_low"]:.1f}'
    facts["ft_ci_high"] = f'{rag_em["ci95_high"]:.1f}'
    size = pairwise["pilot_vs_main_5k"]["paired"]["rag"]["exact_match"]
    check("5k minus 1k RAG EM", round(size["delta"], 2), 0.0)
    facts["ft_base_right"] = count_of(qwen3["base", "rag"][0], n_test)
    facts["ft_5k_right"] = count_of(qwen3["main_5k", "rag"][0], n_test)
    facts["ft_1k_right"] = count_of(qwen3["pilot_1k", "rag"][0], n_test)

    pairs = [r for r in read_csv("qwen3_pairs") if r["pair"] == "base_vs_main_5k" and r["condition"] == "rag"]
    moves = Counter(r["transition"] for r in pairs)
    facts["ft_gained"], facts["ft_lost"] = moves["gained"], moves["lost"]
    check("5k minus base, net", facts["ft_gained"] - facts["ft_lost"], facts["ft_5k_right"] - facts["ft_base_right"])

    def holds_alias(prediction: str, qid: str) -> bool:
        padded = f" {normalize_answer(prediction)} "
        aliases = [a.strip() for a in paired[qid]["normalized_aliases"].split("|")]
        return any(a and f" {a} " in padded for a in aliases)

    facts["ft_format_gains"] = sum(holds_alias(r["left_prediction"], r["question_id"])
                                   for r in pairs if r["transition"] == "gained")

    # Qwen3 + QLoRA 5k accuracy with and without an alias in its top-5 passages.
    em_5k = {r["question_id"]: r["right_em"] == "True" for r in pairs}
    hit5 = {q: r["hit_at_5"] == "True" for q, r in paired.items()}
    facts["ft_present_right"] = sum(em_5k[q] for q in paired if hit5[q])
    facts["ft_absent_right"] = sum(em_5k[q] for q in paired if not hit5[q])
    check("5k alias-present EM", round(100 * facts["ft_present_right"] / facts["recall5_count"], 2), 90.00)

    # Answer length in normalized words, from the saved RAG predictions.
    with zipfile.ZipFile(ROOT / FILES["qwen3_export"]) as archive:
        def lengths(version: str) -> Counter:
            raw = archive.read(f"predictions/course_test/{version}/rag.jsonl").decode("utf-8")
            rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
            check(f"{version} RAG predictions", len(rows), n_test)
            return Counter(min(len(normalize_answer(row["prediction"]).split()), 5) for row in rows)
        facts["len_base"] = lengths("base")
        facts["len_5k"] = lengths("main_5k")

    kev = {r["arm"]: r for r in read_csv("kev")}
    facts["kev_questions"] = {int(r["questions"]) for r in kev.values()}.pop()
    facts["kev"] = [
        (arm, count_of(float(kev[arm]["exact_match"]), facts["kev_questions"]), float(kev[arm]["mean_seconds"]))
        for arm in ("fixed_top2", "fixed_top5", "binary_sufficiency", "candidate_verifier", "passage_rerank_top2")
    ]

    facts["paired"] = paired
    facts["pairs_5k"] = {r["question_id"]: r for r in pairs}
    return facts


# ------------------------------------------------------------------ charts

def chart_conditions(groups, width=1039) -> str:
    """The main chart: closed, open and cheat-sheet EM per model, with the EM/F1 table beside it."""
    px0, px1, vmin, vmax = 188.0, 576.0, 20.0, 90.0

    def x_of(v):
        return px0 + (v - vmin) / (vmax - vmin) * (px1 - px0)

    table_x, col_w = 612.0, 142.0
    head_h, group_h, row_h, axis_h = 56.0, 36.0, 40.0, 32.0
    n_rows = sum(len(rows) for _, rows in groups)
    height = head_h + group_h * len(groups) + row_h * n_rows + axis_h
    b: list[str] = []

    heads = [("closed book", C["closed_hl"]), ("open book", C["open_hl"]), ("cheat sheet", C["cheat_hl"])]
    for i, (label, colour) in enumerate(heads):
        x = table_x + i * col_w
        b.append(marker_blob(x - 4, 4, 110, 28, colour, tilt=-1.0 + i * 0.6))
        b.append(t(x + 2, 24, label, 18, weight=500))
        b.append(t(x + 62, 50, "EM", 18, MONO, fill=C["ink3"], anchor="end"))
        b.append(t(x + 128, 50, "F1", 18, MONO, fill=C["ink3"], anchor="end"))

    top, bottom = head_h + 4, height - axis_h + 4
    for v in range(20, 91, 10):
        b.append(line(x_of(v), top, x_of(v), bottom, C["grid"], 1.5))
        b.append(t(x_of(v), height - 6, f"{v}", 18, MONO, fill=C["ink3"], anchor="middle"))
    b.append(t(px0 - 24, height - 6, "EM, %", 18, MONO, fill=C["ink3"], anchor="end"))

    # Marker key: hollow = closed book, filled = open book, diamond = cheat sheet.
    ky = 24.0
    b.append(f'<circle cx="{px0 + 8:.1f}" cy="{ky - 6:.1f}" r="7.5" fill="#FFFFFF" stroke="{C["closed"]}" stroke-width="3.5"/>')
    b.append(t(px0 + 22, ky, "closed", 18, MONO, fill=C["ink2"]))
    b.append(f'<circle cx="{px0 + 114:.1f}" cy="{ky - 6:.1f}" r="8.5" fill="{C["open"]}"/>')
    b.append(t(px0 + 128, ky, "open", 18, MONO, fill=C["ink2"]))
    b.append(f'<rect x="{px0 + 194:.1f}" y="{ky - 12.5:.1f}" width="13" height="13" fill="{C["cheat"]}" stroke="{C["ink"]}" '
             f'stroke-width="1.5" transform="rotate(45 {px0 + 200.5:.1f} {ky - 6:.1f})"/>')
    b.append(t(px0 + 216, ky, "cheat sheet", 18, MONO, fill=C["ink2"]))

    y = head_h
    smol = None
    for gi, (name, rows) in enumerate(groups):
        if gi:
            b.append(line(0, y + 2, width, y + 2, C["rule"], 1.5))
        b.append(t(0, y + 26, name, 18, fill=C["ink2"]))
        y += group_h
        for label, ((cl, cl_f1), (op, op_f1), (ch, ch_f1)) in rows:
            cy = y + row_h / 2
            b.append(t(0, cy + 7, label, 20, weight=500))
            b.append(line(px0, cy, px1, cy, C["grid"], 2, ' stroke-dasharray="1 8" stroke-linecap="round"'))
            x_cl, x_op, x_ch = x_of(cl), x_of(op), x_of(ch)
            b.append(line(x_cl + 11, cy, x_op - 18, cy, C["open"], 3))
            b.append(f'<path d="M{x_op - 20:.1f} {cy - 6:.1f} L{x_op - 10:.1f} {cy:.1f} L{x_op - 20:.1f} {cy + 6:.1f} Z" fill="{C["open"]}"/>')
            b.append(t((x_cl + x_op) / 2, cy - 8, f"+{op - cl:.1f}", 18, MONO, 500, C["open"], "middle"))
            b.append(f'<circle cx="{x_cl:.1f}" cy="{cy:.1f}" r="8.5" fill="#FFFFFF" stroke="{C["closed"]}" stroke-width="3.5"/>')
            b.append(f'<circle cx="{x_op:.1f}" cy="{cy:.1f}" r="9.5" fill="{C["open"]}"/>')
            b.append(f'<rect x="{x_ch - 7.5:.1f}" y="{cy - 7.5:.1f}" width="15" height="15" fill="{C["cheat"]}" '
                     f'stroke="{C["ink"]}" stroke-width="1.5" transform="rotate(45 {x_ch:.1f} {cy:.1f})"/>')
            for i, (em, f1) in enumerate(((cl, cl_f1), (op, op_f1), (ch, ch_f1))):
                x = table_x + i * col_w
                b.append(t(x + 62, cy + 6, f"{em:.1f}", 18, MONO, 500, anchor="end"))
                b.append(t(x + 128, cy + 6, f"{f1:.1f}", 18, MONO, 400, C["ink2"], "end"))
            if label.startswith("SmolLM2"):
                smol = (x_ch, x_op, cy)
            y += row_h

    if smol:  # SmolLM2's cheat sheet falls below its closed book: a red-pen leader under its row
        x_ch, x_op, cy = smol
        tx = x_op + 24
        lead = cy + 15
        b.append(t(tx, cy + 6, "cheat < closed", 18, MONO, 500, C["red"]))
        b.append(f'<path d="M{tx + 64:.1f} {lead:.1f} L{x_ch:.1f} {lead:.1f} L{x_ch:.1f} {cy + 11:.1f}" '
                 f'fill="none" stroke="{C["red"]}" stroke-width="2" stroke-dasharray="5 4" stroke-linejoin="round"/>')
    return svg(width, height, b, "Exact match for five models in three conditions, with the EM and F1 table")


def chart_recall(recall, n_test, width=708) -> str:
    bx, bw, row_h = 80.0, 420.0, 36.0
    b: list[str] = []
    for i, (k, hits) in enumerate(recall):
        y = i * row_h
        share = hits / n_test
        b.append(t(0, y + 24, f"top {k}", 18, MONO, fill=C["ink2"]))
        b.append(rect(bx, y + 5, bw, 26, C["track"]))
        b.append(rect(bx, y + 5, bw * share, 26, C["open"] if k == 5 else C["pencil"]))
        b.append(t(bx + bw + 16, y + 24, f"{100 * share:.1f}%", 18, MONO, 500))
        b.append(t(width, y + 24, f"{hits}/{n_test}", 18, MONO, fill=C["ink3"], anchor="end"))
    b.append(t(bx + bw * recall[1][1] / n_test - 10, row_h + 24, "what the model reads", 18, MONO, 400, "#FFFFFF", "end"))
    return svg(width, row_h * len(recall), b, "Recall at 1, 5 and 10 on the test set")


def chart_present(rows, models, width=708) -> str:
    """Two-by-two table: EM with and without a gold alias in the top 5, per reader."""
    col_x, bar_w = (264.0, 492.0), 200.0
    b: list[str] = []
    for x, name in zip(col_x, models):
        b.append(t(x, 18, name, 18, weight=500, fill=C["ink2"]))
    b.append(line(0, 28, width, 28, C["ink"], 1.5))
    y = 30.0
    for title, total, cells in rows:
        b.append(t(0, y + 26, title, 18, weight=500))
        b.append(t(0, y + 48, f"{total} questions", 18, MONO, fill=C["ink3"]))
        for x, right in zip(col_x, cells):
            share = right / total
            b.append(t(x, y + 30, f"{100 * share:.1f}%", 28, SERIF, 500, C["ink"],
                       ' style="font-variation-settings: \'SOFT\' 60, \'opsz\' 48"'))
            b.append(t(x + bar_w, y + 30, f"{right}/{total}", 18, MONO, fill=C["ink3"], anchor="end"))
            b.append(rect(x, y + 40, bar_w, 6, C["track"]))
            b.append(rect(x, y + 40, bar_w * share, 6, C["ink"]))
        y += 56
        b.append(line(0, y - 2, width, y - 2, C["rule"], 1.5))
    return svg(width, y, b, "Exact match with and without the answer in the top five passages")


def chart_waffle(categories, width=708, rows=9, cols=36, cell=15.0, gap=4.0) -> str:
    """One square per question, filled column by column, with a key underneath."""
    pitch = cell + gap
    grid_h = rows * pitch - gap
    if sum(c[0] for c in categories) > rows * cols:
        raise ValueError("waffle grid too small")
    b: list[str] = []
    index = 0
    for count, fill, *_ in categories:
        for _ in range(count):
            col, row = divmod(index, rows)
            b.append(rect(col * pitch, row * pitch, cell, cell, fill, 2))
            index += 1
    ky = grid_h + 16
    step = width / len(categories)
    for i, (count, fill, colour, caption) in enumerate(categories):
        x = i * step
        b.append(rect(x, ky + 10, 14, 14, fill, 2))
        b.append(t(x + 24, ky + 26, f"{count}", 30, SERIF, 500, colour, "start",
                   ' style="font-variation-settings: \'SOFT\' 60, \'opsz\' 48"'))
        b.append(t(x, ky + 50, caption, 18, fill=C["ink2"]))
    return svg(width, ky + 56, b, "Closed-book to open-book transitions, one square per question")


def chart_kev(arms, width=708) -> str:
    height = 244
    x0, x1, y0, y1 = 64.0, 690.0, 24.0, 184.0
    smin, smax, cmin, cmax = 0.25, 0.85, 9.0, 16.0

    def sx(s):
        return x0 + (s - smin) / (smax - smin) * (x1 - x0)

    def sy(c):
        return y1 - (c - cmin) / (cmax - cmin) * (y1 - y0)

    b: list[str] = []
    for c in range(10, 17, 2):
        b.append(line(x0, sy(c), x1, sy(c), C["grid"], 1.5))
        b.append(t(x0 - 12, sy(c) + 6, f"{c}", 18, MONO, fill=C["ink3"], anchor="end"))
    for s in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        b.append(line(sx(s), y1, sx(s), y1 + 8, C["ink3"], 1.5))
        b.append(t(sx(s), y1 + 28, f"{s:.1f}", 18, MONO, fill=C["ink3"], anchor="middle"))
    b.append(line(x0, y1, x1, y1, C["ink"], 1.5))
    b.append(t(x0 - 12, 10, "right answers, of 30", 18, MONO, fill=C["ink3"]))
    b.append(t(x1, y1 + 56, "seconds per question, laptop", 18, MONO, fill=C["ink3"], anchor="end"))
    b.append(t(x0, y1 + 56, "better: up and left", 18, MONO, 500, C["open"]))

    labels = {
        "fixed_top2": ("fixed top-2", 20, 7, "start"),
        "fixed_top5": ("fixed top-5", -20, 7, "end"),
        "binary_sufficiency": ("Kev: enough evidence?", -20, 7, "end"),
        "candidate_verifier": ("Kev: check the answer", -20, 7, "end"),
        "passage_rerank_top2": ("Kev: rank 5, keep 2", -18, 6, "end"),
    }
    for arm, right, seconds in arms:
        x, y = sx(seconds), sy(right)
        label, dx, dy, anchor = labels[arm]
        if arm.startswith("fixed"):
            fill = C["open"] if arm == "fixed_top5" else C["ink2"]
            b.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="10" fill="{fill}"/>')
        else:
            b.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8.5" fill="#FFFFFF" stroke="{C["ink"]}" stroke-width="3"/>')
        b.append(t(x + dx, y + dy, f"{label} · {right}", 18, SANS, 500 if arm == "fixed_top5" else 400,
                   C["open"] if arm == "fixed_top5" else C["ink"], anchor))
    return svg(width, height, b, "Kev variants: accuracy against time per question")


def passage_strip() -> str:
    """Five tiny pages: one holds the answer (highlighted), the rest are BM25 distractors."""
    b: list[str] = []
    for i in range(5):
        x = i * 27.0
        gold = i == 1
        b.append(rect(x, 0, 22, 32, C["cheat_hl"] if gold else "#FFFFFF", 2,
                      f' stroke="{C["ink"] if gold else C["pencil"]}" stroke-width="1.5"'))
        for j in range(3):
            b.append(line(x + 5, 8 + j * 7, x + 17 - (4 if j == 2 else 0), 8 + j * 7, C["ink2"] if gold else C["pencil"], 1.5))
    return svg(130, 32, b, "One passage with the answer among BM25 distractors")


# ---------------------------------------------------------------- examples

def example_rows(facts) -> str:
    """Two real test questions: one that retrieval fixed for Qwen2.5 and one that it broke."""
    paired = facts["paired"]
    picks = [
        ("tc_2580", "Habsburg castle’s country?", (False, True)),
        ("qz_3393", "Name of the Jaws shark?", (True, False)),
    ]
    out = []
    for qid, short, expected in picks:
        row = paired[qid]
        closed = row[f"{QWEN25}_closed_book_prediction"].rstrip(".")
        rag = row[f"{QWEN25}_rag_prediction"].rstrip(".")
        marks = (float(row[f"{QWEN25}_closed_book_em"]) == 1.0, float(row[f"{QWEN25}_rag_em"]) == 1.0)
        check(f"{qid} transition", marks, expected)
        out.append(f'<tr><td class="qq">{esc(short)}</td>'
                   f'<td class="out">{esc(closed)}{tick_icon(marks[0])}</td>'
                   f'<td class="out">{esc(rag)}{tick_icon(marks[1])}</td></tr>')
    check("Habsburg answer in passages", paired["tc_2580"]["rag_supplied_alias_hit"], "True")
    check("Jaws answer outside top 10", paired["qz_3393"]["hit_at_10"], "False")
    return "".join(out)


def before_after(facts) -> str:
    paired, pairs = facts["paired"], facts["pairs_5k"]
    picks = [
        ("bb_6957", "Lent lasts how many days?", "gained"),
        ("qg_1091", "Cluedo: who’s missing?", "gained"),
        ("jp_3960", "Atoll of US nuclear tests?", "lost"),
    ]
    out = []
    for qid, short, expected in picks:
        row = pairs[qid]
        check(f"{qid} 5k transition", row["transition"], expected)
        if qid == "bb_6957":
            check(f"{qid} base answer already holds the alias", _holds(paired, qid, row["left_prediction"]), True)
        base_ok, tuned_ok = row["left_em"] == "True", row["right_em"] == "True"
        out.append(
            f'<tr><td class="qq">{esc(short)}</td>'
            f'<td class="out">{esc(row["left_prediction"])}{tick_icon(base_ok)}</td>'
            f'<td class="out">{esc(row["right_prediction"])}{tick_icon(tuned_ok)}</td></tr>')
    return "".join(out)


def _holds(paired, qid, prediction) -> bool:
    padded = f" {normalize_answer(prediction)} "
    return any(a.strip() and f" {a.strip()} " in padded for a in paired[qid]["normalized_aliases"].split("|"))


def qr_markup() -> str:
    raw = QR_SVG.read_text(encoding="utf-8")
    raw = re.sub(r"<\?xml[^>]*>", "", raw).strip()
    raw = re.sub(r'<path fill="#0{6,8}"[^>]*/>', "", raw)
    return raw.replace("<svg ", '<svg role="img" aria-label="QR code: github.com/edoardobesteghi/triviaqa-rag" ', 1)


# ------------------------------------------------------------------- build

def build_html(facts) -> str:
    n_test = facts["n_test"]
    lb, l5 = facts["len_base"], facts["len_5k"]
    check("5+ word answers, base", lb[5], 35)
    check("5+ word answers, 5k", l5[5], 6)
    values = {
        "n_test": n_test,
        "n_validation": "7,900",
        "n_train": "53,988",
        "gain_min": facts["gain_min"],
        "gain_max": facts["gain_max"],
        "oracle_truncated": facts["oracle_truncated"],
        "recall5_count": facts["recall5_count"],
        "holdout_em": facts["holdout_em"],
        "q25_present_wrong": facts["q25_present_wrong"],
        "q25_absent_right": facts["q25_absent_right"],
        "q25_fixed": facts["q25_fixed"],
        "q25_broken": facts["q25_broken"],
        "smol_fixed": facts["smol_fixed"],
        "smol_broken": facts["smol_broken"],
        "ft_base_right": facts["ft_base_right"],
        "ft_5k_right": facts["ft_5k_right"],
        "ft_1k_right": facts["ft_1k_right"],
        "ft_train_questions": facts["ft_train_questions"],
        "ft_updates": facts["ft_updates"],
        "ft_delta_em": facts["ft_delta_em"],
        "ft_ci_low": facts["ft_ci_low"],
        "ft_ci_high": facts["ft_ci_high"],
        "ft_gained": facts["ft_gained"],
        "ft_format_gains": facts["ft_format_gains"],
        "kev_questions": facts["kev_questions"],
        "len_long_base": lb[5],
        "len_long_5k": l5[5],
        "chart_conditions": chart_conditions(facts["groups"]),
        "chart_recall": chart_recall(facts["recall"], n_test),
        "chart_present": chart_present([
            ("Answer in its top 5", facts["recall5_count"], (facts["q25_present_right"], facts["ft_present_right"])),
            ("Answer not in top 5", facts["absent_count"], (facts["q25_absent_right"], facts["ft_absent_right"])),
        ], ("Qwen2.5-1.5B", "Qwen3-4B + QLoRA 5k")),
        "chart_waffle": chart_waffle([
            (facts["q25_transitions"][0], C["pencil"], C["ink"], "right both times"),
            (facts["q25_transitions"][1], C["open"], C["open"], "fixed by reading"),
            (facts["q25_transitions"][2], C["red"], C["red"], "broken by reading"),
            (facts["q25_transitions"][3], C["track"], C["ink2"], "wrong both times"),
        ]),
        "chart_kev": chart_kev(facts["kev"]),
        "passage_strip": passage_strip(),
        "example_rows": example_rows(facts),
        "before_after": before_after(facts),
        "qr_svg": qr_markup(),
    }
    return Template(TEMPLATE.read_text(encoding="utf-8")).substitute(values)


OVERFLOW_PROBE = """
<script>
addEventListener('load', () => document.fonts.ready.then(() => {
  const sheet = document.querySelector('.poster').getBoundingClientRect();
  const bad = [];
  for (const el of document.querySelectorAll('.poster *')) {
    const r = el.getBoundingClientRect();
    const name = el.getAttribute('class') || el.tagName.toLowerCase();
    if (r.width && (r.bottom > sheet.bottom - 40 + 1 || r.right > sheet.right - 40 + 1)) bad.push(name);
    if (el.scrollWidth > el.clientWidth + 1 && getComputedStyle(el).overflowX === 'hidden') bad.push('clipped:' + name);
  }
  document.body.setAttribute('data-overflow', bad.slice(0, 12).join('|') || 'none');
}));
</script>
"""


def find_chrome(explicit: str | None) -> str | None:
    candidates = [explicit, os.environ.get("CHROME")]
    candidates += [shutil.which(name) for name in
                   ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome")]
    candidates += ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                   "/Applications/Chromium.app/Contents/MacOS/Chromium"]
    candidates += sorted(Path.home().glob(".cache/puppeteer/chrome/*/chrome-*/chrome"), reverse=True)
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def chrome(binary: str, *args: str) -> subprocess.CompletedProcess:
    base = [binary, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
            "--allow-file-access-from-files", "--virtual-time-budget=15000"]
    return subprocess.run(base + list(args), check=True, capture_output=True, text=True, timeout=180)


def render(binary: str) -> None:
    # Overflow probe: render a copy with a measuring script and read the result back from the DOM.
    with tempfile.NamedTemporaryFile("w", suffix=".html", dir=POSTER, delete=False, encoding="utf-8") as probe:
        probe.write(OUT_HTML.read_text(encoding="utf-8").replace("</body>", OVERFLOW_PROBE + "</body>"))
    try:
        dom = chrome(binary, f"--window-size={SHEET_PX[0]},{SHEET_PX[1]}", "--dump-dom", Path(probe.name).as_uri()).stdout
    finally:
        os.unlink(probe.name)
    found = re.search(r'data-overflow="([^"]*)"', dom)
    if not found:
        raise RuntimeError("Chrome did not report the overflow check")
    if found.group(1) != "none":
        raise RuntimeError(f"content runs past the sheet margins: {found.group(1)}")
    chrome(binary, "--no-pdf-header-footer", f"--print-to-pdf={OUT_PDF}", OUT_HTML.as_uri())
    chrome(binary, f"--window-size={SHEET_PX[0]},{SHEET_PX[1]}", "--force-device-scale-factor=0.75",
           f"--screenshot={OUT_PNG}", OUT_HTML.as_uri())


def outline_for_print() -> bool:
    """Write a copy with every glyph converted to vector outlines, so no print shop RIP has to handle fonts."""
    gs = shutil.which("gs")
    if not gs:
        return False
    subprocess.run([gs, "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER", "-sDEVICE=pdfwrite", "-dNoOutputFonts",
                    "-dCompatibilityLevel=1.7", "-dAutoRotatePages=/None", f"-sOutputFile={OUT_PRINT}", str(OUT_PDF)],
                   check=True, timeout=300)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chrome", help="Chrome or Chromium executable used to print the PDF")
    parser.add_argument("--html-only", action="store_true", help="write poster.html and skip the PDF")
    args = parser.parse_args()

    facts = load_facts()
    OUT_HTML.write_text(build_html(facts), encoding="utf-8")
    print(f"wrote {OUT_HTML.relative_to(ROOT)}")
    if args.html_only:
        return 0
    binary = find_chrome(args.chrome)
    if not binary:
        print("Chrome/Chromium not found: open poster.html in Chrome and print it to PDF "
              "(the page size is set to A2, margins none, background graphics on), or pass --chrome.")
        return 0
    render(binary)
    print(f"wrote {OUT_PDF.relative_to(ROOT)} and {OUT_PNG.relative_to(ROOT)}")
    if outline_for_print():
        print(f"wrote {OUT_PRINT.relative_to(ROOT)} (fonts converted to outlines, for the print shop)")
    else:
        print("Ghostscript not found: skipped poster-print.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
