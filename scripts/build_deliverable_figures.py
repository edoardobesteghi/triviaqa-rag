from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
import argparse
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "triviaqa-matplotlib"),
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
ANALYSIS = ROOT / "docs/analysis/final-test-318"
OUTPUT = ROOT / "docs/figures/final-evaluation"

MODEL_LABELS = {
    "qwen2.5_1.5b_instruct_4bit": "Qwen2.5 1.5B 4-bit",
    "smollm2_1.7b_instruct_mlx_4bit": "SmolLM2 1.7B 4-bit",
}
CONDITION_LABELS = {
    "closed_book": "Closed",
    "rag": "RAG",
    "oracle": "Oracle",
}
COLORS = {
    "qwen": "#176B87",
    "smol": "#D97706",
    "em": "#356F8C",
    "f1": "#D48412",
    "retrieval": "#176B87",
    "context": "#2B8A3E",
    "oracle": "#B42318",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def read_scores(analysis: Path) -> list[dict]:
    with (analysis / "six-group-summary.csv").open(
        newline="",
        encoding="utf-8",
    ) as handle:
        return list(csv.DictReader(handle))


def read_retrieval(analysis: Path) -> dict:
    with (analysis / "retrieval-replay.csv").open(
        newline="",
        encoding="utf-8",
    ) as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 318:
        raise ValueError(f"expected 318 retrieval rows, got {len(rows)}")
    if len({row["question_id"] for row in rows}) != 318:
        raise ValueError("retrieval CSV contains duplicate question IDs")

    def rate(field: str) -> float:
        return sum(row[field] == "True" for row in rows) / len(rows)

    return {
        "hit_at_1": rate("hit_at_1"),
        "hit_at_5": rate("hit_at_5"),
        "hit_at_10": rate("hit_at_10"),
        "rag_supplied_alias_coverage": rate("rag_supplied_alias_hit"),
        "oracle_supplied_alias_coverage": rate("oracle_supplied_alias_hit"),
        "oracle_candidate_coverage": (
            sum(int(row["oracle_candidate_chunks"]) > 0 for row in rows)
            / len(rows)
        ),
    }


def save(fig, stem: str, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output / f"{stem}.pdf",
        bbox_inches="tight",
        metadata={
            "Title": stem.replace("-", " ").title(),
            "Author": "Edoardo Besteghi and Luka Sagolj",
            "Subject": "ATNLP course project",
        },
    )
    fig.savefig(output / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def score_plot(rows: list[dict], output: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.titlesize": 15,
            "axes.labelsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
        }
    )
    fig, ax = plt.subplots(figsize=(10.2, 4.0), constrained_layout=True)
    positions = np.arange(len(rows))
    width = 0.36
    em = [float(row["exact_match_percent"]) for row in rows]
    f1 = [float(row["f1_percent"]) for row in rows]
    bars_em = ax.bar(
        positions - width / 2,
        em,
        width,
        color=COLORS["em"],
        label="EM",
    )
    bars_f1 = ax.bar(
        positions + width / 2,
        f1,
        width,
        color=COLORS["f1"],
        label="F1",
    )
    for bars, values in ((bars_em, em), (bars_f1, f1)):
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 1.2,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    labels = [
        f"{'Q' if row['model_id'].startswith('qwen') else 'S'}\n"
        f"{CONDITION_LABELS[row['condition']]}"
        for row in rows
    ]
    ax.set_xticks(positions, labels)
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_ylabel("Official score (%)")
    ax.set_xlabel("Model / condition (Q=Qwen, S=SmolLM2)")
    ax.set_title("Frozen test exact match and F1")
    ax.grid(axis="y", color="#D9DEE3", linewidth=0.8)
    ax.set_axisbelow(True)
    for boundary in (2.5,):
        ax.axvline(boundary, color="#9AA4AD", linewidth=0.9, linestyle="--")
    ax.legend(ncol=2, loc="upper left", frameon=False)
    save(fig, "final-test-scores", output)


def retrieval_plot(retrieval: dict, output: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.titlesize": 15,
            "axes.labelsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
        }
    )
    labels = [
        "Alias hit@1",
        "Alias hit@5",
        "Alias hit@10",
        "RAG supplied",
        "Oracle supplied",
        "Oracle candidate",
    ]
    values = 100 * np.array(
        [
            retrieval["hit_at_1"],
            retrieval["hit_at_5"],
            retrieval["hit_at_10"],
            retrieval["rag_supplied_alias_coverage"],
            retrieval["oracle_supplied_alias_coverage"],
            retrieval["oracle_candidate_coverage"],
        ]
    )
    colors = [
        COLORS["retrieval"],
        COLORS["retrieval"],
        COLORS["retrieval"],
        COLORS["context"],
        COLORS["oracle"],
        "#6B7280",
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    bars = ax.bar(
        np.arange(len(labels)),
        values,
        color=colors,
        width=0.7,
        label="Alias coverage",
    )
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.2,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_xticks(np.arange(len(labels)), labels, rotation=18, ha="right")
    ax.set_ylim(0, 105)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_ylabel("Coverage (%)")
    ax.set_title("Retrieval and supplied-context alias coverage")
    ax.grid(axis="y", color="#D9DEE3", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=False)
    save(fig, "retrieval-coverage", output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis-dir", type=Path, default=ANALYSIS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    rows = read_scores(args.analysis_dir)
    if len(rows) != 6:
        raise ValueError(f"expected six score groups, got {len(rows)}")
    retrieval = read_retrieval(args.analysis_dir)
    score_plot(rows, args.output_dir)
    retrieval_plot(retrieval, args.output_dir)
    manifest = {
        "inputs": {
            "six_group_summary_sha256": sha256(
                args.analysis_dir / "six-group-summary.csv"
            ),
            "retrieval_replay_sha256": sha256(
                args.analysis_dir / "retrieval-replay.csv"
            ),
        },
        "outputs": {
            path.name: sha256(path)
            for path in sorted(args.output_dir.glob("*"))
            if path.suffix in {".pdf", ".png"}
        },
        "generator": {
            "matplotlib": matplotlib.__version__,
            "module": "scripts/build_deliverable_figures.py",
        },
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
