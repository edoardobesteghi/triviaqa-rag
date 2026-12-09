# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.6"]
# ///
"""Rebuild the README figure with `uv run scripts/plot_rag_exact_matches.py`."""

import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory


ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "results/colab-main-2026-11-08/main-audit/paired_transitions.csv"
OUTPUT = ROOT / "docs/figures/rag-exact-matches.png"


def rag_transitions() -> Counter[str]:
    counts = Counter()
    seen_ids = set()
    outcomes = {
        ("True", "True"): "both_correct",
        ("False", "True"): "gained",
        ("True", "False"): "lost",
        ("False", "False"): "both_incorrect",
    }
    with PAIRS.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if (row["condition"], row["left_version"], row["right_version"]) != (
                "rag", "base", "main_5k"
            ):
                continue
            question_id = row["question_id"]
            if not question_id or question_id in seen_ids:
                raise ValueError(f"Missing or duplicate paired question ID: {question_id!r}")
            outcome = outcomes[row["left_em"], row["right_em"]]
            if row["transition"] != outcome:
                raise ValueError(f"Audited transition disagrees with scores for {question_id}")
            seen_ids.add(question_id)
            counts[outcome] += 1
    if not counts:
        raise ValueError(f"No paired base/5k RAG results found in {PAIRS}")
    return counts


def main() -> None:
    counts = rag_transitions()
    gained, lost = counts["gained"], counts["lost"]
    net = gained - lost
    ink, muted = "#172D3B", "#415764"
    fig = plt.figure(figsize=(7.85, 3.37), facecolor="white")
    fig.text(0.035, 0.82, f"{net:+d} exact matches after fine-tuning",
             fontsize=25, color=ink, weight="bold")
    fig.text(0.035, 0.68, f"Base vs. 5k QLoRA adapter  ·  RAG  ·  {counts.total()} test questions",
             fontsize=16, color=muted)

    ax = fig.add_axes((0.31, 0.25, 0.57, 0.35))
    ax.set_xlim(0, max(gained, lost, 1))
    ax.set_ylim(-0.45, 1.45)
    ax.set_axis_off()
    label_coordinates = blended_transform_factory(fig.transFigure, ax.transData)
    for y, label, value, color in (
        (1, "Adapter only", gained, "#087B71"),
        (0, "Base only", lost, "#91612E"),
    ):
        ax.barh(y, value, height=0.46, color=color)
        ax.text(0.035, y, label, transform=label_coordinates,
                va="center", fontsize=17, color=ink)
        ax.annotate(str(value), (value, y), xytext=(7, 0), textcoords="offset points",
                    va="center", fontsize=19, weight="bold", color=ink)

    fig.add_artist(plt.Line2D([0.035, 0.965], [0.20, 0.20], transform=fig.transFigure,
                              linewidth=0.8, color="#C8D1D4"))
    fig.text(0.035, 0.07,
             f"Both models matched {counts['both_correct']}  ·  Neither matched {counts['both_incorrect']}",
             fontsize=16, color=muted)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180, metadata={"Title": "Paired exact matches under RAG"})
    plt.close(fig)


if __name__ == "__main__":
    main()
