"""Verify the published per-question scores against all 14 aggregate rows."""

import csv
import json
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / "results"


def load_summary(run):
    return json.loads((RESULTS / run / "summary.json").read_text())


def expected_groups():
    controller = load_summary("kev-development-2026-11-11")
    option_order = load_summary("kev-top2-three-tests-2026-11-11")
    semantic = load_summary("kev-evidence-tests-2026-11-11")
    groups = {}
    for arm, summary in controller["conditions"].items():
        groups["controller", "", arm] = summary
    for trial, test in option_order["tests"].items():
        for arm, summary in test["arms"].items():
            groups["option_order", trial, arm] = summary
    for arm, summary in semantic["arms"].items():
        groups["semantic", "", arm] = summary
    return groups


def verify_scores():
    with (HERE / "qa_scores.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    groups = defaultdict(list)
    keys = set()
    for row in rows:
        group = row["phase"], row["trial"], row["arm"]
        key = (*group, row["question_id"])
        if key in keys:
            raise ValueError(f"duplicate score row: {key}")
        keys.add(key)
        if float(row["exact_match"]) not in (0, 1) or not 0 <= float(row["f1"]) <= 1:
            raise ValueError(f"invalid official score: {key}")
        if int(row["abstained"]) not in (0, 1) or int(row["expansions"]) not in (0, 1):
            raise ValueError(f"invalid decision count: {key}")
        for field in ("generator_calls", "controller_calls", "seconds",
                      "generator_input_tokens", "controller_input_tokens"):
            if float(row[field]) < 0:
                raise ValueError(f"negative cost: {key}, {field}")
        groups[group].append(row)

    expected = expected_groups()
    if len(rows) != 420 or set(groups) != set(expected):
        raise ValueError("incomplete score archive")

    question_ids = {r["question_id"] for r in rows}
    if len(question_ids) != 30:
        raise ValueError("expected 30 unique questions")

    for group, summary in expected.items():
        members = groups[group]
        if {r["question_id"] for r in members} != question_ids or len(members) != 30:
            raise ValueError(f"question coverage mismatch: {group}")

        def avg(field):
            return mean(float(r[field]) for r in members)

        actual = {
            "exact_match": 100 * avg("exact_match"),
            "f1": 100 * avg("f1"),
            "abstentions": sum(int(r["abstained"]) for r in members),
            "mean_seconds": avg("seconds"),
            "mean_generator_input_tokens": avg("generator_input_tokens"),
            "mean_controller_input_tokens": avg("controller_input_tokens"),
        }
        expansion_key = "total_expansions" if group[0] == "controller" else "retrieval_expansions"
        actual[expansion_key] = sum(int(r["expansions"]) for r in members)
        if group[0] == "semantic":
            actual["mean_generator_calls"] = avg("generator_calls")
            actual["mean_controller_calls"] = avg("controller_calls")
        for field, value in actual.items():
            if not isclose(value, summary[field], rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError(f"{group}, {field}: {value} != {summary[field]}")
        print(f"{' / '.join(part for part in group if part)}: "
              f"EM {actual['exact_match']:.2f}, F1 {actual['f1']:.2f}")

    print("Verified 420 score rows, 30 questions and 14 aggregate rows.")


if __name__ == "__main__":
    verify_scores()
