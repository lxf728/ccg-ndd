#!/usr/bin/env python3
"""Verify the released three- and five-family relation-panel statistics.

The three-family panel is recomputed from its released item-level labels.  Its
statistics must match the original-panel block stored with the frozen
five-family extension.  The script makes no model or network calls and writes
no files.
"""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BASE_PANEL = ROOT / "results/experiments/relation_panel/panel_raw.jsonl"
EXTENDED_REPORT = ROOT / "results/experiments/relation_panel_ext/report.json"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    z = 1.959963984540054
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    cats = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def fleiss_kappa(rows: list[list[str]]) -> float:
    cats = sorted({label for row in rows for label in row})
    n_raters = len(rows[0])
    counts = [[row.count(label) for label in cats] for row in rows]
    p_cat = [sum(column) / (len(rows) * n_raters) for column in zip(*counts)]
    p_i = [
        (sum(count * count for count in row) - n_raters)
        / (n_raters * (n_raters - 1))
        for row in counts
    ]
    p_bar = sum(p_i) / len(p_i)
    pe = sum(p * p for p in p_cat)
    return (p_bar - pe) / (1 - pe) if pe < 1 else float("nan")


def analyze(all_rows: list[dict[str, Any]], models: list[str]) -> dict[str, Any]:
    by_item: dict[str, dict[str, dict[str, Any]]] = {}
    for row in all_rows:
        if row["model"] in models:
            by_item.setdefault(row["item_id"], {})[row["model"]] = row
    complete = {
        item_id: values
        for item_id, values in by_item.items()
        if len(values) == len(models)
    }
    items = sorted(complete)

    def binary(record: dict[str, Any]) -> str:
        return "yes" if record.get("both_can_be_true") == "yes" else "not_yes"

    fine = {model: [complete[item][model]["relation"] for item in items] for model in models}
    binary_values = {
        model: [binary(complete[item][model]) for item in items] for model in models
    }
    pair_fine = {
        f"{left} vs {right}": round(cohen_kappa(fine[left], fine[right]), 3)
        for left, right in itertools.combinations(models, 2)
    }
    pair_binary = {
        f"{left} vs {right}": round(
            cohen_kappa(binary_values[left], binary_values[right]), 3
        )
        for left, right in itertools.combinations(models, 2)
    }

    votes = [
        [binary_values[model][index] for model in models]
        for index in range(len(items))
    ]
    majority_yes = sum(
        1 for vote in votes if vote.count("yes") > len(models) / 2
    )
    unanimous_yes = sum(1 for vote in votes if all(value == "yes" for value in vote))
    fine_votes = [
        [fine[model][index] for model in models] for index in range(len(items))
    ]
    majority_fine: list[str] = []
    for vote in fine_votes:
        label, count = Counter(vote).most_common(1)[0]
        majority_fine.append(label if count > len(models) / 2 else "NO_MAJORITY")

    no_majority = sum(label == "NO_MAJORITY" for label in majority_fine)
    conflict_majority = sum(label == "direct_conflict" for label in majority_fine)
    conflict_bound = conflict_majority + no_majority
    per_model_yes = {
        model: sum(value == "yes" for value in binary_values[model]) for model in models
    }

    return {
        "models": models,
        "n_items_complete": len(items),
        "binary_both_can_be_true": {
            "per_model_yes": per_model_yes,
            "per_model_yes_rate": {
                model: round(count / len(items), 4)
                for model, count in per_model_yes.items()
            },
            "majority_yes": majority_yes,
            "majority_yes_rate": round(majority_yes / len(items), 4),
            "majority_yes_wilson95": [
                round(value, 4) for value in wilson(majority_yes, len(items))
            ],
            "unanimous_yes": unanimous_yes,
            "unanimous_yes_rate": round(unanimous_yes / len(items), 4),
            "unanimous_yes_wilson95": [
                round(value, 4) for value in wilson(unanimous_yes, len(items))
            ],
            "any_dissent_items": len(items) - unanimous_yes,
            "pairwise_cohen_kappa": pair_binary,
            "fleiss_kappa": round(fleiss_kappa(votes), 3),
        },
        "fine_grained_relation": {
            "pairwise_cohen_kappa": pair_fine,
            "fleiss_kappa": round(fleiss_kappa(fine_votes), 3),
            "majority_distribution": dict(
                Counter(label for label in majority_fine if label != "NO_MAJORITY")
            ),
            "no_majority_items": no_majority,
            "direct_conflict_majority": conflict_majority,
            "conflict_upper_bound_no_majority_to_conflict": {
                "k": conflict_bound,
                "n": len(items),
                "rate": round(conflict_bound / len(items), 4),
                "wilson95": [
                    round(value, 4) for value in wilson(conflict_bound, len(items))
                ],
            },
        },
    }


def main() -> int:
    base_rows = read_jsonl(BASE_PANEL)
    models = sorted({row["model"] for row in base_rows})
    recomputed = analyze(base_rows, models)
    frozen = json.loads(EXTENDED_REPORT.read_text(encoding="utf-8"))
    if recomputed != frozen.get("original_panel"):
        raise RuntimeError("recomputed three-family panel does not match the frozen report")

    extended = frozen.get("extended_panel")
    if not isinstance(extended, dict):
        raise RuntimeError("frozen five-family panel is missing")
    if extended.get("n_items_complete") != 223 or len(extended.get("models", [])) != 5:
        raise RuntimeError("unexpected five-family panel denominator")

    print(
        json.dumps(
            {
                "three_family_panel": recomputed,
                "five_family_panel": extended,
                "verification": "passed",
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
