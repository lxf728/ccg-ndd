from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


CHECK_COLUMNS = (
    "check_memories_true",
    "check_non_contradictory",
    "check_distractor_confusable",
    "check_query_blind",
    "check_question_answerable",
    "check_gold_unique",
    "check_no_ambiguity",
)


def _load(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = {}
        for row in csv.DictReader(fh):
            row_id = row.get("probe_id") or row.get("scenario_id")
            rows[str(row_id)] = row
        return rows


def _norm(value: str) -> str:
    text = value.strip().lower()
    if text in {"pass", "p", "yes", "y", "1", "true"}:
        return "pass"
    if text in {"fail", "f", "no", "n", "0", "false"}:
        return "fail"
    return ""


def _kappa(pairs: list[tuple[str, str]]) -> dict[str, float]:
    pairs = [(a, b) for a, b in pairs if a and b]
    total = len(pairs)
    if total == 0:
        return {"n": 0, "agreement": 0.0, "kappa": 0.0}
    agree = sum(1 for a, b in pairs if a == b)
    left = Counter(a for a, _ in pairs)
    right = Counter(b for _, b in pairs)
    labels = set(left).union(right)
    expected = sum((left[label] / total) * (right[label] / total) for label in labels)
    observed = agree / total
    kappa = 1.0 if expected == 1.0 and observed == 1.0 else (observed - expected) / (1 - expected) if expected < 1 else 0.0
    return {"n": total, "agreement": observed, "kappa": kappa}


def annotation_stats(annotator_1: Path, annotator_2: Path) -> dict[str, Any]:
    left = _load(annotator_1)
    right = _load(annotator_2)
    shared = sorted(set(left).intersection(right))
    by_column = {}
    all_pairs: list[tuple[str, str]] = []
    for column in CHECK_COLUMNS:
        pairs = [(_norm(left[item].get(column, "")), _norm(right[item].get(column, ""))) for item in shared]
        by_column[column] = _kappa(pairs)
        all_pairs.extend(pairs)
    return {
        "annotator_1": str(annotator_1),
        "annotator_2": str(annotator_2),
        "shared_items": len(shared),
        "columns": by_column,
        "overall": _kappa(all_pairs),
        "required_kappa": 0.8,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("annotator_1", type=Path)
    parser.add_argument("annotator_2", type=Path)
    args = parser.parse_args()
    print(json.dumps(annotation_stats(args.annotator_1, args.annotator_2), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
