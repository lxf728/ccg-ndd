from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.common.manifest import run_manifest
from src.eval.stats import wilson_ci
from src.store.datasets import processed_dir


PROJECT_ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = PROJECT_ROOT / "results" / "audit"
E1_DIR = PROJECT_ROOT / "results" / "e1"
FAILURE_CATEGORIES = {
    "retrieval_failure",
    "retrieval_failure_hard",
    "retrieval_failure_insufficient",
    "capability_failure",
    "single_source_confusion",
    "multi_source_confusion",
    "other_failure",
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _load_entries(dataset: str) -> dict[str, dict[str, Any]]:
    path = processed_dir(dataset) / "store.jsonl"
    with path.open("r", encoding="utf-8") as fh:
        return {str(row["entry_id"]): row for row in (json.loads(line) for line in fh if line.strip())}


def _edge_confusers(edge: dict[str, Any]) -> list[str]:
    if edge.get("type") == "multi":
        return [str(item) for item in edge.get("confuser_entry_ids", [])]
    return [str(edge.get("confuser_entry_id"))]


def _edge_targets(edge: dict[str, Any]) -> list[str]:
    return [str(item) for item in edge.get("target_entry_ids", [])]


def assert_gap(dataset: str, edges: list[dict[str, Any]]) -> None:
    entries = _load_entries(dataset)
    for edge in edges:
        for confuser in _edge_confusers(edge):
            if confuser not in entries:
                raise AssertionError(f"{dataset}: confuser missing from store: {confuser}")
            if not str(entries[confuser].get("text", "")):
                raise AssertionError(f"{dataset}: confuser has empty text: {confuser}")
            for target in _edge_targets(edge):
                if target not in entries:
                    raise AssertionError(f"{dataset}: target missing from store: {target}")
                if confuser == target:
                    raise AssertionError(f"{dataset}: confuser and target are identical: {confuser}")
                if not str(entries[target].get("text", "")):
                    raise AssertionError(f"{dataset}: target has empty text: {target}")


def _category_table(ledger: list[dict[str, Any]], stable_edges: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(ledger)
    failures = [row for row in ledger if row.get("category") in FAILURE_CATEGORIES]
    failure_count = len(failures)
    counts = Counter(str(row.get("category")) for row in ledger)
    rows = {}
    for category in sorted(counts):
        count = counts[category]
        rows[category] = {
            "count": count,
            "share_of_queries": wilson_ci(count, total),
            "share_of_failures": wilson_ci(count, failure_count) if category in FAILURE_CATEGORIES else {"estimate": 0.0, "low": 0.0, "high": 0.0},
        }
    stable_questions = {edge["question_id"] for edge in stable_edges}
    stable_single = {edge["question_id"] for edge in stable_edges if edge.get("type") == "single"}
    stable_multi = {edge["question_id"] for edge in stable_edges if edge.get("type") == "multi"}
    by_query_category: dict[str, Counter[str]] = defaultdict(Counter)
    for row in ledger:
        by_query_category[str(row.get("query_category", "unknown"))][str(row.get("category"))] += 1
    return {
        "queries": total,
        "failures": failure_count,
        "categories": rows,
        "stable_attributable": {
            "questions": len(stable_questions),
            "single_source_questions": len(stable_single),
            "multi_source_questions": len(stable_multi),
            "share_of_failures": wilson_ci(len(stable_questions), failure_count),
            "share_of_queries": wilson_ci(len(stable_questions), total),
            "single_source_share_of_attributable": wilson_ci(len(stable_single), len(stable_questions)),
            "multi_source_share_of_attributable": wilson_ci(len(stable_multi), len(stable_questions)),
        },
        "by_query_category": {category: dict(sorted(counter.items())) for category, counter in sorted(by_query_category.items())},
    }


def _pareto_question_sets(edges: list[dict[str, Any]]) -> dict[str, set[str]]:
    questions_by_confuser: dict[str, set[str]] = defaultdict(set)
    for edge in edges:
        qid = str(edge.get("question_id"))
        for confuser in _edge_confusers(edge):
            questions_by_confuser[confuser].add(qid)
    return questions_by_confuser


def _pareto_curve(edges: list[dict[str, Any]]) -> dict[str, float]:
    questions_by_confuser = _pareto_question_sets(edges)
    attributable_questions = {str(edge.get("question_id")) for edge in edges}
    if not questions_by_confuser or not attributable_questions:
        return {str(p): 0.0 for p in (1, 5, 10, 20, 50)}
    ranked = sorted(questions_by_confuser.items(), key=lambda item: (-len(item[1]), item[0]))
    curve = {}
    for p in (1, 5, 10, 20, 50):
        n = max(1, (len(ranked) * p + 99) // 100)
        covered: set[str] = set()
        for _confuser, questions in ranked[:n]:
            covered.update(questions)
        curve[str(p)] = len(covered) / len(attributable_questions)
    return curve


def _pareto_report(edges: list[dict[str, Any]]) -> dict[str, Any]:
    questions_by_confuser = _pareto_question_sets(edges)
    attributable_questions = {str(edge.get("question_id")) for edge in edges}
    return {
        "definition": "descriptive_top_p_percent_confusers_share_of_stable_attributable_questions",
        "ci": None,
        "attributable_questions": len(attributable_questions),
        "confusers": len(questions_by_confuser),
        "curve": _pareto_curve(edges),
    }


def analyze_dataset(dataset: str, bootstrap_b: int = 1000) -> dict[str, Any]:
    ledger = _read_jsonl(AUDIT_DIR / dataset / "ledger_seed13.jsonl")
    edges = _read_jsonl(AUDIT_DIR / dataset / "edges.jsonl")
    if not ledger:
        raise FileNotFoundError(f"Missing audit ledger for {dataset}; run src.audit.auditor first.")
    assert_gap(dataset, edges)
    table = _category_table(ledger, edges)
    pareto = _pareto_report(edges)
    return {"dataset": dataset, "failure_table": table, "pareto": pareto}


def gate_reading(results: list[dict[str, Any]]) -> str:
    rates = []
    for result in results:
        rate = result["failure_table"]["stable_attributable"]["share_of_failures"]["estimate"]
        rates.append((result["dataset"], rate))
    if any(rate >= 0.15 for _dataset, rate in rates):
        return "H0 PASS"
    if all(rate < 0.10 for _dataset, rate in rates):
        return "BRANCH A"
    return "BORDERLINE"


def run_e1(datasets: list[str], bootstrap_b: int = 1000) -> dict[str, Any]:
    E1_DIR.mkdir(parents=True, exist_ok=True)
    with run_manifest("src.eval.e1", {"datasets": datasets, "bootstrap_b": bootstrap_b}):
        results = [analyze_dataset(dataset, bootstrap_b=bootstrap_b) for dataset in datasets]
    summary = {"datasets": results, "gate_reading": gate_reading(results)}
    (E1_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    (E1_DIR / "tab1_failure_ledger.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    (E1_DIR / "pareto.json").write_text(
        json.dumps({result["dataset"]: result["pareto"] for result in results}, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="*", default=["longmemeval", "locomo"])
    parser.add_argument("--bootstrap-b", type=int, default=1000)
    args = parser.parse_args()
    summary = run_e1(args.datasets, bootstrap_b=args.bootstrap_b)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    print(summary["gate_reading"])


if __name__ == "__main__":
    main()
