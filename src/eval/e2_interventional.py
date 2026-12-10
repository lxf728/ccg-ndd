from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from src.audit.auditor import RESULTS_DIR as AUDIT_RESULTS_DIR
from src.audit.auditor import run_dataset_audit
from src.eval.splits import load_audit
from src.eval.stats import cluster_bootstrap
from src.store.datasets import processed_dir


PROJECT_ROOT = Path(__file__).resolve().parents[2]
E2_DIR = PROJECT_ROOT / "results" / "e2"
SUITE_PATH = PROJECT_ROOT / "data" / "suite" / "processed" / "suite.jsonl"
CONFUSION_CATEGORIES = {"single_source_confusion", "multi_source_confusion"}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _load_entries(dataset: str = "suite") -> list[dict[str, Any]]:
    with (processed_dir(dataset) / "store.jsonl").open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _source_to_entry_ids(entries: list[dict[str, Any]]) -> dict[str, list[str]]:
    mapping: dict[str, list[str]] = defaultdict(list)
    for entry in entries:
        for source_id in entry.get("source_ids", []) or []:
            mapping[str(source_id)].append(str(entry["entry_id"]))
    return {key: sorted(value) for key, value in mapping.items()}


def load_suite_records(path: Path = SUITE_PATH) -> dict[str, dict[str, Any]]:
    records = _read_jsonl(path)
    return {str(record["scenario_id"]): record for record in records}


def _probe_lookup(scenarios: dict[str, dict[str, Any]]) -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
    output = {}
    for scenario in scenarios.values():
        for probe in scenario.get("probes", []) or []:
            output[str(probe["probe_id"])] = (scenario, probe)
    return output


def _ids_for_sources(source_ids: Iterable[str], source_map: dict[str, list[str]]) -> list[str]:
    entry_ids: list[str] = []
    for source_id in source_ids:
        entry_ids.extend(source_map.get(str(source_id), []))
    return entry_ids


def build_forced_contexts(k: int = 10, limit: int | None = None) -> dict[str, list[str]]:
    scenarios = load_suite_records()
    probe_map = _probe_lookup(scenarios)
    entries = _load_entries("suite")
    entries_by_haystack: dict[str, list[str]] = defaultdict(list)
    for entry in entries:
        entries_by_haystack[str(entry.get("question_id"))].append(str(entry["entry_id"]))
    source_map = _source_to_entry_ids(entries)
    queries = [query for query in load_audit("suite") if not query.get("is_abstention")]
    if limit is not None:
        queries = queries[:limit]
    forced: dict[str, list[str]] = {}
    for query in queries:
        qid = str(query["question_id"])
        scenario, probe = probe_map[qid]
        scenario_id = str(scenario["scenario_id"])
        probe_target_ids = _ids_for_sources([str(value) for value in probe.get("target_ids", [])], source_map)
        primary_target_sources = [
            str(memory.get("memory_id"))
            for memory in scenario.get("memories", []) or []
            if bool(memory.get("is_target"))
        ]
        primary_target_ids = _ids_for_sources(primary_target_sources, source_map)
        distractor_sources = [
            str(memory.get("memory_id"))
            for memory in scenario.get("memories", []) or []
            if not bool(memory.get("is_target"))
        ]
        distractor_ids = _ids_for_sources(distractor_sources, source_map)
        filler_sources = [str(filler.get("filler_id")) for filler in scenario.get("filler_sessions", []) or []]
        filler_ids = _ids_for_sources(filler_sources, source_map)
        ordered = []
        for entry_id in probe_target_ids + primary_target_ids + distractor_ids + filler_ids + entries_by_haystack.get(scenario_id, []):
            if entry_id not in ordered:
                ordered.append(entry_id)
        forced[qid] = ordered[:k]
    return forced


def _stable_edge_qids(edges: list[dict[str, Any]]) -> set[str]:
    return {str(edge["question_id"]) for edge in edges}


def _audit_rows_with_suite_meta(ledger: list[dict[str, Any]], stable_qids: set[str]) -> list[dict[str, Any]]:
    scenarios = load_suite_records()
    probe_map = _probe_lookup(scenarios)
    rows = []
    for row in ledger:
        qid = str(row["question_id"])
        if qid not in probe_map:
            continue
        scenario, _probe = probe_map[qid]
        rows.append(
            {
                "question_id": qid,
                "scenario_id": str(scenario["scenario_id"]),
                "category": str(scenario["category"]),
                "sim_band": str(scenario["sim_band"]),
                "audit_category": str(row.get("category", "")),
                "stable_confusion": int(qid in stable_qids),
                "seed13_confusion": int(str(row.get("category", "")) in CONFUSION_CATEGORIES),
                "forced_context": bool(row.get("forced_context")),
            }
        )
    return rows


def _mean_stable_confusion(rows: list[dict[str, Any]]) -> float:
    if not rows:
        return 0.0
    return sum(int(row["stable_confusion"]) for row in rows) / len(rows)


def _grouped_rates(rows: list[dict[str, Any]], key: str, bootstrap_b: int) -> dict[str, Any]:
    output = {}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row)
    for value, group in sorted(groups.items()):
        output[value] = {
            "n": len(group),
            "stable_confusions": sum(int(row["stable_confusion"]) for row in group),
            "rate": cluster_bootstrap(
                group,
                cluster_fn=lambda row: str(row["scenario_id"]),
                metric_fn=_mean_stable_confusion,
                b=bootstrap_b,
            ),
        }
    return output


def _hc_estimates(rows: list[dict[str, Any]], bootstrap_b: int) -> dict[str, Any]:
    by_scenario: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_scenario[str(row["scenario_id"])].append(row)
    scenario_rows = []
    for scenario_id, group in sorted(by_scenario.items()):
        scenario_rows.append(
            {
                "scenario_id": scenario_id,
                "category": group[0]["category"],
                "sim_band": group[0]["sim_band"],
                "probes": len(group),
                "stable_confusion_probes": sum(int(row["stable_confusion"]) for row in group),
                "hc": _mean_stable_confusion(group),
            }
        )

    def mean_hc(sample: list[dict[str, Any]]) -> float:
        return sum(float(row["hc"]) for row in sample) / len(sample) if sample else 0.0

    by_band: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scenario_rows:
        by_band[str(row["sim_band"])].append(row)
        by_category[str(row["category"])].append(row)
    return {
        "scenarios": scenario_rows,
        "overall": cluster_bootstrap(
            scenario_rows,
            cluster_fn=lambda row: str(row["scenario_id"]),
            metric_fn=mean_hc,
            b=bootstrap_b,
        ),
        "by_sim_band": {
            key: cluster_bootstrap(value, cluster_fn=lambda row: str(row["scenario_id"]), metric_fn=mean_hc, b=bootstrap_b)
            for key, value in sorted(by_band.items())
        },
        "by_category": {
            key: cluster_bootstrap(value, cluster_fn=lambda row: str(row["scenario_id"]), metric_fn=mean_hc, b=bootstrap_b)
            for key, value in sorted(by_category.items())
        },
    }


def _prereg_snapshot() -> list[str]:
    path = PROJECT_ROOT / "registry" / "PREREG.md"
    if not path.exists():
        return []
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("Locked at commit") or "suite_" in line or "E2 final rule" in line:
            lines.append(line)
    return lines


def build_reports(bootstrap_b: int = 1000) -> dict[str, Any]:
    E2_DIR.mkdir(parents=True, exist_ok=True)
    ledger = _read_jsonl(AUDIT_RESULTS_DIR / "suite" / "ledger_seed13.jsonl")
    edges = _read_jsonl(AUDIT_RESULTS_DIR / "suite" / "edges.jsonl")
    rows = _audit_rows_with_suite_meta(ledger, _stable_edge_qids(edges))
    report = {
        "dataset": "suite",
        "prereg_snapshot": _prereg_snapshot(),
        "rows": len(rows),
        "stable_edge_questions": len(_stable_edge_qids(edges)),
        "forced_context_rows": sum(1 for row in rows if row["forced_context"]),
        "overall_rate": cluster_bootstrap(
            rows,
            cluster_fn=lambda row: str(row["scenario_id"]),
            metric_fn=_mean_stable_confusion,
            b=bootstrap_b,
        ),
        "by_sim_band": _grouped_rates(rows, "sim_band", bootstrap_b),
        "by_category": _grouped_rates(rows, "category", bootstrap_b),
        "no_conclusion": "This interventional report prints preregistered thresholds but does not make a PASS/FAIL claim.",
    }
    hc = _hc_estimates(rows, bootstrap_b)
    (E2_DIR / "interventional.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    (E2_DIR / "hc_estimates.json").write_text(json.dumps(hc, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return report


def run_interventional(
    limit: int | None = None,
    workers: int = 16,
    seeds: tuple[int, ...] = (13, 42),
    bootstrap_b: int = 1000,
) -> dict[str, Any]:
    forced_contexts = build_forced_contexts(k=10, limit=limit)
    audit_summary = run_dataset_audit("suite", limit=limit, workers=workers, seeds=seeds, forced_contexts=forced_contexts)
    report = build_reports(bootstrap_b=bootstrap_b)
    report["audit_summary"] = audit_summary
    (E2_DIR / "interventional.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--bootstrap-b", type=int, default=1000)
    parser.add_argument("--analysis-only", action="store_true", help="reuse existing suite audit ledgers")
    args = parser.parse_args()
    report = build_reports(args.bootstrap_b) if args.analysis_only else run_interventional(
        limit=args.limit,
        workers=args.workers,
        bootstrap_b=args.bootstrap_b,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    print("No PASS/FAIL conclusion is made here; inspect the preregistered rule separately.")


if __name__ == "__main__":
    main()
