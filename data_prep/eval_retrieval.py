#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieve.hybrid import HybridRetriever
from src.retrieve.dense import warn_if_cuda_visible_unset
from src.store.build_store import build_store
from src.store.datasets import processed_dir


def _ensure_store(dataset: str) -> None:
    if not (processed_dir(dataset) / "store.jsonl").exists():
        build_store(dataset)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_dataset(dataset: str) -> dict[str, Any]:
    _ensure_store(dataset)
    out_dir = processed_dir(dataset)
    queries = _load_json(out_dir / "queries.json")
    if dataset == "locomo" and (out_dir / "sampled_300.json").exists():
        sampled_ids = {item["question_id"] for item in _load_json(out_dir / "sampled_300.json")}
        queries = [query for query in queries if query["question_id"] in sampled_ids]
    evidence_map = _load_json(out_dir / "evidence_map.json")
    retriever = HybridRetriever.from_dataset(dataset)

    rows: list[dict[str, Any]] = []
    any_hits = 0
    all_hits = 0
    mrr_any = 0.0
    mrr_all = 0.0
    evaluated = 0
    for query in queries:
        if query.get("is_abstention"):
            continue
        evidence = set(evidence_map.get(query["question_id"], []))
        if not evidence:
            continue
        evaluated += 1
        retrieved = retriever.retrieve(query["question_id"], query.get("question", ""))
        retrieved_ids = [entry["entry_id"] for entry in retrieved]
        ranks = {entry_id: rank for rank, entry_id in enumerate(retrieved_ids, 1)}
        hit_ids = evidence & set(retrieved_ids)
        any_hit = bool(hit_ids)
        all_hit = evidence.issubset(set(retrieved_ids))
        any_hits += int(any_hit)
        all_hits += int(all_hit)
        if any_hit:
            mrr_any += 1.0 / min(ranks[entry_id] for entry_id in hit_ids)
        if all_hit:
            mrr_all += 1.0 / max(ranks[entry_id] for entry_id in evidence)
        rows.append(
            {
                "question_id": query["question_id"],
                "evidence": sorted(evidence),
                "retrieved": retrieved_ids,
                "any_hit": any_hit,
                "all_hit": all_hit,
            }
        )

    report = {
        "dataset": dataset,
        "evaluated_queries": evaluated,
        "recall_at_10_any_hit": any_hits / evaluated if evaluated else 0,
        "recall_at_10_all_hit": all_hits / evaluated if evaluated else 0,
        "mrr_any_hit": mrr_any / evaluated if evaluated else 0,
        "mrr_all_hit": mrr_all / evaluated if evaluated else 0,
        "rows": rows,
    }
    (out_dir / "retrieval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    warn_if_cuda_visible_unset()
    reports = [evaluate_dataset(dataset) for dataset in ("longmemeval", "locomo")]
    summary = [
        {key: value for key, value in report.items() if key != "rows"}
        for report in reports
    ]
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
