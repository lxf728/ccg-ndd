from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.store.build_store import build_store
from src.store.datasets import processed_dir


SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
SPLIT_QUERY_KEYS = ("question_id", "haystack_id", "question", "gold", "category", "is_abstention", "timestamp")


def _load_queries(dataset: str) -> list[dict[str, Any]]:
    query_path = processed_dir(dataset) / "queries.json"
    if not query_path.exists():
        build_store(dataset)
    queries = json.loads(query_path.read_text(encoding="utf-8"))
    if dataset == "locomo" and (processed_dir(dataset) / "sampled_300.json").exists():
        sampled = json.loads((processed_dir(dataset) / "sampled_300.json").read_text(encoding="utf-8"))
        sampled_ids = {record["question_id"] for record in sampled}
        queries = [query for query in queries if query["question_id"] in sampled_ids]
    return queries


def stratified_split(records: list[dict[str, Any]], seed: int = 13, audit_ratio: float = 0.6) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(str(record.get("category", "unknown")), []).append(record)
    audit: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    for _, group in sorted(groups.items()):
        items = list(group)
        rng.shuffle(items)
        cut = int(round(len(items) * audit_ratio))
        if len(items) > 1:
            cut = min(max(cut, 1), len(items) - 1)
        audit.extend(items[:cut])
        test.extend(items[cut:])
    key = lambda item: str(item["question_id"])
    return sorted(audit, key=key), sorted(test, key=key)


def _split_record(record: dict[str, Any]) -> dict[str, Any]:
    return {key: record.get(key) for key in SPLIT_QUERY_KEYS if key in record}


def make_dataset_splits(dataset: str) -> dict[str, int]:
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    queries = _load_queries(dataset)
    audit, test = stratified_split(queries, seed=13)
    audit_records = [_split_record(record) for record in audit]
    test_records = [_split_record(record) for record in test]
    (SPLIT_DIR / f"{dataset}_audit.json").write_text(json.dumps(audit_records, ensure_ascii=False, indent=2), encoding="utf-8")
    (SPLIT_DIR / f"{dataset}_test.json").write_text(json.dumps(test_records, ensure_ascii=False, indent=2), encoding="utf-8")
    if dataset == "locomo" and (processed_dir(dataset) / "future_split.json").exists():
        future = json.loads((processed_dir(dataset) / "future_split.json").read_text(encoding="utf-8"))
        (SPLIT_DIR / "locomo_future.json").write_text(json.dumps(future, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"audit": len(audit), "test": len(test)}


def main() -> None:
    summary = {dataset: make_dataset_splits(dataset) for dataset in ("longmemeval", "locomo")}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
