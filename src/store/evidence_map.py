from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from src.store.datasets import processed_dir


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_store(dataset: str) -> list[dict[str, Any]]:
    store_path = processed_dir(dataset) / "store.jsonl"
    if not store_path.exists():
        return []
    with store_path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _load_queries(dataset: str) -> list[dict[str, Any]]:
    query_path = processed_dir(dataset) / "queries.json"
    if not query_path.exists():
        return []
    return list(_load_json(query_path))


def _ref_values(ref: Any) -> tuple[str, str, str, set[str]]:
    if isinstance(ref, dict):
        entry_id = str(ref.get("entry_id") or ref.get("id") or "")
        session_id = str(
            ref.get("session_id")
            or ref.get("session")
            or ref.get("session_idx")
            or ref.get("session_index")
            or ref.get("conversation_id")
            or ""
        )
        round_id = str(
            ref.get("round_id")
            or ref.get("turn_id")
            or ref.get("round")
            or ref.get("turn")
            or ref.get("idx")
            or ref.get("index")
            or ""
        )
        source_values = set()
        for key in ("source_id", "source_ids", "dia_id", "dia_ids"):
            value = ref.get(key)
            if isinstance(value, list):
                source_values.update(str(item) for item in value)
            elif value is not None:
                source_values.add(str(value))
        return entry_id, session_id, round_id, source_values
    ref_text = str(ref)
    return "", "", "", {ref_text}


def map_query_evidence(query: dict[str, Any], entries: list[dict[str, Any]]) -> list[str]:
    haystack_entries = [entry for entry in entries if entry.get("question_id") == query.get("haystack_id", query.get("question_id"))]
    mapped: set[str] = set()
    for ref in query.get("evidence_refs", []) or []:
        entry_ref, session_ref, round_ref, source_refs = _ref_values(ref)
        if entry_ref:
            for entry in haystack_entries:
                if entry.get("entry_id") == entry_ref:
                    mapped.add(str(entry["entry_id"]))
            continue
        if session_ref and round_ref:
            for entry in haystack_entries:
                if str(entry.get("session_id")) == session_ref and str(entry.get("round_id")) == round_ref:
                    mapped.add(str(entry["entry_id"]))
            continue
        if not source_refs:
            continue
        for entry in haystack_entries:
            source_ids = {str(value) for value in entry.get("source_ids", [])}
            if source_ids.intersection(source_refs):
                mapped.add(str(entry["entry_id"]))
    return sorted(mapped)


def build_evidence_map(dataset: str, seed: int = 13) -> dict[str, list[str]]:
    out_dir = processed_dir(dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = _load_store(dataset)
    queries = _load_queries(dataset)
    mapping = {str(query["question_id"]): map_query_evidence(query, entries) for query in queries}
    (out_dir / "evidence_map.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    unmapped = [
        {
            "question_id": query["question_id"],
            "haystack_id": query.get("haystack_id"),
            "category": query.get("category"),
            "question": query.get("question"),
            "gold": query.get("gold"),
            "evidence_refs": query.get("evidence_refs", []),
        }
        for query in queries
        if not query.get("is_abstention") and not mapping.get(str(query["question_id"]))
    ]
    (out_dir / "evidence_unmapped.json").write_text(json.dumps(unmapped, ensure_ascii=False, indent=2), encoding="utf-8")
    non_abstention = [query for query in queries if not query.get("is_abstention")]
    stats = {
        "dataset": dataset,
        "queries": len(queries),
        "non_abstention_queries": len(non_abstention),
        "unmapped_non_abstention": len(unmapped),
        "unmapped_ratio": len(unmapped) / len(non_abstention) if non_abstention else 0,
    }
    (out_dir / "evidence_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    write_check_file(dataset, queries, entries, mapping, seed=seed)
    return mapping


def write_check_file(
    dataset: str,
    queries: list[dict[str, Any]],
    entries: list[dict[str, Any]],
    mapping: dict[str, list[str]],
    seed: int = 13,
) -> None:
    rng = random.Random(seed)
    sample_size = min(50, len(queries))
    sample = rng.sample(queries, sample_size) if sample_size else []
    entries_by_id = {str(entry["entry_id"]): entry for entry in entries}
    lines = [f"# Evidence Check 50: {dataset}", ""]
    for idx, query in enumerate(sample, 1):
        qid = str(query["question_id"])
        lines.extend(
            [
                f"## {idx}. {qid}",
                "",
                f"- Category: {query.get('category', 'unknown')}",
                f"- Abstention: {query.get('is_abstention', False)}",
                f"- Question: {query.get('question', '')}",
                f"- Gold: {query.get('gold', '')}",
                "- Mapped entries:",
                "",
            ]
        )
        for entry_id in mapping.get(qid, []):
            entry = entries_by_id.get(entry_id)
            if entry is None:
                continue
            lines.extend(
                [
                    f"### {entry_id}",
                    f"- Session: {entry.get('session_id')} Round: {entry.get('round_id')} Chunk: {entry.get('chunk_idx')}",
                    "",
                    str(entry.get("text", "")),
                    "",
                ]
            )
        if not mapping.get(qid):
            lines.extend(["No mapped evidence.", ""])
    (processed_dir(dataset) / "evidence_check_50.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="longmemeval")
    args = parser.parse_args()
    build_evidence_map(args.dataset)


if __name__ == "__main__":
    main()
