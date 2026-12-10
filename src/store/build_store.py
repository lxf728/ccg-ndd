from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import Any

from src.common.tokens import count_tokens_batch, split_text_by_tokens_with_counts, tokenizer_backend
from src.store.datasets import DatasetBundle, HaystackRecord, load_dataset_bundle, processed_dir, write_queries
from src.store.evidence_map import build_evidence_map


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _round_text(user: str, assistant: str, dataset: str) -> str:
    if dataset in {"locomo", "demo_locomo"}:
        return "\n".join(part for part in (user, assistant) if part).strip()
    if assistant:
        return f"User: {user}\nAssistant: {assistant}".strip()
    return f"User: {user}".strip()


def build_store(dataset: str, allow_token_fallback: bool | None = None) -> dict[str, Any]:
    bundle = load_dataset_bundle(dataset)
    if allow_token_fallback is None:
        allow_token_fallback = bundle.source in {"demo", "synthetic"}
    out_dir = processed_dir(dataset)
    out_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    round_count = 0
    split_round_count = 0
    token_counts: list[int] = []
    chunks_per_round: Counter[int] = Counter()
    round_items: list[tuple[HaystackRecord, Any, str]] = []

    for haystack in bundle.haystacks:
        for round_record in haystack.rounds:
            text = _round_text(round_record.user, round_record.assistant, dataset)
            round_items.append((haystack, round_record, text))

    initial_counts = count_tokens_batch(
        [text for _haystack, _round_record, text in round_items],
        allow_fallback=allow_token_fallback,
    )
    for (haystack, round_record, text), initial_count in zip(round_items, initial_counts):
        round_count += 1
        chunks = split_text_by_tokens_with_counts(
            text,
            max_tokens=256,
            allow_fallback=allow_token_fallback,
            initial_count=initial_count,
        )
        if len(chunks) > 1:
            split_round_count += 1
        chunks_per_round[len(chunks)] += 1
        for chunk_idx, (chunk, token_count) in enumerate(chunks):
            token_counts.append(token_count)
            entry_id = f"{haystack.haystack_id}::{round_record.session_id}::{round_record.round_id}::{chunk_idx}"
            entries.append(
                {
                    "entry_id": entry_id,
                    "question_id": haystack.haystack_id,
                    "session_id": round_record.session_id,
                    "round_id": round_record.round_id,
                    "chunk_idx": chunk_idx,
                    "timestamp": round_record.timestamp,
                    "text": chunk,
                    "token_count": token_count,
                    "source_ids": list(round_record.source_ids),
                }
            )

    store_path = out_dir / "store.jsonl"
    with store_path.open("w", encoding="utf-8") as fh:
        for entry in entries:
            fh.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")

    queries = write_queries(dataset, bundle)
    evidence_mapping = build_evidence_map(dataset)
    stats = _store_stats(
        bundle,
        entries,
        queries,
        round_count,
        split_round_count,
        token_counts,
        chunks_per_round,
        evidence_mapping,
        allow_token_fallback=allow_token_fallback,
    )
    if bundle.source != "demo" and stats["evidence"]["unmapped_ratio"] > 0.05:
        raise RuntimeError(
            f"{dataset} evidence unmapped ratio {stats['evidence']['unmapped_ratio']:.3f} exceeds 5%; "
            "fix the schema parser before continuing."
        )
    if dataset == "longmemeval" and bundle.source != "demo" and stats["evidence"]["size_distribution"]["median"] > 8:
        raise RuntimeError(
            f"LongMemEval evidence median size {stats['evidence']['size_distribution']['median']} exceeds 8; "
            "check source_id uniqueness and evidence mapping."
        )
    (out_dir / "store_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return stats


def _store_stats(
    bundle: DatasetBundle,
    entries: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    round_count: int,
    split_round_count: int,
    token_counts: list[int],
    chunks_per_round: Counter[int],
    evidence_mapping: dict[str, list[str]],
    allow_token_fallback: bool,
) -> dict[str, Any]:
    by_haystack = Counter(entry["question_id"] for entry in entries)
    category_counts = Counter(str(query.get("category", "unknown")) for query in queries)
    non_abstention = [query for query in queries if not query.get("is_abstention")]
    unmapped = [
        query
        for query in non_abstention
        if not evidence_mapping.get(str(query.get("question_id")))
    ]
    evidence_sizes = [
        len(evidence_mapping.get(str(query.get("question_id")), []))
        for query in non_abstention
        if evidence_mapping.get(str(query.get("question_id")))
    ]
    return {
        "dataset": bundle.dataset,
        "source": bundle.source,
        "raw_path": bundle.raw_path,
        "parser_metadata": bundle.metadata,
        "tokenizer_backend": tokenizer_backend(allow_fallback=allow_token_fallback),
        "haystacks": len(bundle.haystacks),
        "queries": len(queries),
        "entries": len(entries),
        "rounds": round_count,
        "split_rounds": split_round_count,
        "split_ratio": split_round_count / round_count if round_count else 0,
        "entries_per_haystack": {
            "min": min(by_haystack.values()) if by_haystack else 0,
            "max": max(by_haystack.values()) if by_haystack else 0,
            "mean": mean(by_haystack.values()) if by_haystack else 0,
        },
        "token_distribution": {
            "min": min(token_counts) if token_counts else 0,
            "max": max(token_counts) if token_counts else 0,
            "mean": mean(token_counts) if token_counts else 0,
        },
        "chunks_per_round": dict(sorted(chunks_per_round.items())),
        "category_counts": dict(sorted(category_counts.items())),
        "sample_haystack_ids": [haystack.haystack_id for haystack in bundle.haystacks[:10]],
        "evidence": {
            "non_abstention_queries": len(non_abstention),
            "unmapped_non_abstention": len(unmapped),
            "unmapped_ratio": len(unmapped) / len(non_abstention) if non_abstention else 0,
            "size_distribution": {
                "min": min(evidence_sizes) if evidence_sizes else 0,
                "max": max(evidence_sizes) if evidence_sizes else 0,
                "mean": mean(evidence_sizes) if evidence_sizes else 0,
                "median": median(evidence_sizes) if evidence_sizes else 0,
            },
        },
    }


def _parse_dataset_arg(argv: list[str]) -> str:
    dataset = "longmemeval"
    for arg in argv:
        if arg.startswith("dataset="):
            dataset = arg.split("=", 1)[1]
        elif arg in {"longmemeval", "longmemeval_m", "locomo", "suite"}:
            dataset = arg
    return dataset


def main() -> None:
    import sys

    dataset = _parse_dataset_arg(sys.argv[1:])
    stats = build_store(dataset)
    print(json.dumps({"dataset": dataset, "stats": stats}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
