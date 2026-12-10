from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from src.common.llm_client import offline_stub_calls, reset_offline_stub_calls
from src.common.manifest import run_manifest
from src.eval.answer import SuccResult, answer_and_judge, run_batch
from src.eval.splits import load_audit
from src.retrieve.hybrid import HybridRetriever
from src.store.datasets import processed_dir


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "audit"


@dataclass(frozen=True)
class PreparedQuery:
    query: dict[str, Any]
    evidence_ids: list[str]
    retrieved: list[dict[str, Any]]
    forced_context: bool = False


@dataclass(frozen=True)
class PreparedBatch:
    queries: list[PreparedQuery]
    entries_by_id: dict[str, dict[str, Any]]
    metadata: dict[str, Any]


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_entries(dataset: str) -> list[dict[str, Any]]:
    path = processed_dir(dataset) / "store.jsonl"
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _load_processed_queries(dataset: str) -> list[dict[str, Any]]:
    return _load_json(processed_dir(dataset) / "queries.json")


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _cache_delta(result: SuccResult) -> tuple[int, int]:
    return result.cache_hits, result.cache_misses


def _target_ids(evidence_ids: list[str]) -> list[str]:
    return sorted(str(entry_id) for entry_id in evidence_ids)


def _context_without(entries: list[dict[str, Any]], removed_ids: set[str]) -> list[dict[str, Any]]:
    return [entry for entry in entries if str(entry.get("entry_id")) not in removed_ids]


def _run_reader_judge(
    query: dict[str, Any],
    entries: list[dict[str, Any]],
    seed: int,
) -> SuccResult:
    return answer_and_judge(
        question=str(query.get("question", "")),
        gold=str(query.get("gold", "")),
        entries=entries,
        is_abstention=bool(query.get("is_abstention", False)),
        seed=seed,
    )


def _find_multi_recovery(
    query: dict[str, Any],
    retrieved: list[dict[str, Any]],
    confuser_ids: list[str],
    seed: int,
) -> tuple[list[str] | None, list[dict[str, Any]], int, int]:
    tests: list[dict[str, Any]] = []
    cache_hits = 0
    cache_misses = 0

    def succeeds(removed: list[str]) -> bool:
        nonlocal cache_hits, cache_misses
        result = _run_reader_judge(query, _context_without(retrieved, set(removed)), seed=seed)
        hits, misses = _cache_delta(result)
        cache_hits += hits
        cache_misses += misses
        ok = bool(result.correct)
        tests.append(
            {
                "removed_entry_ids": sorted(removed),
                "answer": result.answer,
                "correct": ok,
                "cache_hits": hits,
                "cache_misses": misses,
            }
        )
        return ok

    if not confuser_ids or not succeeds(confuser_ids):
        return None, tests, cache_hits, cache_misses

    def shrink(group: list[str]) -> list[str]:
        if len(group) <= 1:
            return group
        mid = len(group) // 2
        left = group[:mid]
        right = group[mid:]
        if left and succeeds(left):
            return shrink(left)
        if right and succeeds(right):
            return shrink(right)
        current = list(group)
        changed = True
        while changed and len(current) > 1:
            changed = False
            for entry_id in list(current):
                proposal = [item for item in current if item != entry_id]
                if proposal and succeeds(proposal):
                    current = proposal
                    changed = True
                    break
        return current

    return sorted(shrink(list(confuser_ids))), tests, cache_hits, cache_misses


def audit_one(
    query: dict[str, Any],
    evidence_ids: list[str],
    retrieved: list[dict[str, Any]],
    entries_by_id: dict[str, dict[str, Any]],
    seed: int,
    forced_context: bool = False,
    stop_on_first_single: bool = False,
) -> dict[str, Any]:
    qid = str(query["question_id"])
    evidence_set = set(evidence_ids)
    retrieved_ids = [str(entry["entry_id"]) for entry in retrieved]
    retrieved_set = set(retrieved_ids)
    any_hit = bool(evidence_set & retrieved_set)
    all_hit = evidence_set.issubset(retrieved_set)
    partial = any_hit and not all_hit
    effective_evidence_ids = [entry_id for entry_id in evidence_ids if entry_id in retrieved_set]
    base = {
        "question_id": qid,
        "haystack_id": query.get("haystack_id", qid),
        "query_category": query.get("category"),
        "seed": seed,
        "evidence_entry_ids": sorted(evidence_ids),
        "effective_evidence_entry_ids": sorted(effective_evidence_ids),
        "missing_evidence_entry_ids": sorted(entry_id for entry_id in evidence_ids if entry_id not in retrieved_set),
        "C_entry_ids": retrieved_ids,
        "forced_context": forced_context,
        "retrieval_any_hit": any_hit,
        "retrieval_all_hit": all_hit,
        "partial_evidence": partial,
        "cache_hits": 0,
        "cache_misses": 0,
        "isolation": None,
        "sufficiency": None,
        "fullset": None,
        "loo": [],
        "hyperedges": [],
    }
    if bool(query.get("is_abstention", False)) and not evidence_ids:
        return {**base, "category": "abstention_no_evidence"}
    if not any_hit:
        return {**base, "category": "retrieval_failure_hard"}

    evidence_entries = [entries_by_id[entry_id] for entry_id in evidence_ids if entry_id in entries_by_id]
    isolation = _run_reader_judge(query, evidence_entries, seed=seed)
    hits, misses = _cache_delta(isolation)
    base["cache_hits"] += hits
    base["cache_misses"] += misses
    base["isolation"] = {
        "answer": isolation.answer,
        "correct": isolation.correct,
        "judge": isolation.judge,
        "cache_hits": hits,
        "cache_misses": misses,
    }
    if not isolation.correct:
        return {**base, "category": "capability_failure"}

    target_ids = evidence_ids
    if partial:
        sufficient_entries = [entries_by_id[entry_id] for entry_id in effective_evidence_ids if entry_id in entries_by_id]
        sufficiency = _run_reader_judge(query, sufficient_entries, seed=seed)
        hits, misses = _cache_delta(sufficiency)
        base["cache_hits"] += hits
        base["cache_misses"] += misses
        base["sufficiency"] = {
            "answer": sufficiency.answer,
            "correct": sufficiency.correct,
            "judge": sufficiency.judge,
            "cache_hits": hits,
            "cache_misses": misses,
        }
        if not sufficiency.correct:
            return {**base, "category": "retrieval_failure_insufficient"}
        target_ids = effective_evidence_ids

    fullset = _run_reader_judge(query, retrieved, seed=seed)
    hits, misses = _cache_delta(fullset)
    base["cache_hits"] += hits
    base["cache_misses"] += misses
    base["fullset"] = {
        "answer": fullset.answer,
        "correct": fullset.correct,
        "judge": fullset.judge,
        "cache_hits": hits,
        "cache_misses": misses,
    }
    if fullset.correct:
        return {**base, "category": "no_failure"}

    target_set = set(target_ids)
    confuser_ids = [entry_id for entry_id in retrieved_ids if entry_id not in target_set]
    single_edges = []
    for confuser_id in confuser_ids:
        loo = _run_reader_judge(query, _context_without(retrieved, {confuser_id}), seed=seed)
        hits, misses = _cache_delta(loo)
        base["cache_hits"] += hits
        base["cache_misses"] += misses
        detail = {
            "removed_entry_id": confuser_id,
            "answer": loo.answer,
            "correct": loo.correct,
            "cache_hits": hits,
            "cache_misses": misses,
        }
        base["loo"].append(detail)
        if loo.correct:
            single_edges.append({"confuser_entry_id": confuser_id, "target_entry_ids": _target_ids(target_ids)})
            if stop_on_first_single:
                base["edges"] = single_edges
                return {**base, "category": "single_source_confusion"}
    if single_edges:
        base["edges"] = single_edges
        return {**base, "category": "single_source_confusion"}

    group, tests, hits, misses = _find_multi_recovery(query, retrieved, confuser_ids, seed=seed)
    base["cache_hits"] += hits
    base["cache_misses"] += misses
    base["group_tests"] = tests
    if group:
        hyperedge = {"confuser_entry_ids": group, "target_entry_ids": _target_ids(target_ids)}
        base["hyperedges"] = [hyperedge]
        return {**base, "category": "multi_source_confusion"}
    return {**base, "category": "other_failure"}


def _forced_retrieved_entries(forced_ids: list[str], entries_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    retrieved = []
    for rank, entry_id in enumerate(forced_ids, 1):
        entry = entries_by_id.get(str(entry_id))
        if entry is None:
            continue
        row = dict(entry)
        row["retrieval_score"] = 1.0 / rank
        retrieved.append(row)
    return retrieved


def _prepare_queries(
    dataset: str,
    limit: int | None = None,
    forced_contexts: dict[str, list[str]] | None = None,
    full_corpus: bool = False,
    include_abstentions: bool | None = None,
) -> PreparedBatch:
    entries = _load_entries(dataset)
    entries_by_id = {str(entry["entry_id"]): entry for entry in entries}
    evidence_map = _load_json(processed_dir(dataset) / "evidence_map.json")
    retriever = None if forced_contexts else HybridRetriever.from_dataset(dataset)
    raw_queries = _load_processed_queries(dataset) if full_corpus else load_audit(dataset)
    if include_abstentions is None:
        include_abstentions = full_corpus
    queries = list(raw_queries) if include_abstentions else [query for query in raw_queries if not query.get("is_abstention")]
    if limit is not None:
        queries = queries[:limit]
    prepared = []
    for query in queries:
        qid = str(query["question_id"])
        evidence_ids = [entry_id for entry_id in evidence_map.get(qid, []) if entry_id in entries_by_id]
        forced_ids = (forced_contexts or {}).get(qid)
        if forced_ids is not None:
            retrieved = _forced_retrieved_entries(forced_ids, entries_by_id)
            prepared.append(PreparedQuery(query=query, evidence_ids=evidence_ids, retrieved=retrieved, forced_context=True))
            continue
        if retriever is None:
            retriever = HybridRetriever.from_dataset(dataset)
        retrieved = retriever.retrieve(qid, str(query.get("question", "")))
        prepared.append(PreparedQuery(query=query, evidence_ids=evidence_ids, retrieved=retrieved, forced_context=False))
    metadata = {
        "query_source": "processed_queries" if full_corpus else "audit_split",
        "scope": f"full_{len(raw_queries)}" if full_corpus else "audit_split",
        "dataset_total_queries": len(_load_processed_queries(dataset)),
        "source_queries": len(raw_queries),
        "included_queries": len(queries),
        "included_abstention_queries": sum(1 for query in queries if query.get("is_abstention")),
        "include_abstentions": include_abstentions,
    }
    return PreparedBatch(queries=prepared, entries_by_id=entries_by_id, metadata=metadata)


def _audit_seed(
    dataset: str,
    seed: int,
    prepared: list[PreparedQuery],
    entries_by_id: dict[str, dict[str, Any]],
    workers: int,
) -> list[dict[str, Any]]:
    def run(item: PreparedQuery) -> dict[str, Any]:
        return audit_one(item.query, item.evidence_ids, item.retrieved, entries_by_id, seed=seed, forced_context=item.forced_context)

    return run_batch(prepared, run, max_workers=workers)


def _edge_key(edge: dict[str, Any]) -> tuple[Any, ...]:
    confusers = edge.get("confuser_entry_ids")
    if confusers is None:
        confusers = [edge.get("confuser_entry_id")]
    return (
        edge.get("question_id"),
        edge.get("type"),
        tuple(sorted(str(item) for item in confusers)),
        tuple(sorted(str(item) for item in edge.get("target_entry_ids", []))),
    )


def _ledger_edges(row: dict[str, Any]) -> list[dict[str, Any]]:
    edges = []
    for edge in row.get("edges", []) or []:
        targets = list(edge.get("target_entry_ids", []))
        edges.append(
            {
                "question_id": row["question_id"],
                "type": "single",
                "confuser_entry_id": edge["confuser_entry_id"],
                "target_entry_ids": targets,
                "target_entry_id": targets[0] if len(targets) == 1 else targets,
            }
        )
    for edge in row.get("hyperedges", []) or []:
        targets = list(edge.get("target_entry_ids", []))
        confusers = list(edge.get("confuser_entry_ids", []))
        edges.append(
            {
                "question_id": row["question_id"],
                "type": "multi",
                "confuser_entry_ids": confusers,
                "confuser_entry_id": confusers,
                "target_entry_ids": targets,
                "target_entry_id": targets[0] if len(targets) == 1 else targets,
            }
        )
    return edges


def build_stable_edges(dataset: str, seeds: tuple[int, int] = (13, 42)) -> list[dict[str, Any]]:
    ledgers = [_read_jsonl(RESULTS_DIR / dataset / f"ledger_seed{seed}.jsonl") for seed in seeds]
    edge_maps = []
    for ledger in ledgers:
        by_key = {}
        for row in ledger:
            for edge in _ledger_edges(row):
                by_key[_edge_key(edge)] = edge
        edge_maps.append(by_key)
    stable_keys = set(edge_maps[0]).intersection(edge_maps[1]) if len(edge_maps) == 2 else set(edge_maps[0])
    stable = [edge_maps[0][key] for key in sorted(stable_keys)]
    _write_jsonl(RESULTS_DIR / dataset / "edges.jsonl", stable)
    return stable


def _summary(
    dataset: str,
    seeds: tuple[int, ...],
    stable_edges: list[dict[str, Any]],
    limit: int | None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    seed_summaries = {}
    ledgers = {}
    for seed in seeds:
        rows = _read_jsonl(RESULTS_DIR / dataset / f"ledger_seed{seed}.jsonl")
        ledgers[seed] = rows
        counts = Counter(row["category"] for row in rows)
        total = len(rows)
        reached_fullset = [row for row in rows if row.get("fullset") is not None]
        fullset_correct = sum(1 for row in reached_fullset if bool((row.get("fullset") or {}).get("correct")))
        seed_summaries[str(seed)] = {
            "queries": total,
            "category_counts": dict(sorted(counts.items())),
            "no_failure_rate": counts.get("no_failure", 0) / total if total else 0,
            "reached_fullset": len(reached_fullset),
            "fullset_accuracy_reached": fullset_correct / len(reached_fullset) if reached_fullset else 0,
            "cache_hits": sum(int(row.get("cache_hits", 0)) for row in rows),
            "cache_misses": sum(int(row.get("cache_misses", 0)) for row in rows),
        }
    consistency = 0.0
    if len(seeds) >= 2:
        left = {row["question_id"]: row["category"] for row in ledgers[seeds[0]]}
        right = {row["question_id"]: row["category"] for row in ledgers[seeds[1]]}
        shared = sorted(set(left).intersection(right))
        consistency = sum(1 for qid in shared if left[qid] == right[qid]) / len(shared) if shared else 0
    summary = {
        "dataset": dataset,
        "limit": limit,
        **(metadata or {}),
        "seeds": list(seeds),
        "seed_summaries": seed_summaries,
        "stable_edges": len(stable_edges),
        "stable_edge_questions": len({edge["question_id"] for edge in stable_edges}),
        "classification_consistency": consistency,
        "offline_stub_calls": offline_stub_calls(),
    }
    path = RESULTS_DIR / dataset / "summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def run_dataset_audit(
    dataset: str,
    limit: int | None = None,
    workers: int = 16,
    seeds: tuple[int, ...] = (13, 42),
    forced_contexts: dict[str, list[str]] | None = None,
    full_corpus: bool = False,
    include_abstentions: bool | None = None,
) -> dict[str, Any]:
    if os.getenv("CCG_NDD_ALLOW_OFFLINE_STUB", "0") == "1":
        raise RuntimeError("Audit requires CCG_NDD_ALLOW_OFFLINE_STUB != 1")
    reset_offline_stub_calls()
    out_dir = RESULTS_DIR / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    requested_limit = limit
    if limit == 0:
        full_corpus = True
        limit = None
    prepared_batch = _prepare_queries(
        dataset,
        limit=limit,
        forced_contexts=forced_contexts,
        full_corpus=full_corpus,
        include_abstentions=include_abstentions,
    )
    prepared = prepared_batch.queries
    entries_by_id = prepared_batch.entries_by_id
    total_hits = 0
    total_misses = 0
    with run_manifest(
        "src.audit.auditor",
        {
            "dataset": dataset,
            "limit": requested_limit,
            "effective_limit": limit,
            "workers": workers,
            "seeds": list(seeds),
            "forced_context_queries": len(forced_contexts or {}),
            **prepared_batch.metadata,
        },
    ) as manifest:
        for seed in seeds:
            rows = _audit_seed(dataset, seed, prepared, entries_by_id, workers=workers)
            _write_jsonl(out_dir / f"ledger_seed{seed}.jsonl", rows)
            total_hits += sum(int(row.get("cache_hits", 0)) for row in rows)
            total_misses += sum(int(row.get("cache_misses", 0)) for row in rows)
        stable_edges = build_stable_edges(dataset, seeds=(seeds[0], seeds[1]) if len(seeds) >= 2 else (seeds[0],))
        summary = _summary(dataset, seeds, stable_edges, limit=requested_limit, metadata=prepared_batch.metadata)
        if offline_stub_calls() != 0:
            manifest["status"] = "failed"
            manifest["notes"] = f"offline_stub_calls={offline_stub_calls()}"
            raise RuntimeError(manifest["notes"])
        manifest["cache_hits"] = total_hits
        manifest["cache_misses"] = total_misses
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", choices=["longmemeval", "locomo", "suite"])
    parser.add_argument("--dataset", dest="dataset_opt", choices=["longmemeval", "locomo", "suite"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    dataset = args.dataset_opt or args.dataset
    if not dataset:
        parser.error("dataset is required, either positionally or via --dataset")
    summary = run_dataset_audit(dataset, limit=args.limit, workers=args.workers)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
