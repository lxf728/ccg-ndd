from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.retrieve.bm25 import BM25Index
from src.retrieve.dense import DenseIndex
from src.store.datasets import processed_dir


PROJECT_ROOT = Path(__file__).resolve().parents[2]
_RETRIEVER_CACHE: dict[tuple[str, bool], "HybridRetriever"] = {}


def _load_queries(dataset: str) -> dict[str, dict[str, Any]]:
    path = processed_dir(dataset) / "queries.json"
    if not path.exists():
        return {}
    queries = json.loads(path.read_text(encoding="utf-8"))
    return {str(query["question_id"]): query for query in queries}


@dataclass
class HybridRetriever:
    dataset: str
    dense: DenseIndex
    bm25: BM25Index
    queries: dict[str, dict[str, Any]]
    dense_top_k: int = 50
    bm25_top_k: int = 50
    top_k: int = 10
    rrf_k: int = 60

    @classmethod
    def from_dataset(cls, dataset: str, allow_dense_fallback: bool = False) -> "HybridRetriever":
        return cls(
            dataset=dataset,
            dense=DenseIndex.from_dataset(dataset, allow_fallback=allow_dense_fallback),
            bm25=BM25Index.from_dataset(dataset),
            queries=_load_queries(dataset),
        )

    def _haystack_for(self, question_id: str) -> str:
        query = self.queries.get(str(question_id))
        if query is None:
            return str(question_id)
        return str(query.get("haystack_id", question_id))

    def retrieve(self, question_id: str, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        haystack_id = self._haystack_for(question_id)
        dense_results = self.dense.search(haystack_id, query, self.dense_top_k)
        bm25_results = self.bm25.search(haystack_id, query, self.bm25_top_k)
        scores: dict[str, float] = {}
        entries: dict[str, dict[str, Any]] = {}
        for results in (dense_results, bm25_results):
            for rank, (entry, _) in enumerate(results, 1):
                entry_id = str(entry["entry_id"])
                entries[entry_id] = entry
                scores[entry_id] = scores.get(entry_id, 0.0) + 1.0 / (self.rrf_k + rank)
        ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[: top_k or self.top_k]
        output: list[dict[str, Any]] = []
        for entry_id, score in ordered:
            row = dict(entries[entry_id])
            row["retrieval_score"] = score
            output.append(row)
        return output


def retrieve(
    question_id: str,
    query: str,
    dataset: str = "longmemeval",
    allow_dense_fallback: bool = False,
) -> list[dict[str, Any]]:
    key = (dataset, allow_dense_fallback)
    if key not in _RETRIEVER_CACHE:
        _RETRIEVER_CACHE[key] = HybridRetriever.from_dataset(dataset, allow_dense_fallback=allow_dense_fallback)
    return _RETRIEVER_CACHE[key].retrieve(question_id, query)
