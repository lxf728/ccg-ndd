from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.store.datasets import processed_dir


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def _load_entries(dataset: str) -> list[dict[str, Any]]:
    path = processed_dir(dataset) / "store.jsonl"
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@dataclass
class BM25Index:
    dataset: str
    entries: list[dict[str, Any]]
    docs_by_haystack: dict[str, list[int]]
    term_freqs: list[Counter[str]]
    doc_lens: list[int]
    doc_freqs: dict[str, int]
    avgdl: float
    k1: float = 1.5
    b: float = 0.75

    @classmethod
    def from_dataset(cls, dataset: str) -> "BM25Index":
        entries = _load_entries(dataset)
        docs_by_haystack: dict[str, list[int]] = defaultdict(list)
        term_freqs: list[Counter[str]] = []
        doc_lens: list[int] = []
        doc_freqs: Counter[str] = Counter()
        for idx, entry in enumerate(entries):
            docs_by_haystack[str(entry.get("question_id"))].append(idx)
            tokens = tokenize(str(entry.get("text", "")))
            tf = Counter(tokens)
            term_freqs.append(tf)
            doc_lens.append(len(tokens))
            doc_freqs.update(tf.keys())
        avgdl = sum(doc_lens) / len(doc_lens) if doc_lens else 0.0
        return cls(dataset, entries, dict(docs_by_haystack), term_freqs, doc_lens, dict(doc_freqs), avgdl)

    def _score_doc(self, query_terms: list[str], doc_idx: int) -> float:
        score = 0.0
        n_docs = len(self.entries)
        if n_docs == 0:
            return score
        tf = self.term_freqs[doc_idx]
        doc_len = self.doc_lens[doc_idx] or 1
        for term in query_terms:
            freq = tf.get(term, 0)
            if not freq:
                continue
            df = self.doc_freqs.get(term, 0)
            idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
            denom = freq + self.k1 * (1 - self.b + self.b * doc_len / (self.avgdl or 1))
            score += idf * freq * (self.k1 + 1) / denom
        return score

    def search(self, haystack_id: str, query: str, top_k: int = 50) -> list[tuple[dict[str, Any], float]]:
        query_terms = tokenize(query)
        scored = [
            (self.entries[doc_idx], self._score_doc(query_terms, doc_idx))
            for doc_idx in self.docs_by_haystack.get(str(haystack_id), [])
        ]
        scored.sort(key=lambda item: (-item[1], str(item[0].get("entry_id", ""))))
        return scored[:top_k]
