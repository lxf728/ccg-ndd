from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from src.audit.auditor import RESULTS_DIR as AUDIT_RESULTS_DIR
from src.eval.splits import load_audit
from src.store.datasets import processed_dir


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class CandidatePair:
    pair_id: str
    left_id: str
    right_id: str
    question_ids: set[str] = field(default_factory=set)
    evidence_question_ids: set[str] = field(default_factory=set)
    left_type: str = "unknown"
    right_type: str = "unknown"
    hc_weight: float = 0.0
    sim_cosine: float = 0.0
    qd_rank_score: float = 0.0

    def to_json(self) -> dict[str, Any]:
        row = asdict(self)
        row["question_ids"] = sorted(self.question_ids)
        row["evidence_question_ids"] = sorted(self.evidence_question_ids)
        return row


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_entries(dataset: str) -> dict[str, dict[str, Any]]:
    with (processed_dir(dataset) / "store.jsonl").open("r", encoding="utf-8") as fh:
        return {str(row["entry_id"]): row for row in (json.loads(line) for line in fh if line.strip())}


def load_audit_ledger(dataset: str, seed: int = 13) -> list[dict[str, Any]]:
    rows = _read_jsonl(AUDIT_RESULTS_DIR / dataset / f"ledger_seed{seed}.jsonl")
    if not rows:
        raise FileNotFoundError(
            f"Missing audit ledger for {dataset}: {AUDIT_RESULTS_DIR / dataset / f'ledger_seed{seed}.jsonl'}. "
            "Run the audit before building repair edits."
        )
    audit_ids = {str(row["question_id"]) for row in load_audit(dataset) if not row.get("is_abstention")}
    return [row for row in rows if str(row.get("question_id")) in audit_ids]


def load_stable_edges(dataset: str) -> list[dict[str, Any]]:
    return _read_jsonl(AUDIT_RESULTS_DIR / dataset / "edges.jsonl")


def _pair_id(left_id: str, right_id: str) -> tuple[str, str, str]:
    left, right = sorted((str(left_id), str(right_id)))
    return f"{left}||{right}", left, right


def _edge_confusers(edge: dict[str, Any]) -> list[str]:
    if edge.get("type") == "multi":
        return [str(value) for value in edge.get("confuser_entry_ids", [])]
    value = edge.get("confuser_entry_id")
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)] if value else []


def _edge_targets(edge: dict[str, Any]) -> list[str]:
    return [str(value) for value in edge.get("target_entry_ids", [])]


def _edge_pair_weights(edges: Iterable[dict[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for edge in edges:
        for confuser in _edge_confusers(edge):
            for target in _edge_targets(edge):
                pair_id, _left, _right = _pair_id(confuser, target)
                counts[pair_id] += 1
    return counts


def _edge_confuser_ids(edges: Iterable[dict[str, Any]]) -> set[str]:
    return {entry_id for edge in edges for entry_id in _edge_confusers(edge)}


def _suite_entry_type(entry: dict[str, Any]) -> str:
    source_ids = [str(value) for value in entry.get("source_ids", []) or []]
    entry_id = str(entry.get("entry_id", ""))
    blob = " ".join(source_ids + [entry_id])
    if "::target" in blob:
        return "target"
    if "::distractor" in blob:
        return "designed_distractor"
    if "::filler_" in blob:
        return "filler"
    return "other"


def classify_entry_types(
    dataset: str,
    entries: dict[str, dict[str, Any]],
    audit_rows: Iterable[dict[str, Any]],
    edges: Iterable[dict[str, Any]],
) -> dict[str, str]:
    if dataset == "suite":
        return {entry_id: _suite_entry_type(entry) for entry_id, entry in entries.items()}
    evidence_ids = {
        str(entry_id)
        for row in audit_rows
        for entry_id in row.get("evidence_entry_ids", []) or []
    }
    edge_confusers = _edge_confuser_ids(edges)
    types = {}
    for entry_id in entries:
        if entry_id in evidence_ids:
            types[entry_id] = "target_evidence"
        elif entry_id in edge_confusers:
            types[entry_id] = "audit_confuser"
        else:
            types[entry_id] = "filler_like"
    return types


def _load_embedding_map(dataset: str, entries: dict[str, dict[str, Any]]) -> dict[str, np.ndarray]:
    emb_path = processed_dir(dataset) / "emb.npy"
    if not emb_path.exists():
        return {}
    embeddings = np.load(emb_path)
    entry_ids = list(entries)
    return {
        entry_id: embeddings[idx]
        for idx, entry_id in enumerate(entry_ids[: len(embeddings)])
    }


def _cosine(left: np.ndarray | None, right: np.ndarray | None) -> float:
    if left is None or right is None:
        return 0.0
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if not denom:
        return 0.0
    value = float(np.dot(left, right) / denom)
    if math.isnan(value):
        return 0.0
    return value


def build_shared_pool(
    dataset: str,
    audit_rows: list[dict[str, Any]] | None = None,
    edges: list[dict[str, Any]] | None = None,
    entries: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[CandidatePair], dict[str, Any]]:
    audit_rows = audit_rows if audit_rows is not None else load_audit_ledger(dataset)
    edges = edges if edges is not None else load_stable_edges(dataset)
    entries = entries if entries is not None else load_entries(dataset)
    entry_types = classify_entry_types(dataset, entries, audit_rows, edges)
    edge_weights = _edge_pair_weights(edges)
    embeddings = _load_embedding_map(dataset, entries)

    pairs: dict[str, CandidatePair] = {}
    for row in audit_rows:
        qid = str(row.get("question_id", ""))
        c_ids = [str(entry_id) for entry_id in row.get("C_entry_ids", []) or [] if str(entry_id) in entries]
        evidence = {str(entry_id) for entry_id in row.get("evidence_entry_ids", []) or [] if str(entry_id) in entries}
        if len(c_ids) < 2 or not evidence:
            continue
        rank = {entry_id: idx + 1 for idx, entry_id in enumerate(c_ids)}
        for left_id, right_id in combinations(c_ids, 2):
            if left_id not in evidence and right_id not in evidence:
                continue
            pid, left, right = _pair_id(left_id, right_id)
            pair = pairs.get(pid)
            if pair is None:
                pair = CandidatePair(
                    pair_id=pid,
                    left_id=left,
                    right_id=right,
                    left_type=entry_types.get(left, "unknown"),
                    right_type=entry_types.get(right, "unknown"),
                )
                pairs[pid] = pair
            pair.question_ids.add(qid)
            pair.evidence_question_ids.add(qid)
            non_evidence = right_id if left_id in evidence else left_id
            pair.qd_rank_score = max(pair.qd_rank_score, 1.0 / max(1, rank.get(non_evidence, 10**6)))

    for pair in pairs.values():
        pair.hc_weight = float(edge_weights.get(pair.pair_id, 0))
        pair.sim_cosine = _cosine(embeddings.get(pair.left_id), embeddings.get(pair.right_id))

    rows = sorted(pairs.values(), key=lambda pair: pair.pair_id)
    pool_keys = {pair.pair_id for pair in rows}
    missing_edge_pairs = sorted(pair_id for pair_id in edge_weights if pair_id not in pool_keys)
    summary = {
        "dataset": dataset,
        "audit_questions_seen": len({str(row.get("question_id")) for row in audit_rows}),
        "candidate_pairs": len(rows),
        "hc_positive_pairs": sum(1 for pair in rows if pair.hc_weight > 0),
        "pairs_with_filler_like": sum(1 for pair in rows if "filler" in {pair.left_type, pair.right_type} or "filler_like" in {pair.left_type, pair.right_type}),
        "entry_type_pairs": dict(
            sorted(
                Counter("+".join(sorted((pair.left_type, pair.right_type))) for pair in rows).items(),
                key=lambda item: item[0],
            )
        ),
        "missing_stable_edge_pairs_from_pool": len(missing_edge_pairs),
        "missing_stable_edge_pair_examples": missing_edge_pairs[:10],
    }
    return rows, summary


def rank_pairs(pool: list[CandidatePair], strategy: str) -> list[CandidatePair]:
    if strategy == "ccg":
        return sorted(pool, key=lambda pair: (-pair.hc_weight, -pair.sim_cosine, pair.pair_id))
    if strategy == "sim_cos":
        return sorted(pool, key=lambda pair: (-pair.sim_cosine, -pair.hc_weight, pair.pair_id))
    if strategy == "sim_qd":
        return sorted(pool, key=lambda pair: (-pair.qd_rank_score, -pair.hc_weight, pair.pair_id))
    raise ValueError(f"Unknown edit strategy: {strategy}")


def select_pairs(
    pool: list[CandidatePair],
    strategy: str,
    budget_tokens: int,
    cue_T: int,
    max_pairs: int | None = None,
) -> list[CandidatePair]:
    per_pair_cap = max(1, cue_T * 2)
    budget_pair_cap = max(0, budget_tokens // per_pair_cap)
    limit = budget_pair_cap if max_pairs is None else min(max_pairs, budget_pair_cap)
    return rank_pairs(pool, strategy)[:limit]


def assert_selected_from_pool(selected: Iterable[CandidatePair], pool: Iterable[CandidatePair]) -> None:
    pool_keys = {pair.pair_id for pair in pool}
    selected_keys = {pair.pair_id for pair in selected}
    if not selected_keys.issubset(pool_keys):
        raise AssertionError(f"Selected pairs outside shared pool: {sorted(selected_keys - pool_keys)[:5]}")


def selected_question_ids(selected: Iterable[CandidatePair]) -> list[str]:
    qids: set[str] = set()
    for pair in selected:
        qids.update(pair.evidence_question_ids)
    return sorted(qids)


def entry_type_composition(selected: Iterable[CandidatePair]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for pair in selected:
        counts[pair.left_type] += 1
        counts[pair.right_type] += 1
    return dict(sorted(counts.items()))
