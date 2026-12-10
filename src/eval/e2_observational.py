from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.common.manifest import run_manifest
from src.eval.stats import auc, cluster_bootstrap, spearman
from src.retrieve.bm25 import BM25Index, tokenize
from src.store.datasets import processed_dir


PROJECT_ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = PROJECT_ROOT / "results" / "audit"
E2_DIR = PROJECT_ROOT / "results" / "e2"
PREDICTORS = ("cosine", "bm25", "same_entity", "time_proximity", "query_distractor_rank")
RANGE_WARNING = (
    "Range-restriction warning: E2 observational pairs are conditioned on co-retrieval in top-10, "
    "so proxy correlations estimate behavior inside the retrieved candidate range, not over the full store."
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _load_entries(dataset: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    entries = []
    with (processed_dir(dataset) / "store.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                entries.append(json.loads(line))
    return entries, {str(entry["entry_id"]): idx for idx, entry in enumerate(entries)}


def _load_embeddings(dataset: str) -> np.ndarray | None:
    path = processed_dir(dataset) / "emb.npy"
    if not path.exists():
        return None
    return np.load(path, mmap_mode="r")


def _edge_pairs(edges: list[dict[str, Any]]) -> set[frozenset[str]]:
    pairs = set()
    for edge in edges:
        confusers = edge.get("confuser_entry_ids") if edge.get("type") == "multi" else [edge.get("confuser_entry_id")]
        for confuser in confusers or []:
            for target in edge.get("target_entry_ids", []) or []:
                if confuser != target:
                    pairs.add(frozenset((str(confuser), str(target))))
    return pairs


def _parse_timestamp(value: Any) -> float | None:
    text = str(value or "").strip()
    if not text:
        return None
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
        "%m/%d/%Y",
        "%B %d, %Y",
        "%Y/%m/%d (%a) %H:%M",
        "%I:%M %p on %d %B, %Y",
    ):
        try:
            return datetime.strptime(text, fmt).timestamp()
        except ValueError:
            pass
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def _cosine(embeddings: np.ndarray | None, id_to_idx: dict[str, int], left: str, right: str) -> float | None:
    if embeddings is None or left not in id_to_idx or right not in id_to_idx:
        return None
    a = np.asarray(embeddings[id_to_idx[left]], dtype=np.float32)
    b = np.asarray(embeddings[id_to_idx[right]], dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if not denom:
        return 0.0
    return float(np.dot(a, b) / denom)


class EntityScorer:
    def __init__(self) -> None:
        self.method = "heuristic_proper_noun_number_overlap"
        self._nlp = None
        try:
            import spacy

            self._nlp = spacy.load("en_core_web_sm")
            self.method = f"spacy_en_core_web_sm:{spacy.__version__}"
        except Exception:
            self._nlp = None

    def entities(self, text: str, ignored_entities: set[str] | None = None) -> set[str]:
        ignored = ignored_entities or set()
        if self._nlp is not None:
            return {
                ent.text.strip().lower()
                for ent in self._nlp(text).ents
                if ent.text.strip() and ent.text.strip().lower() not in ignored
            }
        tokens = set(re.findall(r"\b[A-Z][a-zA-Z]{2,}\b|\b\d+(?:\.\d+)?\b", text))
        return {token.lower() for token in tokens if token not in {"User", "Assistant"} and token.lower() not in ignored}

    def score(self, left: str, right: str, ignored_entities: set[str] | None = None) -> int:
        return int(bool(self.entities(left, ignored_entities).intersection(self.entities(right, ignored_entities))))


def _entry_group_id(entry: dict[str, Any]) -> str:
    entry_id = str(entry.get("entry_id", ""))
    return str(entry.get("question_id") or entry_id.split("::", 1)[0])


def _locomo_speaker_stopwords(dataset: str, entries: list[dict[str, Any]]) -> dict[str, set[str]]:
    if dataset != "locomo":
        return {}
    speakers_by_group: dict[str, set[str]] = defaultdict(set)
    for entry in entries:
        group_id = _entry_group_id(entry)
        text = str(entry.get("text", ""))
        for match in re.finditer(r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\s*:", text):
            name = match.group(1).strip().lower()
            if name in {"user", "assistant"}:
                continue
            speakers_by_group[group_id].add(name)
            speakers_by_group[group_id].update(part for part in name.split() if part)
    return dict(speakers_by_group)


def _same_entity_method(scorer: EntityScorer, dataset: str, speaker_stopwords: dict[str, set[str]]) -> str:
    if dataset == "locomo" and speaker_stopwords:
        return f"{scorer.method}:locomo_speaker_names_removed"
    return scorer.method


def _bm25_pair_score(index: BM25Index, id_to_idx: dict[str, int], entries: list[dict[str, Any]], left: str, right: str) -> float:
    left_idx = id_to_idx[left]
    right_idx = id_to_idx[right]
    left_text = str(entries[left_idx].get("text", ""))
    right_text = str(entries[right_idx].get("text", ""))
    return 0.5 * (
        index._score_doc(tokenize(left_text), right_idx)
        + index._score_doc(tokenize(right_text), left_idx)
    )


def build_pairs(dataset: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ledger = _read_jsonl(AUDIT_DIR / dataset / "ledger_seed13.jsonl")
    edges = _read_jsonl(AUDIT_DIR / dataset / "edges.jsonl")
    entries, id_to_idx = _load_entries(dataset)
    embeddings = _load_embeddings(dataset)
    bm25 = BM25Index.from_dataset(dataset)
    scorer = EntityScorer()
    speaker_stopwords = _locomo_speaker_stopwords(dataset, entries)
    edge_pairs = _edge_pairs(edges)
    rows: list[dict[str, Any]] = []
    time_distances: list[tuple[int, float]] = []

    for row in ledger:
        c_ids = [entry_id for entry_id in row.get("C_entry_ids", []) if entry_id in id_to_idx]
        evidence = set(entry_id for entry_id in row.get("evidence_entry_ids", []) if entry_id in id_to_idx)
        ranks = {entry_id: rank for rank, entry_id in enumerate(c_ids, 1)}
        for idx, left in enumerate(c_ids):
            for right in c_ids[idx + 1 :]:
                if left not in evidence and right not in evidence:
                    continue
                left_entry = entries[id_to_idx[left]]
                right_entry = entries[id_to_idx[right]]
                non_evidence_rank = None
                if left in evidence and right not in evidence:
                    non_evidence_rank = ranks[right]
                elif right in evidence and left not in evidence:
                    non_evidence_rank = ranks[left]
                elif left in evidence and right in evidence:
                    non_evidence_rank = max(ranks[left], ranks[right])
                left_ts = _parse_timestamp(left_entry.get("timestamp"))
                right_ts = _parse_timestamp(right_entry.get("timestamp"))
                row_idx = len(rows)
                ignored_entities = speaker_stopwords.get(_entry_group_id(left_entry), set()).union(
                    speaker_stopwords.get(_entry_group_id(right_entry), set())
                )
                pair = {
                    "dataset": dataset,
                    "question_id": row["question_id"],
                    "entry_ids": [left, right],
                    "label": int(frozenset((left, right)) in edge_pairs),
                    "features": {
                        "cosine": _cosine(embeddings, id_to_idx, left, right),
                        "bm25": _bm25_pair_score(bm25, id_to_idx, entries, left, right),
                        "same_entity": scorer.score(
                            str(left_entry.get("text", "")),
                            str(right_entry.get("text", "")),
                            ignored_entities=ignored_entities,
                        ),
                        "time_proximity": None,
                        "query_distractor_rank": -float(non_evidence_rank or 0),
                    },
                }
                if left_ts is not None and right_ts is not None:
                    time_distances.append((row_idx, abs(left_ts - right_ts)))
                rows.append(pair)

    if time_distances:
        ordered = sorted(distance for _idx, distance in time_distances)
        denom = max(1, len(ordered) - 1)
        for row_idx, distance in time_distances:
            rank = ordered.index(distance)
            rows[row_idx]["features"]["time_proximity"] = -(rank / denom)
    missing_time = sum(1 for row in rows if row["features"]["time_proximity"] is None)
    metadata = {
        "same_entity_method": _same_entity_method(scorer, dataset, speaker_stopwords),
        "pairs": len(rows),
        "positive_pairs": sum(row["label"] for row in rows),
        "negative_pairs": sum(1 for row in rows if not row["label"]),
        "time_exclusion_rate": missing_time / len(rows) if rows else 0,
    }
    return rows, metadata


def _metric(rows: list[dict[str, Any]], predictor: str, metric_name: str) -> float:
    filtered = [row for row in rows if row["features"].get(predictor) is not None]
    if not filtered:
        return 0.0
    scores = [float(row["features"][predictor]) for row in filtered]
    labels = [int(row["label"]) for row in filtered]
    return auc(scores, labels) if metric_name == "auc" else spearman(scores, labels)


def predictor_metrics(rows: list[dict[str, Any]], bootstrap_b: int = 1000) -> dict[str, Any]:
    output = {}
    for predictor in PREDICTORS:
        filtered = [row for row in rows if row["features"].get(predictor) is not None]
        output[predictor] = {
            "n": len(filtered),
            "positives": sum(int(row["label"]) for row in filtered),
            "negatives": sum(1 for row in filtered if not row["label"]),
            "auc": cluster_bootstrap(
                filtered,
                cluster_fn=lambda row: str(row["question_id"]),
                metric_fn=lambda sample, p=predictor: _metric(sample, p, "auc"),
                b=bootstrap_b,
            ),
            "spearman": cluster_bootstrap(
                filtered,
                cluster_fn=lambda row: str(row["question_id"]),
                metric_fn=lambda sample, p=predictor: _metric(sample, p, "spearman"),
                b=bootstrap_b,
            ),
        }
    return output


def combined_metadata(rows: list[dict[str, Any]]) -> dict[str, Any]:
    missing_time = sum(1 for row in rows if row.get("features", {}).get("time_proximity") is None)
    return {
        "pairs": len(rows),
        "positive_pairs": sum(int(row["label"]) for row in rows),
        "time_exclusion_rate": missing_time / len(rows) if rows else 0,
    }


def _write_entity_check(rows: list[dict[str, Any]], datasets: dict[str, tuple[list[dict[str, Any]], dict[str, int]]]) -> None:
    E2_DIR.mkdir(parents=True, exist_ok=True)
    sample = rows[:50]
    lines = ["# E2 Entity Check 50", ""]
    for idx, row in enumerate(sample, 1):
        entries, id_to_idx = datasets[row["dataset"]]
        left, right = row["entry_ids"]
        lines.extend(
            [
                f"## {idx}. {row['dataset']} {row['question_id']}",
                "",
                f"- Pair: `{left}` / `{right}`",
                f"- same_entity: {row['features'].get('same_entity')}",
                f"- label: {row['label']}",
                "",
                "### Left",
                str(entries[id_to_idx[left]].get("text", "")),
                "",
                "### Right",
                str(entries[id_to_idx[right]].get("text", "")),
                "",
            ]
        )
    (E2_DIR / "entity_check_50.md").write_text("\n".join(lines), encoding="utf-8")


def run_e2(datasets: list[str], bootstrap_b: int = 1000) -> dict[str, Any]:
    E2_DIR.mkdir(parents=True, exist_ok=True)
    with run_manifest("src.eval.e2_observational", {"datasets": datasets, "bootstrap_b": bootstrap_b}):
        by_dataset = {}
        all_rows: list[dict[str, Any]] = []
        entry_cache = {}
        for dataset in datasets:
            rows, metadata = build_pairs(dataset)
            all_rows.extend(rows)
            by_dataset[dataset] = {"metadata": metadata, "metrics": predictor_metrics(rows, bootstrap_b=bootstrap_b)}
            entry_cache[dataset] = _load_entries(dataset)
        combined = {"metadata": combined_metadata(all_rows), "metrics": predictor_metrics(all_rows, bootstrap_b=bootstrap_b)}
        _write_entity_check(all_rows, entry_cache)
    report = {
        "range_restriction_warning": RANGE_WARNING,
        "datasets": by_dataset,
        "combined": combined,
    }
    (E2_DIR / "observational.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="*", default=["longmemeval", "locomo"])
    parser.add_argument("--dataset", dest="dataset_opts", action="append", choices=["longmemeval", "locomo"])
    parser.add_argument("--bootstrap-b", type=int, default=1000)
    args = parser.parse_args()
    datasets = args.dataset_opts or args.datasets
    report = run_e2(datasets, bootstrap_b=args.bootstrap_b)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    print(RANGE_WARNING)


if __name__ == "__main__":
    main()
