#!/usr/bin/env python3
"""Materialize exact top-50 contexts for the frozen 876-query prospective test.

This script makes no language-model or API calls.  It runs the already declared
BM25 plus BGE-M3 retrieval pipeline, stores every retrieved source record, and
hashes the resulting contexts before any intervention output is observed.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_prep import freeze_evidence_chain as freeze
from experiments import hosted_core as core

if os.environ.get("CCG_DISABLE_TORCHVISION") == "1":
    # Optional escape hatch for hosts whose torchvision build is not
    # ABI-compatible with the installed PyTorch: BGE-M3 is text-only, so
    # prevent Transformers from importing the unused vision stack.
    import transformers.utils as _transformers_utils
    import transformers.utils.import_utils as _transformers_import_utils

    _transformers_import_utils.is_torchvision_available.cache_clear()
    _transformers_import_utils.is_torchvision_available = lambda: False
    _transformers_utils.is_torchvision_available = lambda: False

import numpy as np

from src.retrieve.bm25 import tokenize
from src.retrieve.dense import Embedder


INPUT = ROOT / "data_frozen/evidence_chain/prospective_test.jsonl"
PROTOCOL = ROOT / "data_frozen/evidence_chain/protocol.json"
OUT = ROOT / "runs/prospective_contexts"
FIELDS = (
    "entry_id", "text", "timestamp", "session_id", "round_id", "chunk_idx",
    "question_id", "retrieval_score",
)


def retrieve_low_memory(
    spec: dict[str, Any], items: list[dict[str, Any]], queries: dict[str, dict[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    """Reproduce HybridRetriever without loading the entire store into RAM."""
    query_terms = {
        item["qid"]: tokenize(str(queries[item["qid"]]["question"])) for item in items
    }
    term_union = set().union(*(set(values) for values in query_terms.values()))
    target_haystacks = {
        str(queries[item["qid"]].get("haystack_id", item["qid"])) for item in items
    }
    temporary = OUT / "_candidate_spool" / spec["dataset"]
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=True)
    candidate_paths = {
        haystack: temporary / f"{core.sha256_text(haystack)}.jsonl"
        for haystack in target_haystacks
    }
    handles = {haystack: path.open("w", encoding="utf-8") for haystack, path in candidate_paths.items()}
    document_frequency: Counter[str] = Counter()
    total_length = 0
    n_documents = 0
    store_path = spec["processed"] / "store.jsonl"
    with store_path.open(encoding="utf-8") as handle:
        for global_index, line in enumerate(handle):
            if not line.strip():
                continue
            row = json.loads(line)
            tokens = tokenize(str(row.get("text", "")))
            terms = Counter(tokens)
            document_frequency.update(set(terms).intersection(term_union))
            total_length += len(tokens)
            n_documents += 1
            haystack = str(row.get("question_id", ""))
            if haystack in target_haystacks:
                handles[haystack].write(
                    json.dumps({"global_index": global_index, "row": row}, ensure_ascii=False) + "\n"
                )
            if n_documents % 250000 == 0:
                print(f"{spec['dataset']}: scanned {n_documents} store records", flush=True)
    for handle in handles.values():
        handle.close()
    average_length = total_length / n_documents if n_documents else 0.0
    embeddings = np.load(spec["processed"] / "emb.npy", mmap_mode="r")
    if embeddings.shape[0] != n_documents:
        raise RuntimeError(
            f"embedding/store length mismatch for {spec['dataset']}: {embeddings.shape[0]} vs {n_documents}"
        )
    embedder = Embedder()
    question_vectors = embedder.encode([str(queries[item["qid"]]["question"]) for item in items])
    result: dict[str, list[dict[str, Any]]] = {}
    for item, vector in zip(items, question_vectors):
        qid = item["qid"]
        haystack = str(queries[qid].get("haystack_id", qid))
        rows = []
        with candidate_paths[haystack].open(encoding="utf-8") as handle:
            for line in handle:
                value = json.loads(line)
                row = value["row"]
                tokens = tokenize(str(row.get("text", "")))
                rows.append(
                    (int(value["global_index"]), row, Counter(tokens), len(tokens))
                )
        indices = np.asarray([value[0] for value in rows], dtype=np.int64)
        if len(indices):
            scores = np.asarray(embeddings[indices]) @ vector
            dense_order = sorted(
                range(len(rows)),
                key=lambda index: (-float(scores[index]), str(rows[index][1].get("entry_id", ""))),
            )[:50]
        else:
            dense_order = []
        bm25_scores = []
        for _, row, frequencies, document_length in rows:
            score = 0.0
            for term in query_terms[qid]:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                df = document_frequency.get(term, 0)
                inverse = math.log(1 + (n_documents - df + 0.5) / (df + 0.5))
                denominator = frequency + 1.5 * (
                    1 - 0.75 + 0.75 * document_length / (average_length or 1)
                )
                score += inverse * frequency * 2.5 / denominator
            bm25_scores.append(score)
        bm25_order = sorted(
            range(len(rows)),
            key=lambda index: (-bm25_scores[index], str(rows[index][1].get("entry_id", ""))),
        )[:50]
        fused: dict[str, float] = {}
        source: dict[str, dict[str, Any]] = {}
        for order in (dense_order, bm25_order):
            for rank, index in enumerate(order, 1):
                row = rows[index][1]
                record_id = str(row["entry_id"])
                source[record_id] = row
                fused[record_id] = fused.get(record_id, 0.0) + 1.0 / (60 + rank)
        ordered = sorted(fused, key=lambda record_id: (-fused[record_id], record_id))[:50]
        context = []
        for record_id in ordered:
            row = dict(source[record_id])
            row["retrieval_score"] = fused[record_id]
            context.append(row)
        result[qid] = context
    del embeddings, embedder
    shutil.rmtree(temporary)
    return result


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument(
        "--dataset", choices=["all", *(row["dataset"] for row in freeze.DATASET_SPECS)], default="all"
    )
    value.add_argument("--force", action="store_true")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    expected = protocol["manifest_sha256"]["prospective_test"]
    actual = core.sha256_text(INPUT.read_text(encoding="utf-8"))
    if actual != expected:
        raise RuntimeError(f"prospective manifest hash changed: {actual} != {expected}")
    frozen = freeze.read_jsonl(INPUT)
    if len(frozen) != 876:
        raise RuntimeError(f"expected 876 frozen queries, got {len(frozen)}")
    specs = {row["dataset"]: row for row in freeze.DATASET_SPECS}
    OUT.mkdir(parents=True, exist_ok=True)
    parts = OUT / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    requested = sorted(specs) if args.dataset == "all" else [args.dataset]
    for dataset in requested:
        part_path = parts / f"{dataset}.jsonl"
        if part_path.exists() and not args.force:
            print(f"{dataset}: frozen part already exists; use --force to replace", flush=True)
            continue
        spec = specs[dataset]
        queries = {
            str(row["question_id"]): row
            for row in freeze.read_json(spec["processed"] / "queries.json")
        }
        subset = [row for row in frozen if row["dataset"] == dataset]
        retrieved = retrieve_low_memory(spec, subset, queries)
        dataset_rows: list[dict[str, Any]] = []
        for index, item in enumerate(subset, 1):
            query = queries[item["qid"]]
            question = str(query["question"])
            gold = str(query["gold"])
            if core.sha256_text(question) != item["question_sha256"]:
                raise RuntimeError(f"question changed for {item['case_id']}")
            if core.sha256_text(gold) != item["gold_sha256"]:
                raise RuntimeError(f"gold changed for {item['case_id']}")
            context = retrieved[item["qid"]]
            context = [{key: row.get(key) for key in FIELDS} for row in context]
            context_ids = [core.entry_id(row) for row in context]
            evidence = set(map(str, item["evidence_ids"]))
            present = evidence.issubset(set(context_ids))
            dataset_rows.append(
                {
                    **item,
                    "question": question,
                    "gold": gold,
                    "category": str(query.get("category", "")),
                    "context": context,
                    "context_ids": context_ids,
                    "context_hash": core.context_hash(context),
                    "displayed_context_hash": core.displayed_context_hash(context),
                    "all_evidence_retrieved": present,
                }
            )
            if index % 50 == 0 or index == len(subset):
                print(f"{dataset}: {index}/{len(subset)}", flush=True)
        del retrieved
        dataset_rows.sort(key=lambda row: row["case_id"])
        core.atomic_write_text(
            part_path,
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in dataset_rows),
        )
        core.atomic_write_json(
            parts / f"{dataset}.json",
            {
                "dataset": dataset,
                "rows": len(dataset_rows),
                "all_evidence_retrieved": sum(bool(row["all_evidence_retrieved"]) for row in dataset_rows),
                "contexts_shorter_than_50": sum(len(row["context"]) < 50 for row in dataset_rows),
                "sha256": core.sha256_text(part_path.read_text(encoding="utf-8")),
            },
        )
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass
    missing_parts = [dataset for dataset in specs if not (parts / f"{dataset}.jsonl").exists()]
    if missing_parts:
        print(json.dumps({"status": "partial", "missing_parts": sorted(missing_parts)}, indent=2))
        return 0
    rows = [
        row
        for dataset in sorted(specs)
        for row in freeze.read_jsonl(parts / f"{dataset}.jsonl")
    ]
    rows.sort(key=lambda row: row["case_id"])
    distributions = Counter(row["dataset"] for row in rows)
    evidence_present = Counter(row["dataset"] for row in rows if row["all_evidence_retrieved"])
    short_contexts = Counter(row["dataset"] for row in rows if len(row["context"]) < 50)
    output = OUT / "contexts.jsonl"
    core.atomic_write_text(
        output, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    )
    report = {
        "status": "frozen_before_intervention_calls",
        "input_manifest_sha256": actual,
        "contexts_sha256": core.sha256_text(output.read_text(encoding="utf-8")),
        "n_queries": len(rows),
        "distribution": dict(sorted(distributions.items())),
        "all_evidence_retrieved": dict(sorted(evidence_present.items())),
        "contexts_shorter_than_50": dict(sorted(short_contexts.items())),
        "retriever": "BM25 + BGE-M3, reciprocal-rank fusion with rrf_k=60",
        "api_or_language_model_calls": 0,
    }
    core.atomic_write_json(OUT / "report.json", report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
