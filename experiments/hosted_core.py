#!/usr/bin/env python3
"""Independent selection/CAS extension for the frozen natural-preservation cohort.

The historical cohort is defined *only* by ``intact == true`` in
``results/longterm/natural_preservation_probe/per_pair.jsonl``.  The script
reconstructs the exact diagnosis context used by natural_preservation_probe.py
(``ctx[qid][:max(10, diagnosis_K)]``), verifies two frozen-source hashes, fills
the records missing from the historical independent-enrichment map, and runs:

    no_edit, enrich, selection, cas

An optional deletion anchor is available with ``--include-deletion``.  Every
arm uses two independent reader/judge passes. State is written atomically and
keyed by arm, enabling idempotent continuation. ``--dry-run`` performs all
input/cohort checks and makes zero API calls.

Examples:

    python experiments/hosted_core.py --dry-run

    OPENAI_API_KEY=... OPENAI_BASE_URL=https://api.openai.com/v1 \
      python experiments/hosted_core.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results/experiments/natural_preservation_selection_cas"
SOURCE_OUT = ROOT / "results/longterm/natural_preservation_probe"
BASE_ENRICH_MAP = ROOT / "results/longterm/same_reader_natural_repair/enrich_map.jsonl"
NATURAL_REPAIR_OUT = ROOT / "results/longterm/same_reader_natural_repair"
KG_DIR = ROOT / "results/longterm/kgrowth_glite_nano_2run"
CTX_DIR = ROOT / "results/longterm/_ctx_cache_v2"

DATASETS = (
    {
        "name": "LongMemEval-S",
        "key": "longmemeval",
        "perrow": KG_DIR / "longmemeval_perrow.jsonl",
        "context": CTX_DIR / "longmemeval.jsonl",
        "processed": ROOT / "data/longmemeval/processed",
    },
    {
        "name": "LongMemEval-M",
        "key": "longmemeval_m",
        "perrow": KG_DIR / "longmemeval_m_perrow.jsonl",
        "context": CTX_DIR / "longmemeval_m.jsonl",
        "processed": ROOT / "data/longmemeval_m/processed",
    },
    {
        "name": "LoCoMo",
        "key": "locomo",
        "perrow": KG_DIR / "locomo_perrow.jsonl",
        "context": CTX_DIR / "locomo.jsonl",
        "processed": ROOT / "data/locomo/processed",
    },
)

EXPECTED_COHORT_SIZE = 180
EXPECTED_COHORT_ID_SHA256 = "2daaca964c6702d6202aa8c71fe55519247e757c161fd92e452cad421129e4d9"
EXPECTED_SOURCE_MANIFEST_SHA256 = "8eeed75eb1122e29560c162e832b2a43d8182d2a622667ed8175b2512e76682b"
EXPECTED_REPAIR_JOBS = 299
EXPECTED_FIRST_REPAIR_ENRICH_IDS = 4059
EXPECTED_FINAL_REPAIR_ENRICH_IDS = 5031
EXPECTED_PRESERVATION_COLLISION_MANIFEST_SHA256 = (
    "697cda7d00ced17438f708897b9ccac4cdc7bc23e563032f11f672a4dcc6d7c0"
)
PROTOCOL_VERSION = "natural-preservation-selection-cas-v2"

DEFAULT_BASE_URL = (os.environ.get("OPENAI_BASE_URL", "").rstrip("/") + "/chat/completions") if os.environ.get("OPENAI_BASE_URL") else ""
DEFAULT_READER = "gemini-2.5-flash-lite"
DEFAULT_JUDGE = "gpt-5-nano"
DEFAULT_SELECTOR = "gpt-4.1-mini"
DEFAULT_GENERATOR = "gpt-5.4-mini"

READER_SYS = (
    "You are a memory retrieval assistant. Answer questions based only on the provided "
    "conversation logs. Be concise and give the direct answer without preamble."
)
READER_USR = "Memory records:\n\n{context}\n\nQuestion: {question}"
# Kept verbatim from natural_preservation_probe.py, rather than the slightly
# longer judge prompt used by some later repair experiments.
JUDGE_PROMPT = (
    "Question: {question}\nGold answer: {gold}\nCandidate answer: {answer}\n\n"
    "Does the candidate correctly answer the question? A candidate is CORRECT if it conveys the same "
    "factual content as the gold. INCORRECT only if it states wrong facts or is off-topic.\n\n"
    "Respond with exactly: CORRECT or INCORRECT"
)
SELECTOR_SYS = (
    "You select the minimal set of memory records needed to answer a question. Output only indices."
)
SELECTOR_TEMPLATE = (
    "Question: {question}\n\nMemory records:\n{listing}\n\nReturn the comma-separated indices "
    "of the SMALLEST set of records sufficient to answer. If one suffices, return just that index. "
    "Indices only."
)
ENRICH_SYS = (
    "You rewrite memory records to be self-contained and unambiguous WITHOUT adding new facts. "
    "Output only JSON."
)
ENRICH_TEMPLATE = (
    "Rewrite the memory record below to be self-contained and unambiguous: resolve every relative "
    "time expression to an absolute date using the record's own timestamp; name the specific "
    "person/entity/event explicitly; keep ALL and ONLY the original facts (invent nothing, answer "
    "no question); keep the original speaker format.\n\n"
    "Record timestamp: {timestamp}\nRecord:\n{text}\n\n"
    'Output JSON: {{"rewritten":"..."}}'
)

CORE_ARMS = ("no_edit", "enrich", "selection", "cas")
_PRINT_LOCK = threading.Lock()


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def log(message: str) -> None:
    with _PRINT_LOCK:
        print(message, flush=True)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise RuntimeError(f"expected JSON object at {path}:{line_no}")
            rows.append(row)
    return rows


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def compact_long_string_lists(value: Any, limit: int = 8) -> Any:
    """Keep CLI dry-run output readable while full lists remain in JSON artifacts."""
    if isinstance(value, dict):
        return {key: compact_long_string_lists(item, limit) for key, item in value.items()}
    if isinstance(value, list):
        if len(value) > limit and all(isinstance(item, str) for item in value):
            return {
                "count": len(value),
                "sha256": sha256_text("\n".join(value)),
                "sample": value[:limit],
            }
        return [compact_long_string_lists(item, limit) for item in value]
    return value


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def entry_id(entry: dict[str, Any]) -> str:
    return str(entry.get("entry_id", ""))


def source_variant_sha256(entry: dict[str, Any]) -> str:
    """Identify the exact source version passed to the enrichment prompt.

    LongMemEval-S and LongMemEval-M reuse some entry IDs even when the chunk
    text and/or timestamp differs.  An ID alone is therefore not a safe key.
    """
    return sha256_text(
        canonical_json(
            {
                "text": str(entry.get("text", "")),
                "timestamp": str(entry.get("timestamp", "")),
            }
        )
    )


def enrichment_variant_key(dataset: str, entry: dict[str, Any]) -> str:
    return f"{dataset}|{entry_id(entry)}|{source_variant_sha256(entry)}"


def display_entries(entries: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        entries,
        key=lambda e: (
            str(e.get("timestamp", "")),
            str(e.get("session_id", "")),
            int(e.get("round_id", 0) or 0),
            int(e.get("chunk_idx", 0) or 0),
        ),
    )


def format_context(entries: Iterable[dict[str, Any]]) -> str:
    lines = []
    for index, row in enumerate(display_entries(entries), 1):
        timestamp = str(row.get("timestamp", ""))
        timestamp_text = f" ({timestamp})" if timestamp else ""
        lines.append(f"[{index}]{timestamp_text} {str(row.get('text', '')).strip()}")
    return "\n\n".join(lines)


def context_hash(entries: Iterable[dict[str, Any]]) -> str:
    # Retrieval order is deliberately retained.  The displayed-order hash is
    # saved separately in output records.
    payload = [
        {
            key: row.get(key)
            for key in ("entry_id", "text", "timestamp", "session_id", "round_id", "chunk_idx")
        }
        for row in entries
    ]
    return sha256_text(canonical_json(payload))


def displayed_context_hash(entries: Iterable[dict[str, Any]]) -> str:
    return sha256_text(format_context(entries))


def load_context_cache(path: Path) -> dict[str, list[dict[str, Any]]]:
    cache: dict[str, list[dict[str, Any]]] = {}
    for row in read_jsonl(path):
        qid = str(row.get("qid", ""))
        entries = row.get("entries")
        if not qid or not isinstance(entries, list):
            raise RuntimeError(f"malformed context-cache row in {path}")
        if qid in cache:
            raise RuntimeError(f"duplicate qid {qid!r} in {path}")
        cache[qid] = entries
    return cache


def reconstruct_diagnosis_jobs() -> dict[str, dict[str, Any]]:
    """Mirror the job construction and global first-confuser dedup of the source script."""
    jobs: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    for spec in DATASETS:
        cache = load_context_cache(spec["context"])
        for source_index, row in enumerate(read_jsonl(spec["perrow"])):
            if row.get("final") != "confusion" or row.get("confusion_subtype") != "single_source":
                continue
            confuser = str(row.get("confuser_a") or row.get("confuser_b") or "")
            qid = str(row.get("qid", ""))
            if not confuser or not qid or qid not in cache or confuser in seen:
                continue
            diagnosis_k = int(row["K"])
            entries = [dict(item) for item in cache[qid][: max(10, diagnosis_k)]]
            if confuser not in {entry_id(item) for item in entries}:
                raise RuntimeError(
                    f"diagnosed confuser {confuser!r} absent from reconstructed context "
                    f"({spec['key']} qid={qid} K={diagnosis_k})"
                )
            seen.add(confuser)
            jobs[confuser] = {
                "dataset_name": spec["name"],
                "dataset": spec["key"],
                "qid": qid,
                "diagnosis_K": diagnosis_k,
                "context_take": max(10, diagnosis_k),
                "source_row_index": source_index,
                "entries": entries,
            }
    return jobs


def unique_by(rows: Iterable[dict[str, Any]], field: str, source: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = str(row.get(field, ""))
        if not key:
            raise RuntimeError(f"missing {field!r} in {source}")
        if key in result:
            raise RuntimeError(f"duplicate {field}={key!r} in {source}")
        result[key] = row
    return result


def build_frozen_cohort() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    probes = unique_by(read_jsonl(SOURCE_OUT / "probes.jsonl"), "confuser", "probes.jsonl")
    pair_rows = read_jsonl(SOURCE_OUT / "per_pair.jsonl")
    pairs = unique_by(pair_rows, "confuser", "per_pair.jsonl")
    reconstructed = reconstruct_diagnosis_jobs()

    frozen_pairs = [row for row in pair_rows if row.get("intact") is True]
    if len(frozen_pairs) != EXPECTED_COHORT_SIZE:
        raise RuntimeError(
            f"frozen intact cohort changed: expected {EXPECTED_COHORT_SIZE}, got {len(frozen_pairs)}"
        )

    cases: list[dict[str, Any]] = []
    for historical in frozen_pairs:
        confuser = str(historical["confuser"])
        if confuser not in probes:
            raise RuntimeError(f"frozen confuser {confuser!r} has no probe")
        if confuser not in reconstructed:
            raise RuntimeError(f"frozen confuser {confuser!r} has no reconstructed diagnosis context")
        probe = probes[confuser]
        job = reconstructed[confuser]
        if probe.get("answerable") is not True:
            raise RuntimeError(f"frozen confuser {confuser!r} is not marked answerable")
        if str(historical.get("ds")) != str(probe.get("ds")) or str(probe.get("ds")) != job["dataset"]:
            raise RuntimeError(f"dataset disagreement for frozen confuser {confuser!r}")
        question = str(probe.get("q") or "")
        gold = str(probe.get("gold") or "")
        if not question or not gold:
            raise RuntimeError(f"empty probe question/gold for {confuser!r}")
        entries = job["entries"]
        raw_hash = context_hash(entries)
        case_key = f"{job['dataset']}|{job['qid']}|{confuser}"
        cases.append(
            {
                "key": case_key,
                "dataset_name": job["dataset_name"],
                "dataset": job["dataset"],
                "qid": job["qid"],
                "confuser_id": confuser,
                "diagnosis_K": job["diagnosis_K"],
                "context_take": job["context_take"],
                "source_row_index": job["source_row_index"],
                "question": question,
                "gold": gold,
                "entries": entries,
                "context_ids": [entry_id(item) for item in entries],
                "display_context_ids": [entry_id(item) for item in display_entries(entries)],
                "context_hash": raw_hash,
                "displayed_context_hash": displayed_context_hash(entries),
                "historical": {
                    "intact": bool(historical["intact"]),
                    "deleted": bool(historical.get("deleted")),
                    "enriched": bool(historical.get("enriched")),
                },
            }
        )

    cohort_id_hash = sha256_text(
        "\n".join(sorted(f"{case['dataset']}|{case['confuser_id']}" for case in cases))
    )
    source_manifest = [
        {
            "ds": case["dataset"],
            "qid": case["qid"],
            "confuser": case["confuser_id"],
            "K": case["diagnosis_K"],
            "context_hash": case["context_hash"],
            "q": case["question"],
            "gold": case["gold"],
        }
        for case in cases
    ]
    source_manifest_hash = sha256_text(
        canonical_json(sorted(source_manifest, key=lambda item: (item["ds"], item["qid"], item["confuser"])))
    )
    if cohort_id_hash != EXPECTED_COHORT_ID_SHA256:
        raise RuntimeError(
            "frozen cohort identity hash changed: "
            f"expected {EXPECTED_COHORT_ID_SHA256}, got {cohort_id_hash}"
        )
    if source_manifest_hash != EXPECTED_SOURCE_MANIFEST_SHA256:
        raise RuntimeError(
            "frozen source/context manifest hash changed: "
            f"expected {EXPECTED_SOURCE_MANIFEST_SHA256}, got {source_manifest_hash}"
        )

    # Ensure the unique map and the row list stayed mutually consistent.
    if len(pairs) != len(pair_rows):
        raise RuntimeError("unexpected duplicate historical preservation rows")
    cases.sort(key=lambda case: (case["dataset"], case["qid"], case["confuser_id"]))
    summary = {
        "n_probes": len(probes),
        "n_historical_pairs": len(pair_rows),
        "n_frozen": len(cases),
        "cohort_id_sha256": cohort_id_hash,
        "source_manifest_sha256": source_manifest_hash,
        "by_dataset": dict(sorted(Counter(case["dataset"] for case in cases).items())),
        "by_diagnosis_K": {
            str(key): value for key, value in sorted(Counter(case["diagnosis_K"] for case in cases).items())
        },
        "context_size_min": min(len(case["entries"]) for case in cases),
        "context_size_max": max(len(case["entries"]) for case in cases),
        "context_entry_slots": sum(len(case["entries"]) for case in cases),
    }
    return cases, summary


def collect_context_records(cases: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return exact dataset+ID+source variants, never a globally ID-keyed view."""
    records: dict[str, dict[str, Any]] = {}
    for case in cases:
        for row in case["entries"]:
            record_id = entry_id(row)
            if not record_id:
                raise RuntimeError(f"empty entry_id in case {case['key']}")
            variant_key = enrichment_variant_key(case["dataset"], row)
            if variant_key not in records:
                records[variant_key] = {
                    **dict(row),
                    "_dataset": case["dataset"],
                    "_variant_key": variant_key,
                    "_source_variant_sha256": source_variant_sha256(row),
                }
    return records


def build_historical_repair_jobs() -> list[dict[str, Any]]:
    """Rebuild exactly the 299 qid/K rows present in the completed repair output.

    The current LoCoMo K-growth file contains rows appended after the repair run,
    so using every currently diagnosed row would incorrectly produce 348 jobs.
    The completed per-case output is therefore the frozen row manifest.
    """
    result_rows = read_jsonl(NATURAL_REPAIR_OUT / "per_case.jsonl")
    frozen: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in result_rows:
        key = (str(row.get("ds", "")), str(row.get("qid", "")), int(row.get("K", -1)))
        if not all((key[0], key[1])) or key[2] < 1:
            raise RuntimeError("malformed historical natural-repair result row")
        meta = frozen.setdefault(key, {"subtype": row.get("subtype")})
        if meta.get("subtype") != row.get("subtype"):
            raise RuntimeError(f"subtype disagreement in historical repair results for {key}")
    if len(frozen) != EXPECTED_REPAIR_JOBS:
        raise RuntimeError(
            f"historical natural-repair job set changed: expected {EXPECTED_REPAIR_JOBS}, got {len(frozen)}"
        )

    jobs: list[dict[str, Any]] = []
    for spec in DATASETS:
        cache = load_context_cache(spec["context"])
        queries = {
            str(row["question_id"]): row
            for row in json.loads((spec["processed"] / "queries.json").read_text(encoding="utf-8"))
        }
        evidence_map = json.loads((spec["processed"] / "evidence_map.json").read_text(encoding="utf-8"))
        dataset_keys = {key for key in frozen if key[0] == spec["key"]}
        seen_keys: set[tuple[str, str, int]] = set()
        # Preserve the original per-row order: the legacy generator's global
        # ``uniq[id]`` overwrite semantics depended on it.
        for source_row in read_jsonl(spec["perrow"]):
            key = (spec["key"], str(source_row.get("qid", "")), int(source_row.get("K", -1)))
            if key not in dataset_keys or key in seen_keys:
                continue
            seen_keys.add(key)
            dataset, qid, k_value = key
            if qid not in cache or qid not in queries:
                raise RuntimeError(f"cannot reconstruct historical repair row {(dataset, qid, k_value)}")
            query = queries[qid]
            question = query.get("question") or query.get("question_text")
            gold = query.get("answer") or query.get("gold")
            if not question or gold is None:
                raise RuntimeError(f"empty question/gold for historical repair row {(dataset, qid, k_value)}")
            entries = [dict(row) for row in cache[qid][:k_value]]
            if len(entries) != k_value:
                raise RuntimeError(
                    f"historical repair context shorter than K for {(dataset, qid, k_value)}: {len(entries)}"
                )
            jobs.append(
                {
                    "key": f"{dataset}|{qid}|{k_value}",
                    "dataset_name": spec["name"],
                    "dataset": dataset,
                    "qid": qid,
                    "K": k_value,
                    "subtype": frozen[(dataset, qid, k_value)]["subtype"],
                    "question": str(question),
                    "gold": str(gold),
                    "evidence_ids": set(str(item) for item in evidence_map.get(qid, [])),
                    "entries": entries,
                    "context_ids": [entry_id(row) for row in entries],
                    "context_hash": context_hash(entries),
                }
            )
        if seen_keys != dataset_keys:
            raise RuntimeError(
                f"could not locate {len(dataset_keys - seen_keys)} frozen repair rows in {spec['perrow']}"
            )
    if len(jobs) != EXPECTED_REPAIR_JOBS:
        raise RuntimeError(f"reconstructed {len(jobs)} historical repair jobs, expected {EXPECTED_REPAIR_JOBS}")
    return jobs


def reconstruct_base_enrichment_provenance() -> dict[str, dict[str, Any]]:
    """Recover which exact source variant produced each legacy ID-keyed rewrite.

    The enrichment file was created in two recorded stages: first the 181 S/M
    jobs (4,059 IDs), then 118 LoCoMo jobs adding 972 new IDs.  Within a stage,
    same_reader_natural_repair.py used ``uniq[id] = source`` in dataset/job
    order, so M overwrote colliding S IDs.  On the second run, already-existing
    IDs were skipped and retained their first-stage source.
    """
    jobs = build_historical_repair_jobs()
    provenance: dict[str, dict[str, Any]] = {}
    for job in jobs:
        if job["dataset"] == "locomo":
            continue
        for row in job["entries"]:
            provenance[entry_id(row)] = {
                "dataset": job["dataset"],
                "qid": job["qid"],
                "K": job["K"],
                "entry_id": entry_id(row),
                "source_variant_sha256": source_variant_sha256(row),
                "source_text_sha256": sha256_text(str(row.get("text", ""))),
                "source_timestamp": str(row.get("timestamp", "")),
                "source_text": str(row.get("text", "")),
            }
    first_stage_ids = set(provenance)
    if len(first_stage_ids) != EXPECTED_FIRST_REPAIR_ENRICH_IDS:
        raise RuntimeError(
            f"legacy enrichment first-stage provenance changed: expected "
            f"{EXPECTED_FIRST_REPAIR_ENRICH_IDS}, got {len(first_stage_ids)}"
        )
    locomo_new: dict[str, dict[str, Any]] = {}
    for job in jobs:
        if job["dataset"] != "locomo":
            continue
        for row in job["entries"]:
            record_id = entry_id(row)
            if record_id not in first_stage_ids:
                locomo_new[record_id] = {
                    "dataset": job["dataset"],
                    "qid": job["qid"],
                    "K": job["K"],
                    "entry_id": record_id,
                    "source_variant_sha256": source_variant_sha256(row),
                    "source_text_sha256": sha256_text(str(row.get("text", ""))),
                    "source_timestamp": str(row.get("timestamp", "")),
                    "source_text": str(row.get("text", "")),
                }
    provenance.update(locomo_new)
    if len(provenance) != EXPECTED_FINAL_REPAIR_ENRICH_IDS:
        raise RuntimeError(
            f"legacy enrichment final provenance changed: expected "
            f"{EXPECTED_FINAL_REPAIR_ENRICH_IDS}, got {len(provenance)}"
        )
    return provenance


def load_base_enrichment() -> tuple[dict[str, str], dict[str, Any]]:
    enrichment: dict[str, str] = {}
    invalid: list[str] = []
    rows = read_jsonl(BASE_ENRICH_MAP)
    for row in rows:
        record_id = str(row.get("id", ""))
        rewritten = row.get("rw")
        if not record_id or not isinstance(rewritten, str) or not rewritten.strip() or row.get("ok") is False:
            if record_id:
                invalid.append(record_id)
            continue
        if record_id in enrichment and enrichment[record_id] != rewritten:
            raise RuntimeError(f"conflicting base enrichment rows for {record_id!r}")
        enrichment[record_id] = rewritten
    return enrichment, {"rows": len(rows), "valid": len(enrichment), "invalid_ids": sorted(set(invalid))}


def load_additional_enrichment(path: Path) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    enrichment: dict[str, str] = {}
    latest: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return enrichment, latest
    for row in read_jsonl(path):
        variant_key = str(row.get("variant_key", ""))
        if not variant_key:
            continue
        latest[variant_key] = row
        rewritten = row.get("rw")
        if row.get("status") == "ok" and isinstance(rewritten, str) and rewritten.strip():
            enrichment[variant_key] = rewritten
    return enrichment, latest


def resolve_variant_enrichment(
    records: dict[str, dict[str, Any]],
    base_by_id: dict[str, str],
    additional_by_variant: dict[str, str],
    provenance: dict[str, dict[str, Any]],
) -> tuple[dict[str, str], dict[str, Any]]:
    if set(base_by_id) != set(provenance):
        raise RuntimeError(
            "legacy enrichment IDs do not match reconstructed generator provenance: "
            f"base_only={len(set(base_by_id) - set(provenance))}, "
            f"provenance_only={len(set(provenance) - set(base_by_id))}"
        )
    resolved: dict[str, str] = {}
    reused_base: list[str] = []
    wrong_legacy_variant: list[str] = []
    absent_legacy_id: list[str] = []
    for variant_key, record in records.items():
        record_id = entry_id(record)
        source_hash = source_variant_sha256(record)
        legacy_source = provenance.get(record_id)
        if record_id not in base_by_id:
            absent_legacy_id.append(variant_key)
        elif legacy_source and source_hash == legacy_source["source_variant_sha256"]:
            resolved[variant_key] = base_by_id[record_id]
            reused_base.append(variant_key)
        else:
            wrong_legacy_variant.append(variant_key)
        if variant_key in additional_by_variant:
            resolved[variant_key] = additional_by_variant[variant_key]
    missing = sorted(set(records) - set(resolved))
    return resolved, {
        "n_exact_variants": len(records),
        "reused_legacy_exact_source": len(reused_base),
        "legacy_id_absent_variants": len(absent_legacy_id),
        "legacy_wrong_source_variants": len(wrong_legacy_variant),
        "legacy_wrong_source_variant_keys": sorted(wrong_legacy_variant),
        "additional_variant_success": len(set(records) & set(additional_by_variant)),
        "remaining_missing": len(missing),
        "remaining_missing_variant_keys": missing,
    }


def legacy_variant_impact(
    cases: Iterable[dict[str, Any]],
    base_by_id: dict[str, str],
    provenance: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    datasets = [spec["key"] for spec in DATASETS]
    slots: Counter[str] = Counter()
    affected_cases: Counter[str] = Counter()
    confuser_cases: Counter[str] = Counter()
    variants: set[str] = set()
    for case in cases:
        case_affected = False
        for row in case["entries"]:
            record_id = entry_id(row)
            legacy_source = provenance.get(record_id)
            if (
                record_id in base_by_id
                and legacy_source
                and source_variant_sha256(row) != legacy_source["source_variant_sha256"]
            ):
                slots[case["dataset"]] += 1
                variants.add(enrichment_variant_key(case["dataset"], row))
                case_affected = True
        if case_affected:
            affected_cases[case["dataset"]] += 1
        confuser_rows = [row for row in case["entries"] if entry_id(row) == case["confuser_id"]]
        if len(confuser_rows) != 1:
            raise RuntimeError(
                f"expected exactly one confuser in frozen context {case['key']}, got {len(confuser_rows)}"
            )
        confuser = confuser_rows[0]
        confuser_source = provenance.get(case["confuser_id"])
        if (
            case["confuser_id"] in base_by_id
            and confuser_source
            and source_variant_sha256(confuser) != confuser_source["source_variant_sha256"]
        ):
            confuser_cases[case["dataset"]] += 1
    return {
        "affected_dataset_record_variants": len(variants),
        "affected_record_slots": sum(slots.values()),
        "full_context_cas_exposed_rows": sum(affected_cases.values()),
        "historical_confuser_only_enrich_exposed_rows": sum(confuser_cases.values()),
        "affected_slot_distribution": {dataset: slots[dataset] for dataset in datasets},
        "full_context_cas_exposed_distribution": {
            dataset: affected_cases[dataset] for dataset in datasets
        },
        "historical_confuser_only_enrich_exposed_distribution": {
            dataset: confuser_cases[dataset] for dataset in datasets
        },
    }


def build_preservation_collision_manifest(
    cases: Iterable[dict[str, Any]],
    base_by_id: dict[str, str],
    provenance: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    manifest: list[dict[str, Any]] = []
    for case in cases:
        displayed_positions = {
            id(row): position for position, row in enumerate(display_entries(case["entries"]), 1)
        }
        wrong: list[dict[str, Any]] = []
        for retrieval_position, row in enumerate(case["entries"]):
            record_id = entry_id(row)
            legacy_source = provenance.get(record_id)
            if (
                record_id not in base_by_id
                or not legacy_source
                or source_variant_sha256(row) == legacy_source["source_variant_sha256"]
            ):
                continue
            current_text = str(row.get("text", ""))
            current_timestamp = str(row.get("timestamp", ""))
            wrong.append(
                {
                    "entry_id": record_id,
                    "variant_key": enrichment_variant_key(case["dataset"], row),
                    "is_confuser": record_id == case["confuser_id"],
                    "retrieval_position_0based": retrieval_position,
                    "display_position_1based": displayed_positions[id(row)],
                    "current_source_variant_sha256": source_variant_sha256(row),
                    "current_text_sha256": sha256_text(current_text),
                    "current_timestamp": current_timestamp,
                    "legacy_rewrite_source_dataset": legacy_source["dataset"],
                    "legacy_rewrite_source_variant_sha256": legacy_source[
                        "source_variant_sha256"
                    ],
                    "legacy_rewrite_source_text_sha256": legacy_source["source_text_sha256"],
                    "legacy_rewrite_source_timestamp": legacy_source["source_timestamp"],
                    "source_text_differs": current_text != legacy_source["source_text"],
                    "source_timestamp_differs": current_timestamp
                    != legacy_source["source_timestamp"],
                    "legacy_rewrite_sha256": sha256_text(base_by_id[record_id]),
                }
            )
        if wrong:
            manifest.append(
                {
                    "key": case["key"],
                    "dataset": case["dataset"],
                    "qid": case["qid"],
                    "confuser_id": case["confuser_id"],
                    "diagnosis_K": case["diagnosis_K"],
                    "context_hash": case["context_hash"],
                    "historical_enrich_exposed": any(item["is_confuser"] for item in wrong),
                    "full_context_cas_exposed": True,
                    "historical": case["historical"],
                    "wrong_source_records": wrong,
                }
            )
    manifest.sort(key=lambda row: (row["dataset"], row["qid"], row["confuser_id"]))
    return manifest


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> list[float] | None:
    if n <= 0:
        return None
    proportion = successes / n
    denominator = 1 + z * z / n
    center = (proportion + z * z / (2 * n)) / denominator
    radius = (
        z
        * math.sqrt(proportion * (1 - proportion) / n + z * z / (4 * n * n))
        / denominator
    )
    return [max(0.0, center - radius), min(1.0, center + radius)]


def paired_boolean_mcnemar(pairs: Iterable[tuple[bool, bool]]) -> dict[str, Any]:
    values = list(pairs)
    n10 = sum(left and not right for left, right in values)
    n01 = sum((not left) and right for left, right in values)
    discordant = n10 + n01
    if discordant:
        tail = sum(math.comb(discordant, k) for k in range(min(n10, n01) + 1)) / (
            2**discordant
        )
        p_value = min(1.0, 2 * tail)
    else:
        p_value = 1.0
    return {
        "n": len(values),
        "n10_enrich1_delete0": n10,
        "n01_enrich0_delete1": n01,
        "p_exact_two_sided": p_value,
    }


def historical_preservation_subset(
    cases: Iterable[dict[str, Any]], excluded_keys: set[str]
) -> dict[str, Any]:
    kept = [case for case in cases if case["key"] not in excluded_keys]
    deleted = [bool(case["historical"]["deleted"]) for case in kept]
    enriched = [bool(case["historical"]["enriched"]) for case in kept]
    n = len(kept)
    deleted_success = sum(deleted)
    enriched_success = sum(enriched)
    return {
        "n": n,
        "excluded": len(excluded_keys),
        "by_dataset": dict(sorted(Counter(case["dataset"] for case in kept).items())),
        "deletion": {
            "preserved": deleted_success,
            "rate": deleted_success / n if n else None,
            "wilson_95": wilson_interval(deleted_success, n),
        },
        "enrichment": {
            "preserved": enriched_success,
            "rate": enriched_success / n if n else None,
            "wilson_95": wilson_interval(enriched_success, n),
        },
        "mcnemar_enrichment_vs_deletion": paired_boolean_mcnemar(zip(enriched, deleted)),
    }


def collision_free_historical_stats(
    cases: list[dict[str, Any]], manifest: list[dict[str, Any]]
) -> dict[str, Any]:
    exact_exposed = {row["key"] for row in manifest if row["historical_enrich_exposed"]}
    conservative_exposed = {row["key"] for row in manifest}
    return {
        "all_frozen_180": historical_preservation_subset(cases, set()),
        "exclude_12_historical_confuser_enrich_exposed": historical_preservation_subset(
            cases, exact_exposed
        ),
        "exclude_19_any_context_collision_exposed_conservative": historical_preservation_subset(
            cases, conservative_exposed
        ),
        "exact_exposed_key_sha256": sha256_text("\n".join(sorted(exact_exposed))),
        "conservative_exposed_key_sha256": sha256_text(
            "\n".join(sorted(conservative_exposed))
        ),
    }


class ChatCallError(RuntimeError):
    pass


class ChatClient:
    def __init__(self, args: argparse.Namespace):
        self.key = os.environ.get("OPENAI_API_KEY", "")
        self.base_url = args.base_url
        if not self.base_url:
            raise RuntimeError(
                "no chat-completions endpoint configured: set OPENAI_BASE_URL or pass --base-url"
            )
        self.timeout = args.timeout
        self.network_retries = args.network_retries
        proxy = args.proxy
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy, "https": proxy}) if proxy else urllib.request.ProxyHandler({})
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": model, "messages": messages, "temperature": 0}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        errors: list[str] = []
        called_at = utc_now()
        for attempt in range(1, self.network_retries + 1):
            try:
                request = urllib.request.Request(
                    self.base_url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                             "User-Agent": "ccg-ndd-experiments/1.0"},
                )
                with self.opener.open(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                content = body["choices"][0]["message"]["content"] or ""
                if content.strip().lower().startswith("<html"):
                    raise RuntimeError("unexpected non-JSON response")
                return {
                    "content": content,
                    "model": model,
                    "served_model": body.get("model"),
                    "usage": body.get("usage") or {},
                    "called_at_utc": called_at,
                    "network_attempts": attempt,
                    "network_errors": errors,
                }
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")[:500]
                errors.append(f"HTTP {exc.code}: {body}")
                if exc.code == 400 and "temperature" in body and "temperature" in payload:
                    payload.pop("temperature", None)
                    continue
                if exc.code == 400 and "response_format" in body and "response_format" in payload:
                    payload.pop("response_format", None)
                    continue
            except Exception as exc:  # urllib exposes several transport-specific exception types.
                errors.append(f"{type(exc).__name__}: {str(exc)[:500]}")
            if attempt < self.network_retries:
                time.sleep(min(2 * attempt, 12))
        raise ChatCallError(f"{model} failed after {self.network_retries} attempts: {errors[-1] if errors else 'unknown'}")


def parse_rewrite(raw: str) -> str:
    candidates = [raw.strip()]
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match and match.group(0) not in candidates:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and isinstance(value.get("rewritten"), str) and value["rewritten"].strip():
            return value["rewritten"].strip()
    raise ValueError("response did not contain a non-empty JSON 'rewritten' string")


def generate_enrichment(
    variant_key: str,
    record: dict[str, Any],
    client: ChatClient,
    args: argparse.Namespace,
) -> dict[str, Any]:
    semantic_attempts: list[dict[str, Any]] = []
    for attempt in range(1, args.enrich_attempts + 1):
        try:
            user = ENRICH_TEMPLATE.format(
                timestamp=str(record.get("timestamp", "")), text=str(record.get("text", ""))
            )
            response = client.chat(
                [{"role": "system", "content": ENRICH_SYS}, {"role": "user", "content": user}],
                args.generator_model,
                json_mode=True,
            )
            try:
                rewritten = parse_rewrite(response["content"])
            except ValueError as exc:
                semantic_attempts.append(
                    {
                        **response,
                        "semantic_attempt": attempt,
                        "parse_status": "invalid",
                        "parse_error": str(exc),
                    }
                )
                continue
            semantic_attempts.append(
                {**response, "semantic_attempt": attempt, "parse_status": "ok"}
            )
            return {
                "variant_key": variant_key,
                "id": entry_id(record),
                "dataset": str(record.get("_dataset", "")),
                "status": "ok",
                "rw": rewritten,
                "source_variant_sha256": source_variant_sha256(record),
                "source_text_sha256": sha256_text(str(record.get("text", ""))),
                "source_timestamp": str(record.get("timestamp", "")),
                "semantic_attempts": semantic_attempts,
                "updated_at_utc": utc_now(),
            }
        except Exception as exc:
            semantic_attempts.append(
                {
                    "parse_status": "error",
                    "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                    "attempt": attempt,
                }
            )
    return {
        "variant_key": variant_key,
        "id": entry_id(record),
        "dataset": str(record.get("_dataset", "")),
        "status": "error",
        "rw": None,
        "source_variant_sha256": source_variant_sha256(record),
        "source_text_sha256": sha256_text(str(record.get("text", ""))),
        "source_timestamp": str(record.get("timestamp", "")),
        "semantic_attempts": semantic_attempts,
        "error": semantic_attempts[-1]["error"] if semantic_attempts else "unknown generator error",
        "updated_at_utc": utc_now(),
    }


def strict_parse_selector(raw: str, n_entries: int) -> list[int]:
    if not re.fullmatch(r"\s*[1-9]\d*(?:\s*,\s*[1-9]\d*)*\s*", raw):
        raise ValueError("not an indices-only comma-separated response")
    indices = [int(value) for value in re.findall(r"\d+", raw)]
    if len(indices) != len(set(indices)):
        raise ValueError("duplicate selector index")
    if any(index < 1 or index > n_entries for index in indices):
        raise ValueError(f"selector index outside 1..{n_entries}")
    return sorted(indices)


def run_selector(
    question: str,
    entries: list[dict[str, Any]],
    client: ChatClient,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    displayed = display_entries(entries)
    listing = "\n".join(
        f"[{index}] {str(row.get('text', '')).strip()[:400]}" for index, row in enumerate(displayed, 1)
    )
    user = SELECTOR_TEMPLATE.format(question=question, listing=listing)
    attempts: list[dict[str, Any]] = []
    for semantic_attempt in range(1, args.selector_attempts + 1):
        try:
            response = client.chat(
                [{"role": "system", "content": SELECTOR_SYS}, {"role": "user", "content": user}],
                args.selector_model,
            )
            try:
                indices = strict_parse_selector(response["content"], len(displayed))
            except ValueError as exc:
                attempts.append(
                    {
                        **response,
                        "semantic_attempt": semantic_attempt,
                        "parse_status": "invalid",
                        "parse_error": str(exc),
                    }
                )
                continue
            selected = [displayed[index - 1] for index in indices]
            attempts.append(
                {
                    **response,
                    "semantic_attempt": semantic_attempt,
                    "parse_status": "ok",
                    "parsed_indices": indices,
                }
            )
            return selected, {
                "status": "ok",
                "raw": response["content"],
                "raw_attempts": attempts,
                "selected_indices": indices,
                "selected_ids": [entry_id(row) for row in selected],
                "fallback_full": False,
                "fallback_reason": None,
            }
        except Exception as exc:
            attempts.append(
                {
                    "semantic_attempt": semantic_attempt,
                    "parse_status": "api_error",
                    "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                }
            )

    fallback_reason = "selector failed strict parsing/API after all semantic attempts"
    return list(entries), {
        "status": "fallback_full",
        "raw": next(
            (str(item.get("content")) for item in reversed(attempts) if item.get("content") is not None), None
        ),
        "raw_attempts": attempts,
        "selected_indices": list(range(1, len(displayed) + 1)),
        "selected_ids": [entry_id(row) for row in displayed],
        "fallback_full": True,
        "fallback_reason": fallback_reason,
    }


def parse_judge(raw: str) -> bool:
    tokens = set(re.findall(r"\b(CORRECT|INCORRECT)\b", raw.upper()))
    if tokens == {"CORRECT"}:
        return True
    if tokens == {"INCORRECT"}:
        return False
    raise ValueError(f"ambiguous judge response tokens: {sorted(tokens)}")


def run_reader_judge_pass(
    question: str,
    gold: str,
    entries: list[dict[str, Any]],
    client: ChatClient,
    args: argparse.Namespace,
    pass_index: int,
) -> dict[str, Any]:
    result: dict[str, Any] = {"pass": pass_index, "status": "error", "correct": None}
    try:
        user = READER_USR.replace("{context}", format_context(entries)).replace("{question}", question)
        reader = client.chat(
            [{"role": "system", "content": READER_SYS}, {"role": "user", "content": user}],
            args.reader_model,
        )
        result["reader_answer"] = reader["content"]
        result["reader_call"] = {key: value for key, value in reader.items() if key != "content"}
    except Exception as exc:
        result["error"] = f"reader {type(exc).__name__}: {str(exc)[:500]}"
        return result

    judge_prompt = (
        JUDGE_PROMPT.replace("{question}", question)
        .replace("{gold}", gold)
        .replace("{answer}", result["reader_answer"])
    )
    judge_attempts: list[dict[str, Any]] = []
    for semantic_attempt in range(1, args.judge_attempts + 1):
        try:
            judge = client.chat([{"role": "user", "content": judge_prompt}], args.judge_model)
            try:
                correct = parse_judge(judge["content"])
            except ValueError as exc:
                judge_attempts.append(
                    {
                        **judge,
                        "semantic_attempt": semantic_attempt,
                        "parse_status": "invalid",
                        "parse_error": str(exc),
                    }
                )
                continue
            judge_attempts.append(
                {
                    **judge,
                    "semantic_attempt": semantic_attempt,
                    "parse_status": "ok",
                    "parsed_correct": correct,
                }
            )
            result.update(
                {
                    "status": "ok",
                    "correct": correct,
                    "judge_raw": judge["content"],
                    "judge_attempts": judge_attempts,
                }
            )
            return result
        except Exception as exc:
            judge_attempts.append(
                {
                    "semantic_attempt": semantic_attempt,
                    "parse_status": "api_error",
                    "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                }
            )
    result["judge_raw"] = next(
        (str(item.get("content")) for item in reversed(judge_attempts) if item.get("content") is not None), None
    )
    result["judge_attempts"] = judge_attempts
    result["error"] = "judge failed strict parsing/API after all semantic attempts"
    return result


def run_reader_judge_arm(
    question: str,
    gold: str,
    entries: list[dict[str, Any]],
    client: ChatClient,
    args: argparse.Namespace,
) -> dict[str, Any]:
    passes = [
        run_reader_judge_pass(question, gold, entries, client, args, pass_index)
        for pass_index in (1, 2)
    ]
    ok = all(item.get("status") == "ok" for item in passes)
    return {
        "status": "ok" if ok else "error",
        "correct": all(bool(item["correct"]) for item in passes) if ok else None,
        "passes": passes,
        "context_ids": [entry_id(item) for item in entries],
        "display_context_ids": [entry_id(item) for item in display_entries(entries)],
        "context_hash": context_hash(entries),
        "displayed_context_hash": displayed_context_hash(entries),
        "n_context": len(entries),
        "errors": [str(item.get("error")) for item in passes if item.get("status") != "ok"],
    }


def enrich_context(
    dataset: str, entries: list[dict[str, Any]], enrichment: dict[str, str]
) -> list[dict[str, Any]]:
    missing = [
        enrichment_variant_key(dataset, row)
        for row in entries
        if enrichment_variant_key(dataset, row) not in enrichment
    ]
    if missing:
        raise RuntimeError(f"cannot build complete enriched context; missing {len(missing)} entries")
    return [{**row, "text": enrichment[enrichment_variant_key(dataset, row)]} for row in entries]


def stable_arm_order(case_key: str, arms: Iterable[str], seed: int) -> list[str]:
    return sorted(arms, key=lambda arm: sha256_text(f"{seed}|{case_key}|{arm}"))


def protocol_hash(args: argparse.Namespace) -> str:
    protocol = {
        "version": PROTOCOL_VERSION,
        "reader_model": args.reader_model,
        "judge_model": args.judge_model,
        "selector_model": args.selector_model,
        "generator_model": args.generator_model,
        "reader_system": READER_SYS,
        "reader_user": READER_USR,
        "judge_prompt": JUDGE_PROMPT,
        "selector_system": SELECTOR_SYS,
        "selector_template": SELECTOR_TEMPLATE,
        "enrich_system": ENRICH_SYS,
        "enrich_template": ENRICH_TEMPLATE,
        "reader_judge_passes": 2,
        "selector_attempts": args.selector_attempts,
        "judge_attempts": args.judge_attempts,
        "seed": args.seed,
    }
    return sha256_text(canonical_json(protocol))


def state_path(state_dir: Path, case_key: str) -> Path:
    return state_dir / f"{sha256_text(case_key)}.json"


def load_case_state(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"cannot read resume state {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"resume state is not an object: {path}")
    return value


def initial_case_record(
    case: dict[str, Any],
    confuser_enriched: list[dict[str, Any]],
    cas_enriched: list[dict[str, Any]],
    proto_hash: str,
    arm_order: list[str],
) -> dict[str, Any]:
    return {
        "key": case["key"],
        "protocol_version": PROTOCOL_VERSION,
        "protocol_hash": proto_hash,
        "dataset_name": case["dataset_name"],
        "dataset": case["dataset"],
        "qid": case["qid"],
        "confuser_id": case["confuser_id"],
        "diagnosis_K": case["diagnosis_K"],
        "context_take": case["context_take"],
        "question": case["question"],
        "gold": case["gold"],
        "context_ids": case["context_ids"],
        "display_context_ids": case["display_context_ids"],
        "context_hash": case["context_hash"],
        "displayed_context_hash": case["displayed_context_hash"],
        "enrich_confuser_only_context_hash": context_hash(confuser_enriched),
        "enrich_confuser_only_displayed_context_hash": displayed_context_hash(confuser_enriched),
        "cas_full_enriched_context_hash": context_hash(cas_enriched),
        "cas_full_enriched_displayed_context_hash": displayed_context_hash(cas_enriched),
        "historical": case["historical"],
        "arm_order": arm_order,
        "arms": {},
        "status": "pending",
        "errors": [],
        "created_at_utc": utc_now(),
        "updated_at_utc": utc_now(),
    }


def validate_resume_state(
    state: dict[str, Any],
    case: dict[str, Any],
    confuser_enriched: list[dict[str, Any]],
    cas_enriched: list[dict[str, Any]],
    proto_hash: str,
) -> None:
    checks = {
        "key": case["key"],
        "protocol_hash": proto_hash,
        "context_hash": case["context_hash"],
        "enrich_confuser_only_context_hash": context_hash(confuser_enriched),
        "cas_full_enriched_context_hash": context_hash(cas_enriched),
    }
    for field, expected in checks.items():
        if state.get(field) != expected:
            raise RuntimeError(
                f"resume state mismatch for {case['key']} field {field}: "
                f"expected {expected!r}, got {state.get(field)!r}; use a new output directory"
            )


def execute_case(
    case: dict[str, Any],
    enrichment: dict[str, str],
    client: ChatClient,
    args: argparse.Namespace,
    state_dir: Path,
    proto_hash: str,
) -> dict[str, Any]:
    raw = case["entries"]
    cas_enriched = enrich_context(case["dataset"], raw, enrichment)
    confuser_enriched = [
        (
            {
                **row,
                "text": enrichment[enrichment_variant_key(case["dataset"], row)],
            }
            if entry_id(row) == case["confuser_id"]
            else row
        )
        for row in raw
    ]
    arms = list(CORE_ARMS) + (["deletion"] if args.include_deletion else [])
    order = stable_arm_order(case["key"], arms, args.seed)
    path = state_path(state_dir, case["key"])
    state = load_case_state(path)
    if state is None:
        state = initial_case_record(case, confuser_enriched, cas_enriched, proto_hash, order)
        atomic_write_json(path, state)
    else:
        validate_resume_state(state, case, confuser_enriched, cas_enriched, proto_hash)
        state["arm_order"] = order
        if not isinstance(state.get("arms"), dict):
            state["arms"] = {}

    for arm in order:
        old = state["arms"].get(arm)
        if isinstance(old, dict) and old.get("status") == "ok":
            continue
        try:
            selector: dict[str, Any] | None = None
            if arm == "no_edit":
                arm_entries = raw
            elif arm == "enrich":
                arm_entries = confuser_enriched
            elif arm == "deletion":
                arm_entries = [row for row in raw if entry_id(row) != case["confuser_id"]]
            elif arm == "selection":
                arm_entries, selector = run_selector(case["question"], raw, client, args)
            elif arm == "cas":
                arm_entries, selector = run_selector(case["question"], cas_enriched, client, args)
            else:
                raise RuntimeError(f"unknown arm {arm!r}")
            result = run_reader_judge_arm(
                case["question"], case["gold"], arm_entries, client, args
            )
            if selector is not None:
                result["selector"] = selector
            result["arm"] = arm
            result["updated_at_utc"] = utc_now()
            state["arms"][arm] = result
        except Exception as exc:
            state["arms"][arm] = {
                "arm": arm,
                "status": "error",
                "correct": None,
                "error": f"{type(exc).__name__}: {str(exc)[:1000]}",
                "updated_at_utc": utc_now(),
            }
        state["updated_at_utc"] = utc_now()
        required = set(arms)
        state["errors"] = [
            f"{name}: {value.get('error') or '; '.join(value.get('errors', []))}"
            for name, value in state["arms"].items()
            if name in required and isinstance(value, dict) and value.get("status") != "ok"
        ]
        state["status"] = (
            "complete"
            if required.issubset(state["arms"])
            and all(state["arms"][name].get("status") == "ok" for name in required)
            else "partial"
        )
        atomic_write_json(path, state)
    # Recompute completion even when every requested arm was already valid and
    # therefore skipped by resume (for example, when a prior run requested a
    # different optional arm set).
    required = set(arms)
    state["errors"] = [
        f"{name}: {value.get('error') or '; '.join(value.get('errors', []))}"
        for name, value in state["arms"].items()
        if name in required and isinstance(value, dict) and value.get("status") != "ok"
    ]
    state["status"] = (
        "complete"
        if required.issubset(state["arms"])
        and all(state["arms"][name].get("status") == "ok" for name in required)
        else "partial"
    )
    state["updated_at_utc"] = utc_now()
    atomic_write_json(path, state)
    return state


def materialize_per_case(cases: list[dict[str, Any]], state_dir: Path, output: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for case in cases:
        state = load_case_state(state_path(state_dir, case["key"]))
        if state is None:
            missing.append(case["key"])
        else:
            rows.append(state)
    rows.sort(key=lambda row: (str(row.get("dataset")), str(row.get("qid")), str(row.get("confuser_id"))))
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    atomic_write_text(output, text)
    if missing:
        log(f"warning: {len(missing)} cases have no state yet")
    return rows


def exact_mcnemar(rows: Iterable[dict[str, Any]], left: str, right: str) -> dict[str, Any]:
    pairs: list[tuple[bool, bool]] = []
    for row in rows:
        left_row = row.get("arms", {}).get(left, {})
        right_row = row.get("arms", {}).get(right, {})
        if left_row.get("status") == "ok" and right_row.get("status") == "ok":
            pairs.append((bool(left_row["correct"]), bool(right_row["correct"])))
    n10 = sum(a and not b for a, b in pairs)
    n01 = sum((not a) and b for a, b in pairs)
    discordant = n10 + n01
    if discordant:
        tail = sum(math.comb(discordant, k) for k in range(0, min(n10, n01) + 1)) / (2**discordant)
        p_value = min(1.0, 2 * tail)
    else:
        p_value = 1.0
    return {"left": left, "right": right, "n": len(pairs), "n10": n10, "n01": n01, "p_exact": p_value}


def add_holm_adjustment(tests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add step-down Holm-adjusted p-values to one prespecified test family."""
    order = sorted(range(len(tests)), key=lambda index: float(tests[index]["p_exact"]))
    running = 0.0
    adjusted = [1.0] * len(tests)
    family_size = len(tests)
    for rank, index in enumerate(order):
        candidate = min(1.0, (family_size - rank) * float(tests[index]["p_exact"]))
        running = max(running, candidate)
        adjusted[index] = running
    return [
        {**test, "p_holm": adjusted[index], "holm_family_size": family_size}
        for index, test in enumerate(tests)
    ]


def arm_summary(rows: Iterable[dict[str, Any]], arm: str) -> dict[str, Any]:
    values = [row.get("arms", {}).get(arm) for row in rows]
    present = [value for value in values if isinstance(value, dict)]
    valid = [value for value in present if value.get("status") == "ok"]
    correct = [bool(value["correct"]) for value in valid]
    result: dict[str, Any] = {
        "n_present": len(present),
        "n_valid": len(valid),
        "n_error": sum(value.get("status") != "ok" for value in present),
        "n_correct_2of2": sum(correct),
        "correct_rate_2of2": sum(correct) / len(correct) if correct else None,
        "wilson_95": wilson_interval(sum(correct), len(correct)),
    }
    if arm in {"selection", "cas"}:
        selectors = [value.get("selector", {}) for value in valid]
        sizes = [len(selector.get("selected_ids", [])) for selector in selectors]
        result.update(
            {
                "selector_fallback_full": sum(bool(selector.get("fallback_full")) for selector in selectors),
                "selector_fallback_rate": (
                    sum(bool(selector.get("fallback_full")) for selector in selectors) / len(selectors)
                    if selectors
                    else None
                ),
                "selected_size_mean": sum(sizes) / len(sizes) if sizes else None,
                "selected_size_min": min(sizes) if sizes else None,
                "selected_size_max": max(sizes) if sizes else None,
            }
        )
    return result


def build_report(
    rows: list[dict[str, Any]],
    cohort_summary: dict[str, Any],
    enrichment_summary: dict[str, Any],
    args: argparse.Namespace,
    proto_hash: str,
) -> dict[str, Any]:
    arms = list(CORE_ARMS) + (["deletion"] if args.include_deletion else [])
    comparison_specs = [
        ("cas_vs_selection", "cas", "selection"),
        ("cas_vs_enrich", "cas", "enrich"),
        ("cas_vs_no_edit", "cas", "no_edit"),
        ("selection_vs_no_edit", "selection", "no_edit"),
        ("enrich_vs_no_edit", "enrich", "no_edit"),
    ]
    if args.include_deletion:
        comparison_specs.append(("enrich_vs_deletion", "enrich", "deletion"))
    adjusted_tests = add_holm_adjustment(
        [exact_mcnemar(rows, left, right) for _, left, right in comparison_specs]
    )
    paired = {
        name: test for (name, _, _), test in zip(comparison_specs, adjusted_tests)
    }
    report: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_hash": proto_hash,
        "generated_at_utc": utc_now(),
        "models": {
            "reader": args.reader_model,
            "judge": args.judge_model,
            "selector": args.selector_model,
            "generator": args.generator_model,
        },
        "definition": {
            "cohort": "historical natural-preservation rows with intact == true; frozen before new calls",
            "context": "original qT diagnosis context ctx[qid][:max(10, diagnosis_K)], not qC retrieval",
            "correct": "both of two independent reader/judge passes correct",
            "selector": "strict comma-separated indices; retry then explicitly marked full-context fallback",
            "enrich": "replace the confuser only, exactly matching the historical preservation arm",
            "cas": "independently enrich every context record, then apply the strict selector",
        },
        "cohort": cohort_summary,
        "enrichment": enrichment_summary,
        "required_arms": arms,
        "n_case_rows": len(rows),
        "n_complete": sum(row.get("status") == "complete" for row in rows),
        "n_partial_or_error": sum(row.get("status") != "complete" for row in rows),
        "overall": {arm: arm_summary(rows, arm) for arm in arms},
        "by_dataset": {
            dataset: {
                arm: arm_summary([row for row in rows if row.get("dataset") == dataset], arm)
                for arm in arms
            }
            for dataset in sorted({str(row.get("dataset")) for row in rows})
        },
        "paired": paired,
    }
    return report


def write_cohort_manifest(cases: list[dict[str, Any]], path: Path) -> None:
    rows = []
    for case in cases:
        rows.append(
            {
                key: value
                for key, value in case.items()
                if key not in {"entries"}
            }
        )
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise RuntimeError(f"existing frozen manifest differs from reconstructed source: {path}")
    atomic_write_text(path, text)


def dry_run_summary(
    cases: list[dict[str, Any]],
    cohort_summary: dict[str, Any],
    records: dict[str, dict[str, Any]],
    base_summary: dict[str, Any],
    resolution: dict[str, Any],
    legacy_impact: dict[str, Any],
    historical_collision_free: dict[str, Any],
    collision_manifest_hash: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    missing_all = resolution["remaining_missing_variant_keys"]
    arms = list(CORE_ARMS) + (["deletion"] if args.include_deletion else [])
    calls_per_case = 18 + (4 if args.include_deletion else 0)
    return {
        "mode": "dry-run",
        "api_calls_made": 0,
        "validation": "passed",
        "cohort": cohort_summary,
        "unique_context_record_variants": len(records),
        "legacy_enrichment_map": base_summary,
        "legacy_id_collision_impact": legacy_impact,
        "collision_exposed_manifest_sha256": collision_manifest_hash,
        "collision_free_historical_preservation": historical_collision_free,
        "variant_resolution": resolution,
        "remaining_enrichment_missing": len(missing_all),
        "remaining_missing_variant_keys": missing_all,
        "planned_arms": arms,
        "planned_min_api_calls": len(cases) * calls_per_case + len(missing_all),
        "planned_case_calls": len(cases) * calls_per_case,
        "planned_generator_calls": len(missing_all),
        "note": "minimum assumes one valid selector and judge response per semantic attempt",
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="validate/freeze inputs and make zero API calls")
    parser.add_argument("--summarize-only", action="store_true", help="rebuild the report from persisted state without API calls")
    parser.add_argument("--include-deletion", action="store_true", help="also run a raw-context deletion anchor")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--reader-model", default=DEFAULT_READER)
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE)
    parser.add_argument("--selector-model", default=DEFAULT_SELECTOR)
    parser.add_argument("--generator-model", default=DEFAULT_GENERATOR)
    parser.add_argument("--selector-attempts", type=int, default=3)
    parser.add_argument("--judge-attempts", type=int, default=2)
    parser.add_argument("--enrich-attempts", type=int, default=3)
    parser.add_argument("--network-retries", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument(
        "--proxy",
        default=os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY") or "",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    for name in ("workers", "selector_attempts", "judge_attempts", "enrich_attempts", "network_retries", "timeout"):
        if getattr(args, name) < 1:
            raise RuntimeError(f"--{name.replace('_', '-')} must be >= 1")


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    validate_args(args)
    cases, cohort_summary = build_frozen_cohort()
    records = collect_context_records(cases)
    base_enrichment, base_summary = load_base_enrichment()
    provenance = reconstruct_base_enrichment_provenance()
    additions_path = args.out / "enrich_additions.jsonl"
    additional_enrichment, _ = load_additional_enrichment(additions_path)
    enrichment, resolution = resolve_variant_enrichment(
        records, base_enrichment, additional_enrichment, provenance
    )
    legacy_impact = legacy_variant_impact(cases, base_enrichment, provenance)
    collision_manifest = build_preservation_collision_manifest(
        cases, base_enrichment, provenance
    )
    collision_manifest_hash = sha256_text(
        canonical_json(
            [
                {
                    "key": row["key"],
                    "historical_enrich_exposed": row["historical_enrich_exposed"],
                    "variant_keys": [
                        item["variant_key"] for item in row["wrong_source_records"]
                    ],
                }
                for row in collision_manifest
            ]
        )
    )
    if collision_manifest_hash != EXPECTED_PRESERVATION_COLLISION_MANIFEST_SHA256:
        raise RuntimeError(
            "preservation collision manifest changed: expected "
            f"{EXPECTED_PRESERVATION_COLLISION_MANIFEST_SHA256}, got {collision_manifest_hash}"
        )
    historical_collision_free = collision_free_historical_stats(cases, collision_manifest)

    if args.dry_run:
        summary = dry_run_summary(
            cases,
            cohort_summary,
            records,
            base_summary,
            resolution,
            legacy_impact,
            historical_collision_free,
            collision_manifest_hash,
            args,
        )
        args.out.mkdir(parents=True, exist_ok=True)
        atomic_write_text(
            args.out / "collision_exposed_rows.jsonl",
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in collision_manifest),
        )
        atomic_write_json(args.out / "dry_run_report.json", summary)
        print(json.dumps(compact_long_string_lists(summary), ensure_ascii=False, indent=2))
        return 0

    if args.summarize_only:
        args.out.mkdir(parents=True, exist_ok=True)
        state_dir = args.out / "state/cases"
        rows = materialize_per_case(cases, state_dir, args.out / "per_case.jsonl")
        enrichment_summary = {
            "base": base_summary,
            "legacy_id_collision_impact": legacy_impact,
            "collision_exposed_manifest_sha256": collision_manifest_hash,
            "collision_free_historical_preservation": historical_collision_free,
            "variant_resolution": resolution,
        }
        proto_hash = protocol_hash(args)
        report = build_report(rows, cohort_summary, enrichment_summary, args, proto_hash)
        report["status"] = "complete" if report["n_complete"] == len(cases) else "incomplete"
        report["api_key_persisted"] = False
        atomic_write_json(args.out / "report.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["n_complete"] == len(cases) else 1

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required for a non-dry run (the key is read only from the environment)")

    args.out.mkdir(parents=True, exist_ok=True)
    state_dir = args.out / "state/cases"
    enrich_state_dir = args.out / "state/enrichment"
    state_dir.mkdir(parents=True, exist_ok=True)
    enrich_state_dir.mkdir(parents=True, exist_ok=True)
    write_cohort_manifest(cases, args.out / "cohort_manifest.jsonl")
    atomic_write_text(
        args.out / "collision_exposed_rows.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in collision_manifest),
    )
    client = ChatClient(args)

    missing_variants = resolution["remaining_missing_variant_keys"]
    if missing_variants:
        log(f"generating {len(missing_variants)} missing independent source variants")

        def enrich_one(variant_key: str) -> dict[str, Any]:
            path = enrich_state_dir / f"{sha256_text(variant_key)}.json"
            previous = load_case_state(path)
            if (
                previous
                and previous.get("status") == "ok"
                and previous.get("variant_key") == variant_key
                and previous.get("source_variant_sha256") == source_variant_sha256(records[variant_key])
            ):
                return previous
            result = generate_enrichment(variant_key, records[variant_key], client, args)
            atomic_write_json(path, result)
            return result

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(enrich_one, variant_key): variant_key for variant_key in missing_variants
            }
            completed = 0
            for future in concurrent.futures.as_completed(futures):
                variant_key = futures[future]
                try:
                    future.result()
                except Exception as exc:
                    log(f"enrichment worker error {variant_key}: {type(exc).__name__}: {exc}")
                completed += 1
                if completed % 10 == 0 or completed == len(futures):
                    log(f"enrichment progress {completed}/{len(futures)}")

    # Materialize one canonical additions row per record from state, while also
    # retaining any prior successful additions created by an earlier run.
    addition_rows: dict[str, dict[str, Any]] = {}
    _, prior_rows = load_additional_enrichment(additions_path)
    addition_rows.update(prior_rows)
    for path in enrich_state_dir.glob("*.json"):
        row = load_case_state(path)
        if row and row.get("variant_key"):
            addition_rows[str(row["variant_key"])] = row
    atomic_write_text(
        additions_path,
        "".join(
            json.dumps(addition_rows[key], ensure_ascii=False) + "\n" for key in sorted(addition_rows)
        ),
    )
    additional_enrichment, addition_rows = load_additional_enrichment(additions_path)
    enrichment, resolution = resolve_variant_enrichment(
        records, base_enrichment, additional_enrichment, provenance
    )
    still_missing = resolution["remaining_missing_variant_keys"]
    enrichment_summary = {
        "base": base_summary,
        "legacy_id_collision_impact": legacy_impact,
        "collision_exposed_manifest_sha256": collision_manifest_hash,
        "collision_free_historical_preservation": historical_collision_free,
        "variant_resolution": resolution,
    }
    if still_missing:
        atomic_write_json(
            args.out / "report.json",
            {
                "protocol_version": PROTOCOL_VERSION,
                "status": "blocked_on_enrichment",
                "generated_at_utc": utc_now(),
                "cohort": cohort_summary,
                "enrichment": enrichment_summary,
                "api_key_persisted": False,
            },
        )
        raise RuntimeError(
            f"{len(still_missing)} context records still lack successful enrichment; no evaluation arms were run"
        )

    proto_hash = protocol_hash(args)
    log(
        f"running frozen cohort n={len(cases)} arms={list(CORE_ARMS) + (['deletion'] if args.include_deletion else [])} "
        f"workers={args.workers}"
    )
    completed = 0
    errors = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(execute_case, case, enrichment, client, args, state_dir, proto_hash): case["key"]
            for case in cases
        }
        for future in concurrent.futures.as_completed(futures):
            key = futures[future]
            try:
                row = future.result()
                if row.get("status") != "complete":
                    errors += 1
            except Exception as exc:
                errors += 1
                log(f"case worker error {key}: {type(exc).__name__}: {exc}")
            completed += 1
            if completed % 10 == 0 or completed == len(futures):
                log(f"case progress {completed}/{len(futures)} partial_or_error={errors}")

    rows = materialize_per_case(cases, state_dir, args.out / "per_case.jsonl")
    report = build_report(rows, cohort_summary, enrichment_summary, args, proto_hash)
    report["status"] = "complete" if report["n_complete"] == len(cases) else "incomplete"
    report["api_key_persisted"] = False
    atomic_write_json(args.out / "report.json", report)
    log(
        f"done: complete={report['n_complete']}/{len(cases)} "
        f"output={args.out}"
    )
    return 0 if report["n_complete"] == len(cases) else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
