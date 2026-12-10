#!/usr/bin/env python3
"""Deterministic protocol audit for cost, evidence provenance, and privacy proxies.

This script makes no model or network calls. It reconstructs the reader/judge
call count of the completed natural audit from the frozen retrieval contexts,
summarizes how benchmark evidence annotations map to stored chunks, and measures
surface explicitness changes in the collision-safe natural rewrites.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/paper_stats/audit_protocol_supplement.json"

DATASETS = {
    "longmemeval": {
        "label": "LongMemEval-S",
        "perrow": ROOT / "results/longterm/kgrowth_glite_nano_2run/longmemeval_perrow.jsonl",
        "context": ROOT / "results/longterm/_ctx_cache_v2/longmemeval.jsonl",
        "processed": ROOT / "data/longmemeval/processed",
        "evidence_origin": (
            "Benchmark answer_session_ids plus per-turn has_answer flags; "
            "deterministically mapped to session/round chunks."
        ),
    },
    "longmemeval_m": {
        "label": "LongMemEval-M",
        "perrow": ROOT / "results/longterm/kgrowth_glite_nano_2run/longmemeval_m_perrow.jsonl",
        "context": ROOT / "results/longterm/_ctx_cache_v2/longmemeval_m.jsonl",
        "processed": ROOT / "data/longmemeval_m/processed",
        "evidence_origin": (
            "Benchmark answer_session_ids plus per-turn has_answer flags; "
            "deterministically mapped to session/round chunks."
        ),
    },
    "locomo": {
        "label": "LoCoMo",
        "perrow": ROOT / "results/longterm/kgrowth_glite_nano_2run/locomo_perrow.jsonl",
        "context": ROOT / "results/longterm/_ctx_cache_v2/locomo.jsonl",
        "processed": ROOT / "data/locomo/processed",
        "evidence_origin": (
            "Benchmark QA dialogue evidence identifiers; deterministically "
            "matched to stored source_ids."
        ),
    },
}

YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
MONTH_RE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\b",
    re.IGNORECASE,
)
EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d() .-]{7,}\d)(?!\d)")
CAP_TOKEN_RE = re.compile(r"\b[A-Z][a-z]{2,}\b")
CAP_STOP = {
    "User", "Assistant", "The", "This", "That", "These", "Those", "There",
    "Here", "When", "Where", "What", "Why", "How", "And", "But", "For",
    "With", "From", "Into", "During", "After", "Before", "Record",
} | {
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def wilson(successes: int, trials: int, z: float = 1.959963984540054) -> list[float]:
    if trials == 0:
        return [math.nan, math.nan]
    p = successes / trials
    denom = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return [center - half, center + half]


def load_contexts(path: Path) -> dict[str, list[dict[str, Any]]]:
    rows = read_jsonl(path)
    contexts: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        qid = str(row["qid"])
        if qid in contexts:
            raise ValueError(f"Duplicate context qid {qid!r} in {path}")
        contexts[qid] = list(row["entries"])
    return contexts


def pass_call_count(
    label: str,
    confuser: str | None,
    retrieved: list[dict[str, Any]] | None,
    evidence_ids: set[str],
) -> tuple[int, int]:
    """Bound `_rj` calls in one historical audit pass.

    Stable failures have frozen contexts and therefore exact counts. A small
    number of unstable single-pass failures do not; for those, the returned
    lower and upper bounds follow directly from the early-stopping loop.
    """
    if label in {"skip", "retrieval_failure"}:
        return 0, 0
    if label == "capability_failure":
        return 1, 1
    if label == "no_failure":
        return 2, 2

    if retrieved is None:
        raise ValueError("A K-sized placeholder is required for a missing failure context")
    if retrieved and "entry_id" not in retrieved[0]:
        k_value = len(retrieved)
        if label == "single_source_confusion":
            return 3, k_value + 1
        if label == "multi_source_confusion":
            return 5, k_value + 2
        if label == "other_failure":
            return 4, k_value + 2
        raise ValueError(f"Unexpected pass label: {label!r}")

    candidates = [
        str(entry["entry_id"])
        for entry in retrieved
        if str(entry["entry_id"]) not in evidence_ids
    ]
    if label == "single_source_confusion":
        if not confuser or confuser not in candidates:
            raise ValueError(f"Recorded confuser {confuser!r} is not a non-evidence candidate")
        calls = 2 + candidates.index(confuser) + 1
        return calls, calls
    if label in {"multi_source_confusion", "other_failure"}:
        calls = 2 + len(candidates) + 1
        return calls, calls
    raise ValueError(f"Unexpected pass label: {label!r}")


def call_cost_summary() -> dict[str, Any]:
    grand_lower = 0
    grand_upper = 0
    grand_rows = 0
    by_dataset: dict[str, Any] = {}
    for dataset, spec in DATASETS.items():
        rows = read_jsonl(spec["perrow"])
        contexts = load_contexts(spec["context"])
        evidence_map = json.loads((spec["processed"] / "evidence_map.json").read_text())
        lower_by_k: dict[int, int] = defaultdict(int)
        upper_by_k: dict[int, int] = defaultdict(int)
        rows_by_k: Counter[int] = Counter()
        lower_by_final: dict[str, int] = defaultdict(int)
        upper_by_final: dict[str, int] = defaultdict(int)
        rows_by_final: Counter[str] = Counter()
        max_row_calls_upper = 0
        exact_rows = 0

        for row in rows:
            qid = str(row["qid"])
            k_value = int(row["K"])
            needs_context = any(
                row.get(field) in {
                    "single_source_confusion", "multi_source_confusion", "other_failure"
                }
                for field in ("pass_a", "pass_b")
            )
            if needs_context:
                if qid in contexts:
                    retrieved = contexts[qid][:k_value]
                    retrieved_ids = {str(entry["entry_id"]) for entry in retrieved}
                    evidence_ids = {
                        str(entry_id)
                        for entry_id in evidence_map.get(qid, [])
                        if str(entry_id) in retrieved_ids
                    }
                else:
                    retrieved = [{} for _ in range(k_value)]
                    evidence_ids = set()
            else:
                retrieved = []
                evidence_ids = set()
            low_a, high_a = pass_call_count(
                str(row["pass_a"]), row.get("confuser_a"), retrieved, evidence_ids
            )
            low_b, high_b = pass_call_count(
                str(row["pass_b"]), row.get("confuser_b"), retrieved, evidence_ids
            )
            lower = low_a + low_b
            upper = high_a + high_b
            lower_by_k[k_value] += lower
            upper_by_k[k_value] += upper
            rows_by_k[k_value] += 1
            lower_by_final[str(row["final"])] += lower
            upper_by_final[str(row["final"])] += upper
            rows_by_final[str(row["final"])] += 1
            max_row_calls_upper = max(max_row_calls_upper, upper)
            exact_rows += int(lower == upper)

        dataset_lower = sum(lower_by_k.values())
        dataset_upper = sum(upper_by_k.values())
        grand_lower += dataset_lower
        grand_upper += dataset_upper
        grand_rows += len(rows)
        by_dataset[dataset] = {
            "label": spec["label"],
            "audit_rows": len(rows),
            "rows_with_exact_call_count": exact_rows,
            "reader_calls_lower": dataset_lower,
            "reader_calls_upper": dataset_upper,
            "judge_calls_lower": dataset_lower,
            "judge_calls_upper": dataset_upper,
            "reader_plus_judge_calls_lower": 2 * dataset_lower,
            "reader_plus_judge_calls_upper": 2 * dataset_upper,
            "mean_reader_calls_per_row_lower": dataset_lower / len(rows),
            "mean_reader_calls_per_row_upper": dataset_upper / len(rows),
            "max_reader_calls_upper_for_one_row": max_row_calls_upper,
            "by_K": {
                str(k): {
                    "rows": rows_by_k[k],
                    "reader_calls_lower": lower_by_k[k],
                    "reader_calls_upper": upper_by_k[k],
                    "mean_reader_calls_per_row_lower": lower_by_k[k] / rows_by_k[k],
                    "mean_reader_calls_per_row_upper": upper_by_k[k] / rows_by_k[k],
                }
                for k in sorted(rows_by_k)
            },
            "by_final_label": {
                label: {
                    "rows": rows_by_final[label],
                    "reader_calls_lower": lower_by_final[label],
                    "reader_calls_upper": upper_by_final[label],
                    "mean_reader_calls_per_row_lower": (
                        lower_by_final[label] / rows_by_final[label]
                    ),
                    "mean_reader_calls_per_row_upper": (
                        upper_by_final[label] / rows_by_final[label]
                    ),
                }
                for label in sorted(rows_by_final)
            },
            "sources": {
                "perrow": str(spec["perrow"].relative_to(ROOT)),
                "perrow_sha256": sha256(spec["perrow"]),
                "contexts": str(spec["context"].relative_to(ROOT)),
                "contexts_sha256": sha256(spec["context"]),
            },
        }

    return {
        "scope": "Completed natural retrieval-breadth audit; smoke checks excluded.",
        "counting_rule": (
            "Each capability, full-context, or removal test is one reader call and "
            "one judge call. Counts reconstruct early stopping and the recorded "
            "confuser position for each of the two passes."
        ),
        "audit_rows": grand_rows,
        "reader_calls_lower": grand_lower,
        "reader_calls_upper": grand_upper,
        "judge_calls_lower": grand_lower,
        "judge_calls_upper": grand_upper,
        "reader_plus_judge_calls_lower": 2 * grand_lower,
        "reader_plus_judge_calls_upper": 2 * grand_upper,
        "mean_reader_calls_per_row_lower": grand_lower / grand_rows,
        "mean_reader_calls_per_row_upper": grand_upper / grand_rows,
        "latency_seconds": None,
        "monetary_cost": None,
        "missing_cost_note": (
            "Historical runs do not log provider-normalized latency, billed tokens, "
            "or contemporaneous prices, so dollar and latency estimates are not recoverable."
        ),
        "by_dataset": by_dataset,
    }


def evidence_provenance_summary() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for dataset, spec in DATASETS.items():
        processed = spec["processed"]
        stats = json.loads((processed / "store_stats.json").read_text())
        evidence_stats = stats["evidence"]
        mapping = json.loads((processed / "evidence_map.json").read_text())
        nonempty_sizes = [len(ids) for ids in mapping.values() if ids]
        out[dataset] = {
            "label": spec["label"],
            "annotation_origin": spec["evidence_origin"],
            "model_inference_used": False,
            "non_abstention_queries": evidence_stats["non_abstention_queries"],
            "unmapped_non_abstention": evidence_stats["unmapped_non_abstention"],
            "unmapped_fraction": evidence_stats["unmapped_ratio"],
            "mapped_evidence_chunks": {
                "min": min(nonempty_sizes),
                "mean": mean(nonempty_sizes),
                "median": median(nonempty_sizes),
                "max": max(nonempty_sizes),
            },
            "mapping_risk": (
                "Benchmark annotations are deterministically projected to chunk IDs; "
                "incorrect or incomplete benchmark annotations and chunk-boundary "
                "projection can still affect retrieval and capability gates."
            ),
            "sources": {
                "evidence_map": str((processed / "evidence_map.json").relative_to(ROOT)),
                "evidence_map_sha256": sha256(processed / "evidence_map.json"),
                "store_stats": str((processed / "store_stats.json").relative_to(ROOT)),
                "store_stats_sha256": sha256(processed / "store_stats.json"),
            },
        }
    return out


def source_hash(text: str, timestamp: str) -> str:
    payload = json.dumps(
        {"text": text, "timestamp": timestamp},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def new_pattern(original: str, rewritten: str, pattern: re.Pattern[str]) -> bool:
    before = {match.casefold() for match in pattern.findall(original)}
    after = {match.casefold() for match in pattern.findall(rewritten)}
    return bool(after - before)


def capitalized_proxy(text: str) -> set[str]:
    return {token for token in CAP_TOKEN_RE.findall(text) if token not in CAP_STOP}


def privacy_surface_summary() -> dict[str, Any]:
    repair_rows = read_jsonl(
        ROOT / "results/longterm/same_reader_natural_repair/per_case.jsonl"
    )
    frozen_keys = {
        (str(row["ds"]), str(row["qid"]), int(row["K"]))
        for row in repair_rows
        if row["arm"] == "no_edit"
    }
    excluded = {
        (str(row["ds"]), str(row["qid"]), int(row["K"]))
        for row in read_jsonl(ROOT / "results/paper_stats/natural_id_collision_rows.jsonl")
        if row["excluded_by_primary_collision_free_sensitivity"]
    }
    retained = frozen_keys - excluded
    contexts = {
        dataset: load_contexts(spec["context"])
        for dataset, spec in DATASETS.items()
    }
    rewrite_map = {
        str(row["id"]): str(row["rw"])
        for row in read_jsonl(
            ROOT / "results/longterm/same_reader_natural_repair/enrich_map.jsonl"
        )
        if row.get("ok") and isinstance(row.get("rw"), str)
    }

    variants: dict[tuple[str, str, str], tuple[str, str]] = {}
    for dataset, qid, k_value in sorted(retained):
        for entry in contexts[dataset][qid][:k_value]:
            record_id = str(entry["entry_id"])
            original = str(entry.get("text", ""))
            timestamp = str(entry.get("timestamp", ""))
            rewritten = rewrite_map.get(record_id)
            if rewritten is None:
                continue
            key = (dataset, record_id, source_hash(original, timestamp))
            variants[key] = (original, rewritten)

    measures = []
    for original, rewritten in variants.values():
        measures.append(
            {
                "char_ratio": len(rewritten) / max(1, len(original)),
                "new_year": new_pattern(original, rewritten, YEAR_RE),
                "new_month": new_pattern(original, rewritten, MONTH_RE),
                "new_email": new_pattern(original, rewritten, EMAIL_RE),
                "new_phone": new_pattern(original, rewritten, PHONE_RE),
                "new_capitalized_token_proxy": bool(
                    capitalized_proxy(rewritten) - capitalized_proxy(original)
                ),
            }
        )

    def rate(field: str) -> dict[str, Any]:
        successes = sum(bool(row[field]) for row in measures)
        trials = len(measures)
        return {
            "successes": successes,
            "trials": trials,
            "fraction": successes / trials,
            "wilson_95": wilson(successes, trials),
        }

    ratios = sorted(row["char_ratio"] for row in measures)
    return {
        "scope": (
            "Unique exact source variants in the 268-row matched natural sensitivity "
            "cohort, excluding every row exposed to a wrong-source rewrite."
        ),
        "n_exact_source_variants": len(measures),
        "character_length_ratio_rewrite_over_original": {
            "mean": mean(ratios),
            "median": median(ratios),
            "p90": ratios[math.ceil(0.9 * len(ratios)) - 1],
        },
        "new_explicit_year": rate("new_year"),
        "new_explicit_month_name": rate("new_month"),
        "new_email_surface": rate("new_email"),
        "new_phone_like_surface": rate("new_phone"),
        "new_capitalized_token_proxy": rate("new_capitalized_token_proxy"),
        "interpretation": (
            "These lexical proxies measure additional explicit surface forms, not "
            "privacy harm, identity correctness, or attack success. They motivate a "
            "privacy evaluation but cannot establish privacy safety."
        ),
    }


def main() -> None:
    report = {
        "schema_version": "1.0",
        "analysis_note": "Deterministic reconstruction; no model or network calls.",
        "audit_call_cost": call_cost_summary(),
        "evidence_provenance": evidence_provenance_summary(),
        "privacy_surface_proxies": privacy_surface_summary(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)}")
    print(
        "Natural audit reader/judge call bounds:",
        report["audit_call_cost"]["reader_calls_lower"],
        "/",
        report["audit_call_cost"]["reader_calls_upper"],
    )
    print(
        "Privacy proxy variants:",
        report["privacy_surface_proxies"]["n_exact_source_variants"],
    )


if __name__ == "__main__":
    main()
