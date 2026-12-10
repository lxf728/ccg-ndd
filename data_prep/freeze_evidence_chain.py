#!/usr/bin/env python3
"""Freeze the three experiments needed for a clean natural evidence chain.

This script makes no model or network calls. It writes immutable manifests for:

1. a collision-safe full rerun of all 299 historical natural intervention rows;
2. an unfiltered prospective evaluation on the untouched benchmark test splits;
3. a fixed-budget semantic-competition control with evidence positions held fixed.

The manifests contain source hashes and declared endpoints. Running the eventual
experiments must not change the cohorts, arms, prompts, thresholds, or contrasts.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core


OUT = ROOT / "runs/clean_evidence_chain"
VERSION = "clean-evidence-chain-freeze-v1"
SEED = 13

DATASET_SPECS = (
    {
        "dataset": "longmemeval",
        "name": "LongMemEval-S",
        "processed": ROOT / "data/longmemeval/processed",
        "test_split": ROOT / "data/splits/longmemeval_test.json",
        "perrow": ROOT / "results/longterm/kgrowth_glite_nano_2run/longmemeval_perrow.jsonl",
        "context": ROOT / "results/longterm/_ctx_cache_v2/longmemeval.jsonl",
    },
    {
        "dataset": "longmemeval_m",
        "name": "LongMemEval-M",
        "processed": ROOT / "data/longmemeval_m/processed",
        "test_split": ROOT / "data/splits/longmemeval_m_test.json",
        "perrow": ROOT / "results/longterm/kgrowth_glite_nano_2run/longmemeval_m_perrow.jsonl",
        "context": ROOT / "results/longterm/_ctx_cache_v2/longmemeval_m.jsonl",
    },
    {
        "dataset": "locomo",
        "name": "LoCoMo",
        "processed": ROOT / "data/locomo/processed",
        "test_split": ROOT / "data/splits/locomo_future.json",
        "perrow": ROOT / "results/longterm/kgrowth_glite_nano_2run/locomo_perrow.jsonl",
        "context": ROOT / "results/longterm/_ctx_cache_v2/locomo.jsonl",
    },
)

FULL_RERUN_ARMS = ("no_edit", "selection", "enrich", "cas")
PROSPECTIVE_ARMS = ("no_edit", "selection", "enrich", "cas")
SEMANTIC_COUNTS = (0, 1, 2, 4, 8)
CONTROL_PERMUTATIONS = 4
CAPABILITY_OK_FINALS = {"no_failure", "confusion"}


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_key(*parts: Any) -> str:
    return sha256_text("\x1f".join(str(part) for part in parts))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RuntimeError(f"expected JSON object at {path}:{line_number}")
            rows.append(value)
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def source_descriptor(dataset: str, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "entry_id": core.entry_id(row),
        "variant_key": core.enrichment_variant_key(dataset, row),
        "source_variant_sha256": core.source_variant_sha256(row),
        "word_count": len(str(row.get("text", "")).split()),
    }


def natural_source_rows() -> dict[tuple[str, str, int], dict[str, Any]]:
    lookup: dict[tuple[str, str, int], dict[str, Any]] = {}
    for spec in DATASET_SPECS:
        for row in read_jsonl(spec["perrow"]):
            key = (spec["dataset"], str(row.get("qid", "")), int(row.get("K", -1)))
            lookup[key] = row
    return lookup


def build_full_rerun() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    jobs = core.build_historical_repair_jobs()
    source_rows = natural_source_rows()
    rows: list[dict[str, Any]] = []
    for job in jobs:
        key = (job["dataset"], job["qid"], int(job["K"]))
        if key not in source_rows:
            raise RuntimeError(f"missing diagnosis source row for {key}")
        source = source_rows[key]
        subtype = str(job["subtype"])
        confuser_ids = sorted(
            {
                str(value)
                for value in (source.get("confuser_a"), source.get("confuser_b"))
                if value
            }
        )
        arms = list(FULL_RERUN_ARMS)
        if subtype == "single_source":
            if not confuser_ids:
                raise RuntimeError(f"single-source row has no diagnosed confuser: {key}")
            if not set(confuser_ids).issubset(set(job["context_ids"])):
                raise RuntimeError(f"diagnosed confuser absent from frozen context: {key}")
            # The two discovery passes occasionally identify different singleton
            # removals. Freeze both instead of silently choosing one.
            arms.extend(f"delete_conf_{index + 1}" for index in range(len(confuser_ids)))
        rows.append(
            {
                "case_id": job["key"],
                "dataset": job["dataset"],
                "qid": job["qid"],
                "K": job["K"],
                "subtype": subtype,
                "context_hash": job["context_hash"],
                "question_sha256": sha256_text(job["question"]),
                "gold_sha256": sha256_text(job["gold"]),
                "evidence_ids": sorted(job["evidence_ids"]),
                "confuser_ids": confuser_ids,
                "records": [source_descriptor(job["dataset"], row) for row in job["entries"]],
                "arms": arms,
                "reader_judge_passes": 2,
            }
        )
    rows.sort(key=lambda row: row["case_id"])
    subtype_counts = Counter(row["subtype"] for row in rows)
    if len(rows) != 299:
        raise RuntimeError(f"full rerun must contain 299 rows, got {len(rows)}")
    api_calls_without_generation = sum(
        4 + 5 + 4 + 5 + 4 * sum(arm.startswith("delete_conf_") for arm in row["arms"])
        for row in rows
    )
    summary = {
        "rows": len(rows),
        "subtypes": dict(sorted(subtype_counts.items())),
        "arms": list(FULL_RERUN_ARMS)
        + ["each singleton deletion diagnosed in either discovery pass"],
        "reader_judge_passes": 2,
        "planned_api_calls_without_missing_rewrite_generation": api_calls_without_generation,
        "primary_endpoints": [
            "overall target accuracy by arm on all 299 frozen rows",
            "paired rescue and break counts relative to no_edit",
            "CAS versus selection and CAS versus enrichment by exact McNemar test",
        ],
        "integrity_rule": (
            "Every rewrite is keyed by dataset, entry_id, and SHA-256 of source text and timestamp. "
            "No post hoc row exclusion is permitted."
        ),
    }
    return rows, summary


def split_ids(spec: dict[str, Any]) -> list[str]:
    value = read_json(spec["test_split"])
    if spec["dataset"] == "locomo":
        if not isinstance(value, dict) or not isinstance(value.get("future_test"), list):
            raise RuntimeError("LoCoMo future split is malformed")
        return [str(item) for item in value["future_test"]]
    if not isinstance(value, list):
        raise RuntimeError(f"test split is malformed: {spec['test_split']}")
    result = []
    for item in value:
        result.append(str(item["question_id"] if isinstance(item, dict) else item))
    return result


def build_prospective() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    distribution: Counter[str] = Counter()
    excluded: Counter[str] = Counter()
    for spec in DATASET_SPECS:
        queries = {
            str(row["question_id"]): row for row in read_json(spec["processed"] / "queries.json")
        }
        evidence = read_json(spec["processed"] / "evidence_map.json")
        for qid in split_ids(spec):
            query = queries.get(qid)
            if query is None:
                excluded[f"{spec['dataset']}:missing_query"] += 1
                continue
            if bool(query.get("is_abstention")):
                excluded[f"{spec['dataset']}:abstention"] += 1
                continue
            evidence_ids = sorted(str(item) for item in evidence.get(qid, []))
            if not evidence_ids:
                excluded[f"{spec['dataset']}:no_mapped_evidence"] += 1
                continue
            question = str(query.get("question") or query.get("question_text") or "")
            gold = str(query.get("answer") or query.get("gold") or "")
            if not question or not gold:
                excluded[f"{spec['dataset']}:empty_question_or_gold"] += 1
                continue
            rows.append(
                {
                    "case_id": f"{spec['dataset']}|{qid}",
                    "dataset": spec["dataset"],
                    "qid": qid,
                    "haystack_id": str(query.get("haystack_id", qid)),
                    "category": str(query.get("category", "")),
                    "question_sha256": sha256_text(question),
                    "gold_sha256": sha256_text(gold),
                    "evidence_ids": evidence_ids,
                    "retrieval_K": 50,
                    "arms": list(PROSPECTIVE_ARMS),
                    "reader_judge_passes": 2,
                }
            )
            distribution[spec["dataset"]] += 1
    rows.sort(key=lambda row: row["case_id"])
    api_calls_without_generation = len(rows) * (4 + 5 + 4 + 5)
    summary = {
        "eligible_queries": len(rows),
        "distribution": dict(sorted(distribution.items())),
        "excluded": dict(sorted(excluded.items())),
        "retrieval_K": 50,
        "failure_selection": False,
        "development_on_test_outputs": False,
        "arms": list(PROSPECTIVE_ARMS),
        "reader_judge_passes": 2,
        "planned_api_calls_without_retrieval_or_missing_rewrite_generation": api_calls_without_generation,
        "primary_endpoint": "overall stable target accuracy on every eligible frozen test query",
        "declared_pairwise_contrasts": [
            "selection versus no_edit",
            "enrich versus no_edit",
            "CAS versus selection",
            "CAS versus enrichment",
        ],
        "reporting": [
            "2x2 transition table against no_edit for every arm",
            "query-cluster bootstrap confidence intervals",
            "dataset-specific rates and a macro-average",
            "all parse failures and missing retrieval/evidence mappings",
        ],
        "decision_rule": "No arm, prompt, threshold, or exclusion rule may change after outputs are read.",
    }
    return rows, summary


def load_context_cache(path: Path) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for row in read_jsonl(path):
        qid = str(row.get("qid", ""))
        entries = row.get("entries")
        if qid and isinstance(entries, list):
            result[qid] = [dict(item) for item in entries]
    return result


def build_control_candidates() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    exclusions: Counter[str] = Counter()
    for spec in DATASET_SPECS:
        by_query: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
        for row in read_jsonl(spec["perrow"]):
            by_query[str(row.get("qid", ""))][int(row.get("K", -1))] = row
        contexts = load_context_cache(spec["context"])
        evidence_map = read_json(spec["processed"] / "evidence_map.json")
        for qid, by_k in by_query.items():
            if 5 not in by_k or 50 not in by_k:
                exclusions[f"{spec['dataset']}:missing_K"] += 1
                continue
            if (
                str(by_k[5].get("final")) not in CAPABILITY_OK_FINALS
                or str(by_k[50].get("final")) not in CAPABILITY_OK_FINALS
            ):
                exclusions[f"{spec['dataset']}:not_capability_ok"] += 1
                continue
            entries = contexts.get(qid)
            if entries is None or len(entries) < 50:
                exclusions[f"{spec['dataset']}:missing_top50_context"] += 1
                continue
            evidence_ids = {str(item) for item in evidence_map.get(qid, [])}
            top5_ids = {core.entry_id(item) for item in entries[:5]}
            if not evidence_ids or not evidence_ids.issubset(top5_ids):
                exclusions[f"{spec['dataset']}:evidence_not_in_top5"] += 1
                continue
            evidence_rows = [row for row in entries[:5] if core.entry_id(row) in evidence_ids]
            additions = [
                row for row in entries[5:50] if core.entry_id(row) not in evidence_ids
            ][:8]
            if len(additions) < 8:
                exclusions[f"{spec['dataset']}:fewer_than_8_additions"] += 1
                continue
            candidates.append(
                {
                    "case_id": f"{spec['dataset']}|{qid}",
                    "dataset": spec["dataset"],
                    "qid": qid,
                    "evidence": [source_descriptor(spec["dataset"], row) for row in evidence_rows],
                    "candidate_additions": [
                        source_descriptor(spec["dataset"], row) for row in additions
                    ],
                }
            )
    candidates.sort(key=lambda row: stable_key(VERSION, "control-case", row["case_id"]))
    selected = sorted(candidates[:200], key=lambda row: row["case_id"])
    rows: list[dict[str, Any]] = []
    for case in selected:
        for permutation in range(CONTROL_PERMUTATIONS):
            candidate_order = sorted(
                case["candidate_additions"],
                key=lambda row: stable_key(
                    VERSION, case["case_id"], permutation, "candidate", row["entry_id"]
                ),
            )
            combined = [
                {"slot_type": "evidence", **row} for row in case["evidence"]
            ] + [
                {"slot_type": "candidate", **row} for row in candidate_order
            ]
            slot_plan = sorted(
                combined,
                key=lambda row: stable_key(
                    VERSION,
                    case["case_id"],
                    permutation,
                    "position",
                    row["slot_type"],
                    row["entry_id"],
                ),
            )
            rows.append(
                {
                    "trial_block_id": f"{case['case_id']}|perm={permutation}",
                    "case_id": case["case_id"],
                    "dataset": case["dataset"],
                    "qid": case["qid"],
                    "permutation": permutation,
                    "slot_plan": slot_plan,
                    "semantic_counts": list(SEMANTIC_COUNTS),
                    "neutral_rule": (
                        "For each inactive candidate slot, use a content-free placeholder with exactly "
                        "the source record's whitespace-token count. Keep every slot and every evidence "
                        "position unchanged across semantic-count arms."
                    ),
                    "reader_judge_passes": 2,
                }
            )
    summary = {
        "eligible_before_cap": len(candidates),
        "selected_queries": len(selected),
        "trial_blocks": len(rows),
        "permutations_per_query": CONTROL_PERMUTATIONS,
        "semantic_counts": list(SEMANTIC_COUNTS),
        "constant_within_block": [
            "number of context slots",
            "whitespace-token budget per candidate slot",
            "absolute evidence positions",
            "reader, judge, prompt, and decoding settings",
        ],
        "varied_within_block": "number of real retrieved non-evidence records replacing neutral slots",
        "planned_api_calls": len(rows) * len(SEMANTIC_COUNTS) * 4,
        "primary_model": (
            "query-clustered logistic regression of correctness on semantic-count, with permutation "
            "fixed effects and dataset interaction"
        ),
        "declared_limitation": (
            "Content-free placeholders are an artificial control. The experiment isolates content from "
            "length and position under this replacement design, not natural incremental retrieval."
        ),
        "exclusions": dict(sorted(exclusions.items())),
    }
    return rows, summary


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    full_rows, full_summary = build_full_rerun()
    prospective_rows, prospective_summary = build_prospective()
    control_rows, control_summary = build_control_candidates()

    files = {
        "historical_full_rerun": OUT / "historical_full_rerun.jsonl",
        "prospective_test": OUT / "prospective_test.jsonl",
        "fixed_budget_controls": OUT / "fixed_budget_controls.jsonl",
    }
    write_jsonl(files["historical_full_rerun"], full_rows)
    write_jsonl(files["prospective_test"], prospective_rows)
    write_jsonl(files["fixed_budget_controls"], control_rows)

    input_files = [
        *(spec["test_split"] for spec in DATASET_SPECS),
        *(spec["perrow"] for spec in DATASET_SPECS),
        *(spec["context"] for spec in DATASET_SPECS),
        *(spec["processed"] / "evidence_map.json" for spec in DATASET_SPECS),
        core.NATURAL_REPAIR_OUT / "per_case.jsonl",
    ]
    report = {
        "protocol_version": VERSION,
        "created_without_model_or_network_calls": True,
        "seed": SEED,
        "historical_full_rerun": full_summary,
        "prospective_test": prospective_summary,
        "fixed_budget_controls": control_summary,
        "input_sha256": {
            str(path.relative_to(ROOT)): sha256_file(path) for path in input_files
        },
        "manifest_sha256": {
            name: sha256_file(path) for name, path in files.items()
        },
        "status": "frozen_unrun",
    }
    report["protocol_sha256"] = sha256_text(canonical_json(report))
    write_json(OUT / "protocol.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
