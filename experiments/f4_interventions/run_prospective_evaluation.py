#!/usr/bin/env python3
"""Run the frozen 876-query, failure-unselected prospective evaluation.

All contexts are materialized and hashed before this script makes a model
call.  Exact source-variant rewrites are generated once and reused.  Every
query receives no edit, selection, enrichment, and CAS under one reader,
judge, selector, prompt set, and two-pass stability rule.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core


CONTEXTS = ROOT / "results/experiments/prospective_contexts/contexts.jsonl"
CONTEXT_REPORT = ROOT / "results/experiments/prospective_contexts/report.json"
CORRECTED_REWRITES = (
    ROOT / "results/experiments/natural_repair_collision_correction/enrich_additions.jsonl"
)
DEFAULT_OUT = ROOT / "results/experiments/prospective_evaluation"
VERSION = "prospective-evaluation-v1"
ARMS = ("no_edit", "selection", "enrich", "cas")


def contexts() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not CONTEXTS.exists() or not CONTEXT_REPORT.exists():
        raise RuntimeError("run materialize_prospective_contexts.py first")
    report = json.loads(CONTEXT_REPORT.read_text(encoding="utf-8"))
    actual = core.sha256_text(CONTEXTS.read_text(encoding="utf-8"))
    if actual != report["contexts_sha256"]:
        raise RuntimeError(f"prospective contexts hash changed: {actual}")
    rows = core.read_jsonl(CONTEXTS)
    if len(rows) != 876:
        raise RuntimeError(f"expected 876 prospective rows, got {len(rows)}")
    for row in rows:
        if core.context_hash(row["context"]) != row["context_hash"]:
            raise RuntimeError(f"context changed for {row['case_id']}")
    return rows, report


def collect_records(cases: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for case in cases:
        for row in case["context"]:
            variant = core.enrichment_variant_key(case["dataset"], row)
            value = {**row, "_dataset": case["dataset"], "_variant_key": variant}
            if variant in records and core.source_variant_sha256(records[variant]) != core.source_variant_sha256(value):
                raise RuntimeError(f"variant collision inside prospective contexts: {variant}")
            records[variant] = value
    return records


def protocol_hash(args: argparse.Namespace, context_hash: str) -> str:
    return core.sha256_text(
        core.canonical_json(
            {
                "version": VERSION,
                "contexts_sha256": context_hash,
                "reader": args.reader_model,
                "judge": args.judge_model,
                "selector": args.selector_model,
                "generator": args.generator_model,
                "reader_system": core.READER_SYS,
                "reader_user": core.READER_USR,
                "judge_prompt": core.JUDGE_PROMPT,
                "selector_system": core.SELECTOR_SYS,
                "selector_template": core.SELECTOR_TEMPLATE,
                "enrich_system": core.ENRICH_SYS,
                "enrich_template": core.ENRICH_TEMPLATE,
                "passes": 2,
                "seed": args.seed,
            }
        )
    )


def state_path(state_dir: Path, case_id: str) -> Path:
    return state_dir / f"{core.sha256_text(case_id)}.json"


def initial_state(case: dict[str, Any], proto_hash: str, order: list[str]) -> dict[str, Any]:
    return {
        "case_id": case["case_id"],
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "dataset": case["dataset"],
        "qid": case["qid"],
        "category": case["category"],
        "question": case["question"],
        "gold": case["gold"],
        "evidence_ids": case["evidence_ids"],
        "all_evidence_retrieved": case["all_evidence_retrieved"],
        "context_ids": case["context_ids"],
        "context_hash": case["context_hash"],
        "arm_order": order,
        "arms": {},
        "status": "pending",
    }


def execute_raw_case(
    case: dict[str, Any], client: core.ChatClient, args: argparse.Namespace,
    state_dir: Path, proto_hash: str,
) -> dict[str, Any]:
    """Run no-edit and selection before any rewrite generation."""
    raw = case["context"]
    path = state_path(state_dir, case["case_id"])
    order = core.stable_arm_order(case["case_id"], ARMS, args.seed)
    state = core.load_case_state(path)
    if state is None:
        state = initial_state(case, proto_hash, order)
        core.atomic_write_json(path, state)
    else:
        for field, expected in {
            "protocol_hash": proto_hash,
            "context_hash": case["context_hash"],
        }.items():
            if state.get(field) != expected:
                raise RuntimeError(f"raw-stage resume mismatch for {case['case_id']} field {field}")
    for arm in [name for name in order if name in {"no_edit", "selection"}]:
        if state["arms"].get(arm, {}).get("status") == "ok":
            continue
        try:
            selector = None
            if arm == "no_edit":
                entries = raw
            else:
                entries, selector = core.run_selector(case["question"], raw, client, args)
            result = core.run_reader_judge_arm(case["question"], case["gold"], entries, client, args)
            result["arm"] = arm
            if selector is not None:
                result["selector"] = selector
            state["arms"][arm] = result
        except Exception as exc:
            state["arms"][arm] = {
                "arm": arm, "status": "error", "correct": None,
                "error": f"{type(exc).__name__}: {str(exc)[:1000]}",
            }
        state["status"] = "partial"
        core.atomic_write_json(path, state)
    return state


def execute_case(
    case: dict[str, Any], enrichment: dict[str, str], client: core.ChatClient,
    args: argparse.Namespace, state_dir: Path, proto_hash: str,
) -> dict[str, Any]:
    raw = case["context"]
    enriched = core.enrich_context(case["dataset"], raw, enrichment)
    path = state_path(state_dir, case["case_id"])
    state = core.load_case_state(path)
    order = core.stable_arm_order(case["case_id"], ARMS, args.seed)
    if state is None:
        state = initial_state(case, proto_hash, order)
        state["enriched_context_hash"] = core.context_hash(enriched)
        core.atomic_write_json(path, state)
    else:
        for field, expected in {
            "protocol_hash": proto_hash,
            "context_hash": case["context_hash"],
        }.items():
            if state.get(field) != expected:
                raise RuntimeError(f"resume mismatch for {case['case_id']} field {field}")
        expected_enriched = core.context_hash(enriched)
        if state.get("enriched_context_hash") is None:
            state["enriched_context_hash"] = expected_enriched
            core.atomic_write_json(path, state)
        elif state["enriched_context_hash"] != expected_enriched:
            raise RuntimeError(f"resume mismatch for {case['case_id']} field enriched_context_hash")
    for arm in order:
        if state["arms"].get(arm, {}).get("status") == "ok":
            continue
        try:
            selector = None
            if arm == "no_edit":
                entries = raw
            elif arm == "selection":
                entries, selector = core.run_selector(case["question"], raw, client, args)
            elif arm == "enrich":
                entries = enriched
            elif arm == "cas":
                entries, selector = core.run_selector(case["question"], enriched, client, args)
            else:
                raise RuntimeError(f"unknown arm {arm}")
            result = core.run_reader_judge_arm(case["question"], case["gold"], entries, client, args)
            result["arm"] = arm
            if selector is not None:
                result["selector"] = selector
            state["arms"][arm] = result
        except Exception as exc:
            state["arms"][arm] = {
                "arm": arm,
                "status": "error",
                "correct": None,
                "error": f"{type(exc).__name__}: {str(exc)[:1000]}",
            }
        state["status"] = (
            "complete"
            if all(state["arms"].get(name, {}).get("status") == "ok" for name in ARMS)
            else "partial"
        )
        core.atomic_write_json(path, state)
    return state


def exact_mcnemar(rows: list[dict[str, Any]], left: str, right: str) -> dict[str, Any]:
    pairs = []
    for row in rows:
        a = row.get("arms", {}).get(left, {})
        b = row.get("arms", {}).get(right, {})
        if a.get("status") == "ok" and b.get("status") == "ok":
            pairs.append((bool(a["correct"]), bool(b["correct"])))
    n10 = sum(a and not b for a, b in pairs)
    n01 = sum((not a) and b for a, b in pairs)
    n = n10 + n01
    p = 1.0 if n == 0 else min(
        1.0, 2 * sum(math.comb(n, k) for k in range(min(n10, n01) + 1)) / (2**n)
    )
    return {"left": left, "right": right, "n": len(pairs), "n10": n10, "n01": n01, "p_exact": p}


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


def bootstrap_macro(rows: list[dict[str, Any]], arm: str, seed: int = 13, draws: int = 2000) -> list[float]:
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cluster[str(row["qid"])].append(row)
    clusters = sorted(by_cluster)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        selected = [row for cluster in sampled for row in by_cluster[str(cluster)]]
        rates = []
        for dataset in sorted({row["dataset"] for row in selected}):
            valid = [
                bool(row["arms"][arm]["correct"])
                for row in selected
                if row["dataset"] == dataset and row.get("arms", {}).get(arm, {}).get("status") == "ok"
            ]
            if valid:
                rates.append(sum(valid) / len(valid))
        if rates:
            values.append(float(np.mean(rates)))
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def usage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    totals: Counter[str] = Counter()
    calls = 0
    exhausted_operations = 0
    exhausted_network_attempts = 0
    for row in rows:
        for arm in row.get("arms", {}).values():
            for value in arm.get("passes", []):
                call = value.get("reader_call", {})
                if call.get("called_at_utc"):
                    calls += 1
                    totals.update({key: int(number) for key, number in (call.get("usage") or {}).items() if isinstance(number, (int, float))})
                elif value.get("status") == "error":
                    match = re.search(r"failed after (\d+) attempts", str(value.get("error", "")))
                    if match:
                        exhausted_operations += 1
                        exhausted_network_attempts += int(match.group(1))
                for attempt in value.get("judge_attempts", []):
                    if attempt.get("called_at_utc"):
                        calls += 1
                        totals.update({key: int(number) for key, number in (attempt.get("usage") or {}).items() if isinstance(number, (int, float))})
            selector = arm.get("selector", {})
            for attempt in selector.get("raw_attempts", []):
                if attempt.get("called_at_utc"):
                    calls += 1
                    totals.update({key: int(number) for key, number in (attempt.get("usage") or {}).items() if isinstance(number, (int, float))})
    return {
        "persisted_successful_calls": calls,
        "token_usage": dict(totals),
        "exhausted_reader_operations": exhausted_operations,
        "failed_network_attempts_from_exhausted_operations": exhausted_network_attempts,
    }


def summarize(rows: list[dict[str, Any]], args: argparse.Namespace, proto_hash: str) -> dict[str, Any]:
    arms = {}
    for arm in ARMS:
        valid = [
            bool(row["arms"][arm]["correct"])
            for row in rows
            if row.get("arms", {}).get(arm, {}).get("status") == "ok"
        ]
        arms[arm] = {
            "n": len(valid),
            "correct": sum(valid),
            "rate": sum(valid) / len(valid),
            "macro_cluster_bootstrap_95": bootstrap_macro(rows, arm),
        }
    per_dataset = {}
    for dataset in sorted({row["dataset"] for row in rows}):
        subset = [row for row in rows if row["dataset"] == dataset]
        per_dataset[dataset] = {}
        for arm in ARMS:
            valid = [
                bool(row["arms"][arm]["correct"])
                for row in subset
                if row.get("arms", {}).get(arm, {}).get("status") == "ok"
            ]
            per_dataset[dataset][arm] = {
                "n": len(valid), "correct": sum(valid), "rate": sum(valid) / len(valid)
            }
    transitions = {}
    for arm in ("selection", "enrich", "cas"):
        matrix = [[0, 0], [0, 0]]
        for row in rows:
            base = row.get("arms", {}).get("no_edit", {})
            method = row.get("arms", {}).get(arm, {})
            if base.get("status") == "ok" and method.get("status") == "ok":
                matrix[int(bool(base["correct"]))][int(bool(method["correct"]))] += 1
        transitions[arm] = matrix
    paired = add_holm_adjustment([
        exact_mcnemar(rows, "selection", "no_edit"),
        exact_mcnemar(rows, "enrich", "no_edit"),
        exact_mcnemar(rows, "cas", "no_edit"),
        exact_mcnemar(rows, "cas", "selection"),
        exact_mcnemar(rows, "cas", "enrich"),
    ])
    return {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "models": {
            "reader": args.reader_model, "judge": args.judge_model,
            "selector": args.selector_model, "generator": args.generator_model,
        },
        "failure_selected": False,
        "n_rows": len(rows),
        "n_complete": sum(row.get("status") == "complete" for row in rows),
        "all_evidence_retrieved": sum(bool(row["all_evidence_retrieved"]) for row in rows),
        "arms": arms,
        "per_dataset": per_dataset,
        "transitions_before_rows_after_columns": transitions,
        "paired": paired,
        "logged_resource_usage": usage(rows),
        "api_key_persisted": False,
    }


def summarize_raw(rows: list[dict[str, Any]], args: argparse.Namespace, proto_hash: str) -> dict[str, Any]:
    raw_arms = ("no_edit", "selection")
    arms = {}
    for arm in raw_arms:
        valid = [
            bool(row["arms"][arm]["correct"])
            for row in rows
            if row.get("arms", {}).get(arm, {}).get("status") == "ok"
        ]
        arms[arm] = {
            "n": len(valid),
            "correct": sum(valid),
            "rate": sum(valid) / len(valid) if valid else None,
            "macro_cluster_bootstrap_95": bootstrap_macro(rows, arm) if valid else None,
        }
    per_dataset = {}
    for dataset in sorted({row["dataset"] for row in rows}):
        subset = [row for row in rows if row["dataset"] == dataset]
        per_dataset[dataset] = {}
        for arm in raw_arms:
            valid = [
                bool(row["arms"][arm]["correct"])
                for row in subset
                if row.get("arms", {}).get(arm, {}).get("status") == "ok"
            ]
            per_dataset[dataset][arm] = {
                "n": len(valid),
                "correct": sum(valid),
                "rate": sum(valid) / len(valid) if valid else None,
            }
    matrix = [[0, 0], [0, 0]]
    for row in rows:
        base = row.get("arms", {}).get("no_edit", {})
        method = row.get("arms", {}).get("selection", {})
        if base.get("status") == "ok" and method.get("status") == "ok":
            matrix[int(bool(base["correct"]))][int(bool(method["correct"]))] += 1
    return {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "models": {
            "reader": args.reader_model,
            "judge": args.judge_model,
            "selector": args.selector_model,
        },
        "failure_selected": False,
        "partial_four_arm_evaluation": True,
        "n_rows": len(rows),
        "n_raw_complete": sum(
            all(row.get("arms", {}).get(arm, {}).get("status") == "ok" for arm in raw_arms)
            for row in rows
        ),
        "all_evidence_retrieved": sum(bool(row["all_evidence_retrieved"]) for row in rows),
        "arms": arms,
        "per_dataset": per_dataset,
        "selection_transition_before_rows_after_columns": matrix,
        "paired": exact_mcnemar(rows, "selection", "no_edit"),
        "logged_resource_usage": usage(rows),
        "api_key_persisted": False,
    }


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--dry-run", action="store_true")
    value.add_argument("--summarize-raw-only", action="store_true")
    value.add_argument("--summarize-only", action="store_true", help="rebuild the full report from persisted state without API calls")
    value.add_argument("--out", type=Path, default=DEFAULT_OUT)
    value.add_argument("--workers", type=int, default=24)
    value.add_argument("--seed", type=int, default=13)
    value.add_argument("--reader-model", default=core.DEFAULT_READER)
    value.add_argument("--judge-model", default=core.DEFAULT_JUDGE)
    value.add_argument("--selector-model", default=core.DEFAULT_SELECTOR)
    value.add_argument("--generator-model", default=core.DEFAULT_GENERATOR)
    value.add_argument("--selector-attempts", type=int, default=3)
    value.add_argument("--judge-attempts", type=int, default=2)
    value.add_argument("--enrich-attempts", type=int, default=3)
    value.add_argument("--network-retries", type=int, default=4)
    value.add_argument("--timeout", type=int, default=120)
    value.add_argument("--base-url", default=core.DEFAULT_BASE_URL)
    value.add_argument("--proxy", default=os.environ.get("https_proxy") or "")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    core.validate_args(args)
    cases, context_report = contexts()
    records = collect_records(cases)
    base, _ = core.load_base_enrichment()
    provenance = core.reconstruct_base_enrichment_provenance()
    correction, _ = core.load_additional_enrichment(CORRECTED_REWRITES)
    own_additions = args.out / "enrich_additions.jsonl"
    own, own_rows = core.load_additional_enrichment(own_additions)
    additional = {**correction, **own}
    enrichment, resolution = core.resolve_variant_enrichment(records, base, additional, provenance)
    proto_hash = protocol_hash(args, context_report["contexts_sha256"])
    audit = {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "contexts_sha256": context_report["contexts_sha256"],
        "cases": len(cases),
        "exact_record_variants": len(records),
        "variant_resolution": resolution,
        "planned_case_calls_without_retries": len(cases) * 18,
        "mode": (
            "dry-run" if args.dry_run
            else "summarize-raw-only" if args.summarize_raw_only
            else "summarize-only" if args.summarize_only
            else "run"
        ),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    audit_path = args.out / "input_audit.json"
    if not (args.summarize_only or args.summarize_raw_only) or not audit_path.exists():
        core.atomic_write_json(audit_path, audit)
    if args.dry_run:
        print(json.dumps(core.compact_long_string_lists(audit), ensure_ascii=False, indent=2))
        return 0
    case_state = args.out / "state/cases"
    case_state.mkdir(parents=True, exist_ok=True)
    if args.summarize_raw_only:
        states = [core.load_case_state(state_path(case_state, case["case_id"])) for case in cases]
        rows = [row for row in states if row is not None]
        report = summarize_raw(rows, args, proto_hash)
        core.atomic_write_json(args.out / "raw_report.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["n_raw_complete"] == len(cases) else 1
    if args.summarize_only:
        states = [core.load_case_state(state_path(case_state, case["case_id"])) for case in cases]
        rows = [row for row in states if row is not None]
        core.atomic_write_text(
            args.out / "per_case.jsonl",
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        )
        report = summarize(rows, args, proto_hash)
        core.atomic_write_json(args.out / "report.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["n_complete"] == len(cases) else 1
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required")
    client = core.ChatClient(args)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(execute_raw_case, case, client, args, case_state, proto_hash)
            for case in cases
        ]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            future.result()
            if index % 25 == 0 or index == len(futures):
                core.log(f"prospective raw-arm progress {index}/{len(futures)}")
    raw_states = [core.load_case_state(state_path(case_state, case["case_id"])) for case in cases]
    raw_rows = [row for row in raw_states if row is not None]
    core.atomic_write_json(args.out / "raw_report.json", summarize_raw(raw_rows, args, proto_hash))
    enrichment_state = args.out / "state/enrichment"
    enrichment_state.mkdir(parents=True, exist_ok=True)
    missing = resolution["remaining_missing_variant_keys"]

    def generate(variant: str) -> dict[str, Any]:
        path = enrichment_state / f"{core.sha256_text(variant)}.json"
        prior = core.load_case_state(path)
        if prior and prior.get("status") == "ok" and prior.get("variant_key") == variant:
            return prior
        value = core.generate_enrichment(variant, records[variant], client, args)
        core.atomic_write_json(path, value)
        return value

    if missing:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(generate, variant) for variant in missing]
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                future.result()
                if index % 100 == 0 or index == len(futures):
                    core.log(f"prospective enrichment progress {index}/{len(futures)}")
    additions = dict(own_rows)
    for path in enrichment_state.glob("*.json"):
        value = core.load_case_state(path)
        if value and value.get("variant_key"):
            additions[str(value["variant_key"])] = value
    core.atomic_write_text(
        own_additions,
        "".join(json.dumps(additions[key], ensure_ascii=False) + "\n" for key in sorted(additions)),
    )
    own, _ = core.load_additional_enrichment(own_additions)
    enrichment, resolution = core.resolve_variant_enrichment(
        records, base, {**correction, **own}, provenance
    )
    if resolution["remaining_missing"]:
        raise RuntimeError(f"{resolution['remaining_missing']} exact variants remain missing")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(execute_case, case, enrichment, client, args, case_state, proto_hash)
            for case in cases
        ]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            future.result()
            if index % 25 == 0 or index == len(futures):
                core.log(f"prospective case progress {index}/{len(futures)}")
    states = [core.load_case_state(state_path(case_state, case["case_id"])) for case in cases]
    rows = [row for row in states if row is not None]
    core.atomic_write_text(
        args.out / "per_case.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
    )
    report = summarize(rows, args, proto_hash)
    core.atomic_write_json(args.out / "report.json", report)
    return 0 if report["n_complete"] == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
