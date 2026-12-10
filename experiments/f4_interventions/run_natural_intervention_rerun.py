#!/usr/bin/env python3
"""Run the frozen, collision-safe 299-row natural intervention rerun.

The cohort is the immutable historical_full_rerun manifest produced by
freeze_clean_evidence_chain.py.  Every row is evaluated afresh under one
reader, judge, selector, prompt set, and two-pass rule.  Rewrites are resolved
by dataset, record ID, and exact source hash.  The legacy ID-only map is reused
only when its recorded source hash matches; corrected variants come from the
collision-correction run.

The script is resumable at the arm level and never writes the API key.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core


MANIFEST = ROOT / "data_frozen/evidence_chain/historical_full_rerun.jsonl"
PROTOCOL = ROOT / "data_frozen/evidence_chain/protocol.json"
CORRECTED_REWRITES = (
    ROOT / "results/experiments/natural_repair_collision_correction/enrich_additions.jsonl"
)
DEFAULT_OUT = ROOT / "results/experiments/historical_full_rerun"
VERSION = "historical-full-rerun-v1"
BASE_ARMS = ("no_edit", "selection", "enrich", "cas")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return core.read_jsonl(path)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    core.atomic_write_text(
        path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    )


def manifest_rows() -> list[dict[str, Any]]:
    rows = read_jsonl(MANIFEST)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    expected = protocol["manifest_sha256"]["historical_full_rerun"]
    actual = core.sha256_text(MANIFEST.read_text(encoding="utf-8"))
    if actual != expected:
        raise RuntimeError(f"historical manifest hash changed: {actual} != {expected}")
    if len(rows) != 299 or len({row["case_id"] for row in rows}) != 299:
        raise RuntimeError("historical manifest must contain 299 unique cases")
    return rows


def source_rows() -> dict[tuple[str, str, int], dict[str, Any]]:
    lookup: dict[tuple[str, str, int], dict[str, Any]] = {}
    for spec in core.DATASETS:
        for row in read_jsonl(spec["perrow"]):
            lookup[(spec["key"], str(row.get("qid", "")), int(row.get("K", -1)))] = row
    return lookup


def build_cases() -> list[dict[str, Any]]:
    frozen = {row["case_id"]: row for row in manifest_rows()}
    diagnosis = source_rows()
    cases: list[dict[str, Any]] = []
    for job in core.build_historical_repair_jobs():
        if job["key"] not in frozen:
            raise RuntimeError(f"job absent from frozen manifest: {job['key']}")
        manifest = frozen[job["key"]]
        if job["context_hash"] != manifest["context_hash"]:
            raise RuntimeError(f"context hash mismatch for {job['key']}")
        row = diagnosis[(job["dataset"], job["qid"], int(job["K"]))]
        confusers: list[str] = []
        for name in ("confuser_a", "confuser_b"):
            value = str(row.get(name) or "")
            if value and value not in confusers:
                confusers.append(value)
        if job["subtype"] == "single_source":
            if not confusers:
                raise RuntimeError(f"singleton case has no confuser: {job['key']}")
            if not set(confusers).issubset(set(job["context_ids"])):
                raise RuntimeError(f"confuser is absent from context: {job['key']}")
        else:
            confusers = []
        cases.append({**job, "confuser_ids": confusers})
    cases.sort(key=lambda row: row["key"])
    if len(cases) != 299:
        raise RuntimeError(f"expected 299 cases, got {len(cases)}")
    return cases


def protocol_hash(args: argparse.Namespace) -> str:
    value = {
        "version": VERSION,
        "frozen_manifest_sha256": core.sha256_text(MANIFEST.read_text(encoding="utf-8")),
        "reader": args.reader_model,
        "judge": args.judge_model,
        "selector": args.selector_model,
        "reader_system": core.READER_SYS,
        "reader_user": core.READER_USR,
        "judge_prompt": core.JUDGE_PROMPT,
        "selector_system": core.SELECTOR_SYS,
        "selector_template": core.SELECTOR_TEMPLATE,
        "passes": 2,
        "seed": args.seed,
    }
    return core.sha256_text(core.canonical_json(value))


def state_path(state_dir: Path, key: str) -> Path:
    return state_dir / f"{core.sha256_text(key)}.json"


def case_arms(case: dict[str, Any]) -> list[str]:
    return list(BASE_ARMS) + [
        f"delete_{index + 1}" for index in range(len(case["confuser_ids"]))
    ]


def execute_case(
    case: dict[str, Any],
    enrichment: dict[str, str],
    client: core.ChatClient,
    args: argparse.Namespace,
    state_dir: Path,
    proto_hash: str,
) -> dict[str, Any]:
    raw = case["entries"]
    enriched = core.enrich_context(case["dataset"], raw, enrichment)
    arms = case_arms(case)
    order = core.stable_arm_order(case["key"], arms, args.seed)
    path = state_path(state_dir, case["key"])
    state = core.load_case_state(path)
    if state is None:
        state = {
            "key": case["key"],
            "protocol_version": VERSION,
            "protocol_hash": proto_hash,
            "dataset": case["dataset"],
            "dataset_name": case["dataset_name"],
            "qid": case["qid"],
            "K": case["K"],
            "subtype": case["subtype"],
            "question": case["question"],
            "gold": case["gold"],
            "evidence_ids": sorted(case["evidence_ids"]),
            "confuser_ids": case["confuser_ids"],
            "context_ids": case["context_ids"],
            "context_hash": case["context_hash"],
            "enriched_context_hash": core.context_hash(enriched),
            "arm_order": order,
            "arms": {},
            "status": "pending",
            "created_at_utc": core.utc_now(),
        }
        core.atomic_write_json(path, state)
    else:
        expected = {
            "protocol_hash": proto_hash,
            "context_hash": case["context_hash"],
            "enriched_context_hash": core.context_hash(enriched),
        }
        for field, value in expected.items():
            if state.get(field) != value:
                raise RuntimeError(f"resume mismatch for {case['key']} field {field}")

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
                entries, selector = core.run_selector(
                    case["question"], enriched, client, args
                )
            elif arm.startswith("delete_"):
                index = int(arm.split("_")[1]) - 1
                remove = case["confuser_ids"][index]
                entries = [row for row in raw if core.entry_id(row) != remove]
            else:
                raise RuntimeError(f"unknown arm {arm}")
            result = core.run_reader_judge_arm(
                case["question"], case["gold"], entries, client, args
            )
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
            if all(state["arms"].get(name, {}).get("status") == "ok" for name in arms)
            else "partial"
        )
        state["updated_at_utc"] = core.utc_now()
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


def summarize(rows: list[dict[str, Any]], args: argparse.Namespace, proto_hash: str) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for arm in (*BASE_ARMS, "delete_1", "delete_2"):
        values = [row.get("arms", {}).get(arm) for row in rows]
        valid = [x for x in values if isinstance(x, dict) and x.get("status") == "ok"]
        if not valid:
            continue
        correct = sum(bool(x["correct"]) for x in valid)
        summaries[arm] = {"n": len(valid), "correct": correct, "rate": correct / len(valid)}
    transitions: dict[str, Any] = {}
    for arm in ("selection", "enrich", "cas", "delete_1"):
        matrix = [[0, 0], [0, 0]]
        n = 0
        for row in rows:
            base = row.get("arms", {}).get("no_edit", {})
            method = row.get("arms", {}).get(arm, {})
            if base.get("status") == "ok" and method.get("status") == "ok":
                matrix[int(bool(base["correct"]))][int(bool(method["correct"]))] += 1
                n += 1
        transitions[arm] = {"n": n, "matrix_before_rows_after_columns": matrix}
    per_dataset: dict[str, Any] = {}
    for dataset in sorted({row["dataset"] for row in rows}):
        subset = [row for row in rows if row["dataset"] == dataset]
        per_dataset[dataset] = {
            arm: {
                "n": len(values),
                "correct": sum(values),
                "rate": sum(values) / len(values),
            }
            for arm in BASE_ARMS
            if (values := [
                bool(row["arms"][arm]["correct"])
                for row in subset
                if row.get("arms", {}).get(arm, {}).get("status") == "ok"
            ])
        }
    return {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "models": {
            "reader": args.reader_model,
            "judge": args.judge_model,
            "selector": args.selector_model,
        },
        "n_rows": len(rows),
        "n_complete": sum(row.get("status") == "complete" for row in rows),
        "subtypes": dict(Counter(row["subtype"] for row in rows)),
        "arms": summaries,
        "transitions": transitions,
        "paired": [
            exact_mcnemar(rows, "selection", "no_edit"),
            exact_mcnemar(rows, "enrich", "no_edit"),
            exact_mcnemar(rows, "cas", "no_edit"),
            exact_mcnemar(rows, "cas", "selection"),
            exact_mcnemar(rows, "cas", "enrich"),
        ],
        "per_dataset": per_dataset,
        "api_key_persisted": False,
    }


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--dry-run", action="store_true")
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
    cases = build_cases()
    records = core.collect_context_records(cases)
    base, _ = core.load_base_enrichment()
    provenance = core.reconstruct_base_enrichment_provenance()
    additional, _ = core.load_additional_enrichment(CORRECTED_REWRITES)
    enrichment, resolution = core.resolve_variant_enrichment(
        records, base, additional, provenance
    )
    dry = {
        "protocol_version": VERSION,
        "cases": len(cases),
        "subtypes": dict(Counter(row["subtype"] for row in cases)),
        "variant_resolution": resolution,
        "planned_arms": dict(Counter(len(case_arms(row)) for row in cases)),
        "mode": "dry-run" if args.dry_run else "run",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    core.atomic_write_json(args.out / "input_audit.json", dry)
    if args.dry_run:
        print(json.dumps(core.compact_long_string_lists(dry), ensure_ascii=False, indent=2))
        return 0
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required")
    if resolution["remaining_missing"]:
        raise RuntimeError(f"{resolution['remaining_missing']} exact rewrite variants are missing")
    state_dir = args.out / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    client = core.ChatClient(args)
    proto_hash = protocol_hash(args)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(execute_case, row, enrichment, client, args, state_dir, proto_hash)
            for row in cases
        ]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            future.result()
            if index % 20 == 0 or index == len(futures):
                core.log(f"full rerun progress {index}/{len(futures)}")
    rows = [core.load_case_state(state_path(state_dir, row["key"])) for row in cases]
    materialized = [row for row in rows if row is not None]
    write_jsonl(args.out / "per_case.jsonl", materialized)
    report = summarize(materialized, args, proto_hash)
    core.atomic_write_json(args.out / "report.json", report)
    return 0 if report["n_complete"] == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
