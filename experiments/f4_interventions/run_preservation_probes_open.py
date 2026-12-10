#!/usr/bin/env python3
"""Open-weight (Qwen3-8B reader, Ministral-8B judge) preservation-probe run.

Re-evaluates the frozen 180-case natural preservation cohort (the exact
hash-locked cohort of hosted_core.py) under the local
open-weight stack with the standard seeded two-pass rule, for three arms:

  no_edit  : probe question in the reconstructed diagnosis context
  deletion : the same context minus the diagnosed record
  enrich   : the diagnosed record replaced by its frozen exact-source rewrite

Rewrites are strictly frozen artifacts (base map + collision-corrected map +
the completed hosted preservation run's additions); this script generates no
rewrite and makes no hosted call.  Combined with the local screen chain
(run_screen_chain.py --backend local) it yields a fully single-reader
screen-and-veto pipeline via derive_calibrated_screen.py.

Usage: python3 experiments/f4_interventions/run_preservation_probes_open.py \
    --out results/experiments/preservation_probes_qwen_v1
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core
from experiments import local_two_pass as local

VERSION = "preservation-probes-open-v1"
ARMS = ("no_edit", "deletion", "enrich")
CORRECTED_REWRITES = ROOT / "results/experiments/natural_repair_collision_correction/enrich_additions.jsonl"
HOSTED_PRESERVATION_ADDITIONS = (
    ROOT / "results/experiments/natural_preservation_selection_cas_gemini25flash_v1/enrich_additions.jsonl"
)


def exact_mcnemar(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    n10 = sum(a and not b for a, b in pairs)
    n01 = sum((not a) and b for a, b in pairs)
    n = n10 + n01
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(n10, n01) + 1)) / (2**n))
    return {"n": len(pairs), "n10": n10, "n01": n01, "p_exact": p}


def protocol_hash(cases: list[dict[str, Any]]) -> str:
    return core.sha256_text(
        core.canonical_json(
            {
                "version": VERSION,
                "cohort_ids": sorted(case["key"] for case in cases),
                "reader": local.READER_MODEL,
                "judge": local.JUDGE_MODEL,
                "passes": 2,
                "arms": list(ARMS),
            }
        )
    )


def state_path(state_dir: Path, case_key: str) -> Path:
    return state_dir / f"{core.sha256_text(case_key)}.json"


def run_arm(
    case: dict[str, Any], entries: list[dict[str, Any]], arm: str, client: local.LocalClient,
    judge_attempts: int,
) -> dict[str, Any]:
    passes = []
    for pass_index in (1, 2):
        seed_key = f"{VERSION}|{case['key']}|{arm}"
        passes.append(
            local.reader_judge_pass(
                str(case["question"]), str(case["gold"]), entries, client, pass_index, seed_key,
                judge_attempts=judge_attempts,
            )
        )
    ok = all(value.get("status") == "ok" for value in passes)
    return {
        "arm": arm,
        "status": "ok" if ok else "error",
        "correct": all(bool(value.get("correct")) for value in passes) if ok else None,
        "passes": passes,
    }


def execute_case(
    case: dict[str, Any], enrichment: dict[str, str], client: local.LocalClient,
    args: argparse.Namespace, state_dir: Path, proto_hash: str,
) -> dict[str, Any]:
    raw = case["entries"]
    confuser_variant = None
    for row in raw:
        if core.entry_id(row) == case["confuser_id"]:
            confuser_variant = core.enrichment_variant_key(case["dataset"], row)
    if confuser_variant is None or confuser_variant not in enrichment:
        raise RuntimeError(f"missing frozen rewrite for confuser of {case['key']}")
    contexts = {
        "no_edit": raw,
        "deletion": [row for row in raw if core.entry_id(row) != case["confuser_id"]],
        "enrich": [
            ({**row, "text": enrichment[confuser_variant]} if core.entry_id(row) == case["confuser_id"] else row)
            for row in raw
        ],
    }
    path = state_path(state_dir, case["key"])
    state = core.load_case_state(path)
    if state is None:
        state = {
            "key": case["key"],
            "protocol_version": VERSION,
            "protocol_hash": proto_hash,
            "dataset": case["dataset"],
            "qid": case["qid"],
            "confuser_id": case["confuser_id"],
            "question": case["question"],
            "gold": case["gold"],
            "context_hash": case["context_hash"],
            "arms": {},
            "status": "pending",
        }
        core.atomic_write_json(path, state)
    elif state.get("protocol_hash") != proto_hash:
        raise RuntimeError(f"resume protocol mismatch for {case['key']}")
    for arm in ARMS:
        if state["arms"].get(arm, {}).get("status") == "ok":
            continue
        try:
            state["arms"][arm] = run_arm(case, contexts[arm], arm, client, args.judge_attempts)
        except Exception as exc:
            state["arms"][arm] = {
                "arm": arm, "status": "error", "correct": None,
                "error": f"{type(exc).__name__}: {str(exc)[:800]}",
            }
        state["status"] = (
            "complete"
            if all(state["arms"].get(name, {}).get("status") == "ok" for name in ARMS)
            else "partial"
        )
        core.atomic_write_json(path, state)
    return state


def summarize(rows: list[dict[str, Any]], proto_hash: str) -> dict[str, Any]:
    arms: dict[str, Any] = {}
    for arm in ARMS:
        valid = [
            bool(row["arms"][arm]["correct"])
            for row in rows
            if row.get("arms", {}).get(arm, {}).get("status") == "ok"
        ]
        arms[arm] = {"n": len(valid), "correct": sum(valid), "rate": sum(valid) / len(valid) if valid else None}
    per_dataset: dict[str, Any] = {}
    for dataset in sorted({row["dataset"] for row in rows}):
        subset = [row for row in rows if row["dataset"] == dataset]
        per_dataset[dataset] = {
            arm: {
                "n": sum(1 for row in subset if row.get("arms", {}).get(arm, {}).get("status") == "ok"),
                "correct": sum(
                    1
                    for row in subset
                    if row.get("arms", {}).get(arm, {}).get("status") == "ok" and row["arms"][arm]["correct"]
                ),
            }
            for arm in ARMS
        }
    paired = {}
    for left, right in (("enrich", "deletion"), ("no_edit", "deletion"), ("no_edit", "enrich")):
        pairs = [
            (bool(row["arms"][left]["correct"]), bool(row["arms"][right]["correct"]))
            for row in rows
            if row.get("arms", {}).get(left, {}).get("status") == "ok"
            and row.get("arms", {}).get(right, {}).get("status") == "ok"
        ]
        paired[f"{left}_vs_{right}"] = exact_mcnemar(pairs)
    return {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "models": {"reader": local.READER_MODEL, "judge": local.JUDGE_MODEL},
        "n_rows": len(rows),
        "n_complete": sum(row.get("status") == "complete" for row in rows),
        "arms": arms,
        "per_dataset": per_dataset,
        "paired": paired,
        "api_key_persisted": False,
    }


def main(argv: list[str] | None = None) -> int:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--out", type=Path, required=True)
    value.add_argument("--workers", type=int, default=16)
    value.add_argument("--judge-attempts", type=int, default=2)
    value.add_argument("--dry-run", action="store_true")
    value.add_argument("--summarize-only", action="store_true")
    args = value.parse_args(argv)

    cases, cohort_summary = core.build_frozen_cohort()
    records = core.collect_context_records(cases)
    base, _ = core.load_base_enrichment()
    provenance = core.reconstruct_base_enrichment_provenance()
    corrected, _ = core.load_additional_enrichment(CORRECTED_REWRITES)
    hosted_own, _ = core.load_additional_enrichment(HOSTED_PRESERVATION_ADDITIONS)
    enrichment, resolution = core.resolve_variant_enrichment(
        records, base, {**corrected, **hosted_own}, provenance
    )
    confuser_missing = []
    for case in cases:
        for row in case["entries"]:
            if core.entry_id(row) == case["confuser_id"]:
                variant = core.enrichment_variant_key(case["dataset"], row)
                if variant not in enrichment:
                    confuser_missing.append(case["key"])
    proto_hash = protocol_hash(cases)
    audit = {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "cohort": cohort_summary,
        "variant_resolution": {k: v for k, v in resolution.items() if not k.endswith("_keys")},
        "confuser_rewrites_missing": confuser_missing,
        "planned_reader_judge_pairs": len(cases) * len(ARMS) * 2,
        "mode": "dry-run" if args.dry_run else "summarize-only" if args.summarize_only else "run",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    core.atomic_write_json(args.out / "input_audit.json", audit)
    if confuser_missing:
        raise RuntimeError(f"{len(confuser_missing)} confuser rewrites missing; cannot run frozen-artifact arms")
    if args.dry_run:
        print(json.dumps(core.compact_long_string_lists(audit), indent=2))
        return 0
    state_dir = args.out / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        client = local.LocalClient(timeout=900, retries=4)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(execute_case, case, enrichment, client, args, state_dir, proto_hash)
                for case in cases
            ]
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                future.result()
                if index % 20 == 0 or index == len(futures):
                    core.log(f"preservation probes [open] progress {index}/{len(futures)}")
    states = [core.load_case_state(state_path(state_dir, case["key"])) for case in cases]
    rows = [row for row in states if row is not None]
    core.atomic_write_text(
        args.out / "per_case.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
    )
    report = summarize(rows, proto_hash)
    core.atomic_write_json(args.out / "report.json", report)
    print(json.dumps(report, indent=1))
    return 0 if report["n_complete"] == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
