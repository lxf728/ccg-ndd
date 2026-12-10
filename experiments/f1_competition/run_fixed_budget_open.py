#!/usr/bin/env python3
"""Open-weight two-pass replication of the fixed-budget control.

Reruns the identical frozen 384-block fixed-budget manifest (same slot plans,
permutations, placeholder rendering, and the certified non-competing donor arm
of run_fixed_budget_hosted.py) with the local open-weight stack: Qwen3-8B
reader (seeded sampled decoding, two passes per condition; see
local_two_pass.py) and Ministral-8B-Instruct-2410 judge (greedy).  Every
context is verified to render token-identically to the hosted runs before any
model call, so this is an endpoint-independent replication of both the
semantic-count curve and the competitor-type contrast, with Wilson intervals
and the same GEE analyses.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import local_two_pass as lt
from experiments import hosted_core as core
from experiments.f1_competition import run_fixed_budget_controls as base
from experiments.f1_competition import run_fixed_budget_hosted as v2

VERSION = "fixed-budget-open-v1"
DEFAULT_OUT = ROOT / "results/experiments/fixed_budget_qwen"


def protocol_hash() -> str:
    return core.sha256_text(
        core.canonical_json(
            {
                "version": VERSION,
                "manifest_sha256": core.sha256_text(base.MANIFEST.read_text(encoding="utf-8")),
                "conditions": v2.CONDITIONS,
                "reader": lt.READER_MODEL,
                "judge": lt.JUDGE_MODEL,
                "reader_sampling": {
                    "temperature": lt.READER_TEMPERATURE,
                    "top_p": lt.READER_TOP_P,
                    "seed_rule": "crc32(trial_block_id|condition|pass)",
                },
                "reader_system": core.READER_SYS,
                "reader_user": core.READER_USR,
                "judge_prompt": core.JUDGE_PROMPT,
                "passes": 2,
            }
        )
    )


def execute_block(block, queries, records, pools, client, state_dir, proto_hash):
    query = queries[(block["dataset"], block["qid"])]
    question = str(query["question"])
    gold = str(query["gold"])
    path = state_dir / f"{core.sha256_text(block['trial_block_id'])}.json"
    state = core.load_case_state(path)
    if state is None:
        state = {
            "trial_block_id": block["trial_block_id"],
            "case_id": block["case_id"],
            "dataset": block["dataset"],
            "qid": block["qid"],
            "permutation": block["permutation"],
            "protocol_version": VERSION,
            "protocol_hash": proto_hash,
            "question": question,
            "gold": gold,
            "conditions": {},
            "status": "pending",
        }
        core.atomic_write_json(path, state)
    elif state.get("protocol_hash") != proto_hash:
        raise RuntimeError(f"resume protocol mismatch: {block['trial_block_id']}")
    for name in v2.CONDITIONS:
        if state["conditions"].get(name, {}).get("status") == "ok":
            continue
        entries, donor_log = v2.build_entries(name, block, records, pools, question, gold)
        seed_key = f"{block['trial_block_id']}|{name}"
        passes = [
            lt.reader_judge_pass(question, gold, entries, client, p, seed_key) for p in (1, 2)
        ]
        ok = all(row["status"] == "ok" for row in passes)
        state["conditions"][name] = {
            "condition": name,
            "status": "ok" if ok else "error",
            "stable_correct": all(bool(row["correct"]) for row in passes) if ok else None,
            "passes": passes,
            "context_ids": [core.entry_id(row) for row in entries],
            "context_text_sha256": core.sha256_text(base.context_text(entries)),
        }
        if donor_log is not None:
            state["conditions"][name]["donors"] = donor_log
        state["status"] = (
            "complete"
            if all(state["conditions"].get(c, {}).get("status") == "ok" for c in v2.CONDITIONS)
            else "partial"
        )
        core.atomic_write_json(path, state)
    return state


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args(argv)

    blocks = base.load_blocks()
    queries = base.load_queries()
    records = base.load_records()
    pools = v2.load_donor_pools()
    proto_hash = protocol_hash()
    args.out.mkdir(parents=True, exist_ok=True)
    state_dir = args.out / "state"
    state_dir.mkdir(parents=True, exist_ok=True)

    class SummaryArgs:
        reader_model = lt.READER_MODEL
        judge_model = lt.JUDGE_MODEL

    if not args.summarize_only:
        # Offline render verification against the stored discovery-stack hashes.
        verification = v2.verify_rendering(blocks, queries, records, pools)
        core.atomic_write_json(args.out / "render_verification.json", verification)
        if verification["hash_checked"] != verification["hash_matched"] or verification["mismatches"]:
            raise RuntimeError(f"render verification failed: {verification}")
        client = lt.LocalClient()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(execute_block, row, queries, records, pools, client, state_dir, proto_hash)
                for row in blocks
            ]
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                future.result()
                if index % 20 == 0 or index == len(futures):
                    core.log(f"fixed-budget-open progress {index}/{len(futures)}")

    rows = [core.load_case_state(state_dir / f"{core.sha256_text(row['trial_block_id'])}.json") for row in blocks]
    materialized = [row for row in rows if row is not None]
    core.atomic_write_text(
        args.out / "per_block.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in materialized),
    )
    report = v2.summarize(materialized, SummaryArgs, proto_hash)
    report["protocol_version"] = VERSION
    # Wilson intervals for each condition rate.
    from experiments.f2_incidence.run_ktrend_hosted import wilson

    for name, cell in report["stable_rates"].items():
        cell["wilson95"] = wilson(cell["correct"], cell["n"])
    core.atomic_write_json(args.out / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2)[:4000])
    return 0 if report["n_complete"] == len(blocks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
