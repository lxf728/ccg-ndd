#!/usr/bin/env python3
"""Open-weight two-pass retrieval-breadth contrast on the frozen contexts.

Same frozen prospective contexts, gates, two-pass rule, and analysis as
run_ktrend_hosted.py, but with the local open-weight stack: Qwen3-8B reader
(seeded sampled decoding, exactly reproducible; local_two_pass.py) and
Ministral-8B judge (greedy).  A row whose full-context prompt exceeds the
served context window is recorded as too_long and excluded from the
capability-ok denominator (counted separately).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core
from experiments import local_two_pass as lt
from experiments.f2_incidence import run_ktrend_hosted as K

VERSION = "open-ktrend-v1"
DEFAULT_OUT = ROOT / "results/experiments/open_ktrend"


def protocol_hash(k_values, contexts_sha256: str) -> str:
    return core.sha256_text(
        core.canonical_json(
            {
                "version": VERSION,
                "contexts_sha256": contexts_sha256,
                "k_values": sorted(k_values),
                "reader": lt.READER_MODEL,
                "judge": lt.JUDGE_MODEL,
                "reader_sampling": {
                    "temperature": lt.READER_TEMPERATURE,
                    "top_p": lt.READER_TOP_P,
                    "seed_rule": "crc32(case|K|kind|pass)",
                },
                "reader_system": core.READER_SYS,
                "reader_user": core.READER_USR,
                "judge_prompt": core.JUDGE_PROMPT,
                "passes": 2,
                "confusion_confirmation": "evidence-only rerender must recover within the failing pass",
            }
        )
    )


def one_pass(row, top, evidence, k, pass_index, client) -> dict[str, Any]:
    question = str(row["question"])
    gold = str(row["gold"])
    case = f"{row['dataset']}|{row['qid']}|{k}"
    iso = lt.reader_judge_pass(question, gold, evidence, client, pass_index, f"{case}|iso")
    if iso.get("status") == "too_long":
        return {"label": "too_long", "stage": "iso", "iso": iso}
    if iso.get("status") != "ok":
        return {"label": "error", "stage": "iso", "iso": iso}
    if not iso["correct"]:
        return {"label": "capability_failure", "iso": iso}
    full = lt.reader_judge_pass(question, gold, top, client, pass_index, f"{case}|full")
    if full.get("status") == "too_long":
        return {"label": "too_long", "stage": "full", "iso": iso, "full": full}
    if full.get("status") != "ok":
        return {"label": "error", "stage": "full", "iso": iso, "full": full}
    if full["correct"]:
        return {"label": "no_failure", "iso": iso, "full": full}
    recovery = lt.reader_judge_pass(question, gold, evidence, client, pass_index, f"{case}|rec")
    if recovery.get("status") != "ok":
        return {"label": "error", "stage": "recovery", "iso": iso, "full": full, "recovery": recovery}
    if recovery["correct"]:
        return {"label": "confusion", "iso": iso, "full": full, "recovery": recovery}
    return {"label": "other_failure", "iso": iso, "full": full, "recovery": recovery}


def combine(a: str, b: str) -> str:
    if a == "too_long" or b == "too_long":
        return "too_long"
    return K.combine(a, b)


def execute_row(row, k_values, client, state_dir, proto_hash):
    qid = str(row["qid"])
    case_key = f"{row['dataset']}|{qid}"
    path = state_dir / f"{core.sha256_text(case_key)}.json"
    state = core.load_case_state(path)
    if state is None:
        state = {
            "case_id": case_key,
            "dataset": row["dataset"],
            "qid": qid,
            "category": str(row.get("category", "")),
            "protocol_version": VERSION,
            "protocol_hash": proto_hash,
            "cells": {},
            "status": "pending",
        }
        core.atomic_write_json(path, state)
    elif state.get("protocol_hash") != proto_hash:
        raise RuntimeError(f"resume protocol mismatch: {case_key}")
    context = row["context"]
    context_ids = [core.entry_id(entry) for entry in context]
    evidence_ids = [str(value) for value in row["evidence_ids"]]
    for k in sorted(k_values):
        name = str(k)
        if state["cells"].get(name, {}).get("status") == "ok":
            continue
        top = context[:k]
        top_ids = set(context_ids[:k])
        cell: dict[str, Any] = {"K": k, "status": "ok"}
        if not evidence_ids or not set(evidence_ids) <= top_ids:
            cell["final"] = "retrieval_failure"
        else:
            evidence = [entry for entry in top if core.entry_id(entry) in set(evidence_ids)]
            passes = [one_pass(row, top, evidence, k, index, client) for index in (1, 2)]
            labels = [item["label"] for item in passes]
            final = combine(*labels)
            cell.update({"final": final, "pass_labels": labels, "passes": passes, "n_evidence": len(evidence)})
            if final == "error":
                cell["status"] = "error"
        state["cells"][name] = cell
        state["status"] = (
            "complete"
            if all(state["cells"].get(str(k2), {}).get("status") == "ok" for k2 in sorted(k_values))
            else "partial"
        )
        core.atomic_write_json(path, state)
    return state


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--k-values", type=int, nargs="+", default=[5, 50])
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args(argv)

    rows, digest = K.load_contexts()
    proto_hash = protocol_hash(args.k_values, digest)
    args.out.mkdir(parents=True, exist_ok=True)
    state_dir = args.out / "state"
    state_dir.mkdir(parents=True, exist_ok=True)

    if not args.summarize_only:
        client = lt.LocalClient()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(execute_row, row, args.k_values, client, state_dir, proto_hash)
                for row in rows
            ]
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                future.result()
                if index % 40 == 0 or index == len(futures):
                    core.log(f"open-ktrend progress {index}/{len(futures)}")

    states = []
    for row in rows:
        case_key = f"{row['dataset']}|{row['qid']}"
        state = core.load_case_state(state_dir / f"{core.sha256_text(case_key)}.json")
        if state is not None:
            states.append(state)
    core.atomic_write_text(
        args.out / "per_case.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in states),
    )

    class SummaryArgs:
        k_values = args.k_values
        reader_model = lt.READER_MODEL
        judge_model = lt.JUDGE_MODEL

    report = K.summarize(states, SummaryArgs, proto_hash, digest)
    report["protocol_version"] = VERSION
    for scope in report["per_dataset"].values():
        for cell in scope["cells"].values():
            pass  # wilson already included by K.summarize
    too_long = sum(
        1
        for state in states
        for cell in state["cells"].values()
        if cell.get("final") == "too_long"
    )
    report["too_long_cells"] = too_long
    core.atomic_write_json(args.out / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2)[:4000])
    return 0 if report["n_complete"] == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
