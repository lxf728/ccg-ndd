#!/usr/bin/env python3
"""Cross-reader decomposition of natural confusion on the frozen 239 sample.

Question: how much of two-pass stable confusion is content-driven (the same
(query, frozen context) confuses several independent reader families) versus
reader-specific fragility?  On the frozen prevalence-calibration sample (240
category-balanced, failure-unselected K=50 queries; 239 complete under the
primary reader), three reader families are scored under the identical frozen
contexts, prompts, and two-pass stable-confusion rule:

  gemini-2.5-flash   primary chain; verdicts derived from the stored first two
                     of its ten paired calls (no new calls)
  gpt-4o-mini        hosted second family; two fresh paired calls
                     (judge gpt-5-nano, same as the primary chain)
  Qwen3-8B           local open-weight family; two seeded sampled paired calls
                     (judge local Ministral-8B; see local_two_pass.py)

Two-pass rule per reader: capability-ok iff both evidence-only calls correct;
stably confused iff capability-ok and both full-context calls wrong.  The
decomposition is reported on the queries capability-ok under all three
readers: per-reader confusion rates, the union, and the share of
union-confused queries confused by >=2 readers (content-driven share).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core
from experiments import local_two_pass as lt
from experiments.f2_incidence.run_ktrend_hosted import wilson

VERSION = "reader-panel-v1"
CAL_DIR = ROOT / "results/experiments/prevalence_calibration_gemini25flash_v1"
DEFAULT_OUT = ROOT / "results/experiments/reader_panel"
HOSTED_READER = "gpt-4o-mini"
HOSTED_JUDGE = "gpt-5-nano"


def load_sample() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], str]:
    sample_path = CAL_DIR / "frozen_sample.jsonl"
    digest = core.sha256_text(sample_path.read_text(encoding="utf-8"))
    rows = core.read_jsonl(sample_path)
    flash: dict[str, dict[str, Any]] = {}
    for state in core.read_jsonl(CAL_DIR / "per_case.jsonl"):
        if state.get("status") != "complete":
            continue
        runs = state["runs"][:2]
        ev_ok = all(run["evidence"].get("correct") for run in runs)
        full_wrong = all(not run["full"].get("correct") for run in runs)
        flash[state["case_id"]] = {
            "capability_ok": bool(ev_ok),
            "confused": bool(ev_ok and full_wrong),
        }
    return rows, flash, digest


def protocol_hash(digest: str) -> str:
    return core.sha256_text(
        core.canonical_json(
            {
                "version": VERSION,
                "sample_sha256": digest,
                "readers": {
                    "gemini-2.5-flash": "stored runs 1-2 of prevalence calibration",
                    HOSTED_READER: {"judge": HOSTED_JUDGE, "passes": 2},
                    lt.READER_MODEL: {
                        "judge": lt.JUDGE_MODEL,
                        "passes": 2,
                        "sampling": {
                            "temperature": lt.READER_TEMPERATURE,
                            "top_p": lt.READER_TOP_P,
                            "seed_rule": "crc32(case|kind|pass)",
                        },
                    },
                },
                "rule": "capability-ok iff both evidence passes correct; confused iff capability-ok and both full passes wrong",
                "reader_system": core.READER_SYS,
                "reader_user": core.READER_USR,
                "judge_prompt": core.JUDGE_PROMPT,
            }
        )
    )


def hosted_pass(row, entries, client, args, pass_index):
    return core.run_reader_judge_pass(
        str(row["question"]), str(row["gold"]), entries, client, args, pass_index
    )


def execute_row(row, hosted_client, hosted_args, local_client, state_dir, proto_hash):
    case_key = str(row["case_id"])
    path = state_dir / f"{core.sha256_text(case_key)}.json"
    state = core.load_case_state(path)
    if state is None:
        state = {
            "case_id": case_key,
            "dataset": row["dataset"],
            "category": str(row.get("category", "")),
            "protocol_version": VERSION,
            "protocol_hash": proto_hash,
            "readers": {},
            "status": "pending",
        }
        core.atomic_write_json(path, state)
    elif state.get("protocol_hash") != proto_hash:
        raise RuntimeError(f"resume protocol mismatch: {case_key}")

    full = row["full_context"]
    evidence_ids = {str(v) for v in row["evidence_ids"]}
    evidence = [entry for entry in full if core.entry_id(entry) in evidence_ids]
    question, gold = str(row["question"]), str(row["gold"])

    for reader in (HOSTED_READER, "qwen3-8b"):
        if state["readers"].get(reader, {}).get("status") == "ok":
            continue
        passes = {}
        if reader == HOSTED_READER:
            for kind, entries in (("evidence", evidence), ("full", full)):
                passes[kind] = [hosted_pass(row, entries, hosted_client, hosted_args, p) for p in (1, 2)]
        else:
            for kind, entries in (("evidence", evidence), ("full", full)):
                passes[kind] = [
                    lt.reader_judge_pass(question, gold, entries, local_client, p, f"{case_key}|{kind}")
                    for p in (1, 2)
                ]
        statuses = [item["status"] for kind in passes for item in passes[kind]]
        if any(status == "too_long" for status in statuses):
            verdict = {"status": "too_long"}
        elif any(status != "ok" for status in statuses):
            verdict = {"status": "error"}
        else:
            ev_ok = all(item["correct"] for item in passes["evidence"])
            full_wrong = all(not item["correct"] for item in passes["full"])
            verdict = {
                "status": "ok",
                "capability_ok": bool(ev_ok),
                "confused": bool(ev_ok and full_wrong),
            }
        verdict["passes"] = passes
        state["readers"][reader] = verdict
        state["status"] = (
            "complete"
            if all(state["readers"].get(r, {}).get("status") in ("ok", "too_long") for r in (HOSTED_READER, "qwen3-8b"))
            else "partial"
        )
        core.atomic_write_json(path, state)
    return state


def summarize(states, flash, proto_hash, digest):
    readers = ["gemini-2.5-flash", HOSTED_READER, "qwen3-8b"]
    rows = []
    for state in states:
        cell = {"case_id": state["case_id"], "dataset": state["dataset"]}
        fl = flash.get(state["case_id"])
        if fl is None:
            continue
        cell["gemini-2.5-flash"] = fl
        ok = True
        for reader in (HOSTED_READER, "qwen3-8b"):
            verdict = state["readers"].get(reader, {})
            if verdict.get("status") != "ok":
                ok = False
                break
            cell[reader] = {
                "capability_ok": verdict["capability_ok"],
                "confused": verdict["confused"],
            }
        if ok:
            rows.append(cell)

    all_capable = [row for row in rows if all(row[r]["capability_ok"] for r in readers)]
    per_reader = {}
    for reader in readers:
        capable = [row for row in rows if row[reader]["capability_ok"]]
        confused = sum(row[reader]["confused"] for row in capable)
        per_reader[reader] = {
            "capability_ok": len(capable),
            "confused": confused,
            "rate": confused / len(capable) if capable else None,
            "wilson95": wilson(confused, len(capable)),
            "confused_on_all_capable_frame": sum(
                row[reader]["confused"] for row in all_capable
            ),
        }

    union = [row for row in all_capable if any(row[r]["confused"] for r in readers)]
    two_plus = [row for row in union if sum(row[r]["confused"] for r in readers) >= 2]
    all_three = [row for row in union if all(row[r]["confused"] for r in readers)]
    pairwise = {}
    for a, b in itertools.permutations(readers, 2):
        base_rows = [row for row in all_capable if row[a]["confused"]]
        joint = sum(row[b]["confused"] for row in base_rows)
        pairwise[f"P({b} confused | {a} confused)"] = {
            "n": len(base_rows),
            "joint": joint,
            "rate": joint / len(base_rows) if base_rows else None,
        }

    return {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "sample_sha256": digest,
        "readers": readers,
        "n_panel_rows": len(rows),
        "n_all_capable": len(all_capable),
        "per_reader": per_reader,
        "union_confused_any": len(union),
        "union_share_of_all_capable": len(union) / len(all_capable) if all_capable else None,
        "confused_by_2plus": len(two_plus),
        "confused_by_all3": len(all_three),
        "content_driven_share_of_union": len(two_plus) / len(union) if union else None,
        "content_driven_share_wilson95": wilson(len(two_plus), len(union)) if union else None,
        "per_count_histogram": {
            str(k): sum(1 for row in union if sum(row[r]["confused"] for r in readers) == k)
            for k in (1, 2, 3)
        },
        "pairwise_conditional": pairwise,
        "api_key_persisted": False,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--reader-model", default=HOSTED_READER)
    parser.add_argument("--judge-model", default=HOSTED_JUDGE)
    parser.add_argument("--judge-attempts", type=int, default=2)
    parser.add_argument("--network-retries", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=150)
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", ""))
    parser.add_argument("--proxy", default=os.environ.get("https_proxy") or "")
    args = parser.parse_args(argv)

    rows, flash, digest = load_sample()
    proto_hash = protocol_hash(digest)
    args.out.mkdir(parents=True, exist_ok=True)
    state_dir = args.out / "state"
    state_dir.mkdir(parents=True, exist_ok=True)

    complete_rows = [row for row in rows if row["case_id"] in flash]

    if not args.summarize_only:
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is required")
        hosted_client = core.ChatClient(args)
        local_client = lt.LocalClient()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(execute_row, row, hosted_client, args, local_client, state_dir, proto_hash)
                for row in complete_rows
            ]
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                future.result()
                if index % 20 == 0 or index == len(futures):
                    core.log(f"reader-panel progress {index}/{len(futures)}")

    states = []
    for row in complete_rows:
        state = core.load_case_state(state_dir / f"{core.sha256_text(str(row['case_id']))}.json")
        if state is not None:
            states.append(state)
    core.atomic_write_text(
        args.out / "per_case.jsonl",
        "".join(json.dumps(state, ensure_ascii=False) + "\n" for state in states),
    )
    report = summarize(states, flash, proto_hash, digest)
    core.atomic_write_json(args.out / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    n_done = sum(state.get("status") == "complete" for state in states)
    return 0 if n_done == len(complete_rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
