#!/usr/bin/env python3
"""Reader-NATIVE screen chain: derive the repeated-removal screen from a live
reader's OWN stable confusions, end to end, with no dependence on the retired
discovery stack.

Motivation: the frozen 225-record screen pool consists of the
retired discovery reader's failures; live readers reproduce only 18--28% of
those confusion states, so the transferred screen is starved (8/225 and 4/225
selected) and its held-out precision is sample-limited.  The fair test of the
claim "a repeated screen isolates removal-sensitive records" on an accessible
reader is to derive the pool from that reader's own audited failures:

  Stage A (singleton search): for every query the target reader is stably
    confused on at K=50 (from its breadth-contrast per-row states: full fails
    2/2, evidence-only correct 2/2, on the frozen 876-query prospective
    contexts), test every non-evidence record in the frozen top-50 context by
    singleton removal; a record is a *recovering singleton* if removal yields
    a correct answer in two independent passes (2/2, mirroring the discovery
    audit's two-pass convention).

  Stage B (10-run screen): every (query, record) edge from stage A is a
    screen candidate.  Because all of a query's edges share the same full
    context, the arms are factored per query:
        full          : the frozen K=50 context, ten fresh single-pass runs
                        (shared by all of the query's edges)
        delete_conf   : the context minus the candidate record, ten runs
                        (per edge)
        delete_random : the context minus one CRC32-matched random
                        non-evidence record per QUERY, ten runs (shared;
                        the pool does not exclude recovering candidates, which
                        can only flatter the random arm -- conservative for
                        the diagnosed-vs-random margin)
    The frozen screen rule is then applied per edge (>=4/5 full-context
    failures AND >=4/5 diagnosed-deletion recoveries on the first five runs;
    validation on the fresh second five).  A placebo screen (same rule with
    delete_random in place of delete_conf) is computed per query from the
    same runs at zero extra cost.  Because edges cluster within queries, the
    report carries both edge-level and query-level (any-edge-selected) views,
    and the diagnosed-vs-random margin uses the query-cluster bootstrap.

Usage:
  OPENAI_API_KEY=... python3 experiments/f3_removal/run_native_screen_chain.py \
      --reader-model gemini-2.5-flash --judge-model gpt-5-nano \
      --ktrend-per-row results/experiments/flash_ktrend/per_row.jsonl \
      --out runs/native_screen_flash_v1 --workers 8

State: per-query stage-A JSON and per-edge stage-B JSON under <out>/state;
fully resumable; --summarize-only rebuilds the report with zero calls.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import sys
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core
from experiments import local_two_pass as local
from experiments.f3_removal.extend_edge_calibration_10run import (
    exact_sign_test,
    query_cluster_bootstrap_difference,
)

VERSION = "native-screen-chain-v1"
ARMS = ("full", "delete_conf", "delete_random")
N_RUNS = 10
CONTEXTS = ROOT / "results/experiments/prospective_contexts/contexts.jsonl"


def wilson_interval(k: int, n: int) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    z = 1.959963984540054
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def load_contexts() -> tuple[dict[str, dict[str, Any]], str]:
    text = CONTEXTS.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if len(rows) != 876:
        raise RuntimeError(f"expected 876 frozen contexts, got {len(rows)}")
    by_case = {f"{row['dataset']}|{row['qid']}": row for row in rows}
    return by_case, core.sha256_text(text)


def load_confused_cases(per_row_path: Path) -> list[str]:
    cases = []
    for line in per_row_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("cells", {}).get("50", {}).get("final") == "confusion":
            cases.append(f"{row['dataset']}|{row['qid']}")
    return sorted(cases)


def protocol_hash(args: argparse.Namespace, contexts_sha256: str, cases: list[str]) -> str:
    return core.sha256_text(
        core.canonical_json(
            {
                "version": VERSION,
                "backend": args.backend,
                "contexts_sha256": contexts_sha256,
                "confused_cases": cases,
                "reader": args.reader_model,
                "judge": args.judge_model,
                "reader_system": core.READER_SYS,
                "reader_user": core.READER_USR,
                "judge_prompt": core.JUDGE_PROMPT,
                "stage_a": "every non-evidence record in the frozen top-50; recovering iff removal correct in 2/2 passes",
                "stage_b": (
                    f"{N_RUNS} fresh single-pass runs; full and one CRC32 random deletion "
                    "shared per query; delete_conf per candidate edge"
                ),
                "screen_rule": ">=4/5 full failures and >=4/5 delete_conf recoveries on runs 1-5; validate on runs 6-10",
                "datasets": sorted(args.datasets) if args.datasets else "all",
                "max_edges_per_query": args.max_edges_per_query,
            }
        )
    )


def run_pass(
    question: str, gold: str, entries: list[dict[str, Any]],
    client: Any, args: argparse.Namespace, pass_index: int, seed_key: str,
) -> dict[str, Any]:
    if args.backend == "local":
        return local.reader_judge_pass(
            question, gold, entries, client, pass_index, seed_key,
            judge_attempts=args.judge_attempts,
        )
    return core.run_reader_judge_pass(question, gold, entries, client, args, pass_index)


# ---------------------------------------------------------------- stage A


def stage_a_case(
    row: dict[str, Any], client: core.ChatClient, args: argparse.Namespace,
    state_dir: Path, proto_hash: str,
) -> dict[str, Any]:
    case_key = f"{row['dataset']}|{row['qid']}"
    path = state_dir / f"A_{core.sha256_text(case_key)}.json"
    state = core.load_case_state(path)
    if state is None:
        state = {
            "case_id": case_key,
            "stage": "A",
            "protocol_version": VERSION,
            "protocol_hash": proto_hash,
            "candidates": {},
            "status": "pending",
        }
        core.atomic_write_json(path, state)
    elif state.get("protocol_hash") != proto_hash:
        raise RuntimeError(f"stage-A resume protocol mismatch: {case_key}")
    top = row["context"][: int(row.get("retrieval_K", 50))]
    evidence_ids = {str(v) for v in row["evidence_ids"]}
    question, gold = str(row["question"]), str(row["gold"])
    candidate_ids = [core.entry_id(e) for e in top if core.entry_id(e) not in evidence_ids]
    for cid in candidate_ids:
        cell = state["candidates"].get(cid, {"passes": [], "recovering": None})
        if cell.get("recovering") is not None:
            continue
        ok_only = [p for p in cell["passes"] if p.get("status") == "ok"]
        if len(ok_only) < len(cell["passes"]):
            # purge stale error passes so each invocation gets a fresh retry budget
            cell["purged_error_passes"] = (
                cell.get("purged_error_passes", 0) + len(cell["passes"]) - len(ok_only)
            )
            cell["passes"] = ok_only
        entries = [e for e in top if core.entry_id(e) != cid]
        while True:
            ok_passes = [p for p in cell["passes"] if p.get("status") == "ok"]
            if ok_passes and not ok_passes[0]["correct"]:
                break  # first pass wrong: cannot be 2/2, skip second pass
            if len(ok_passes) >= 2 or len(cell["passes"]) >= 2 + 5:
                break
            index = len(cell["passes"]) + 1
            result = run_pass(question, gold, entries, client, args, index,
                              f"{VERSION}|A|{case_key}|{cid}")
            cell["passes"].append(result)
            state["candidates"][cid] = cell
            core.atomic_write_json(path, state)
        ok_passes = [p for p in cell["passes"] if p.get("status") == "ok"]
        if len(ok_passes) >= 1 and not ok_passes[0]["correct"]:
            cell["recovering"] = False
        elif len(ok_passes) >= 2:
            cell["recovering"] = bool(ok_passes[0]["correct"] and ok_passes[1]["correct"])
        else:
            continue  # persistent errors; leave undecided for resume
        state["candidates"][cid] = cell
        core.atomic_write_json(path, state)
    decided = [c for c in candidate_ids if state["candidates"].get(c, {}).get("recovering") is not None]
    state["n_candidates"] = len(candidate_ids)
    state["n_decided"] = len(decided)
    state["recovering_ids"] = [c for c in candidate_ids if state["candidates"].get(c, {}).get("recovering")]
    state["status"] = "complete" if len(decided) == len(candidate_ids) else "partial"
    core.atomic_write_json(path, state)
    return state


# ---------------------------------------------------------------- stage B


def run_arm(
    state: dict[str, Any], slot: dict[str, Any], entries: list[dict[str, Any]],
    question: str, gold: str, client: Any,
    args: argparse.Namespace, path: Path, seed_key: str,
) -> None:
    ok_only = [v for v in slot["runs"] if v.get("status") == "ok"]
    if len(ok_only) < len(slot["runs"]):
        slot["purged_error_runs"] = (
            slot.get("purged_error_runs", 0) + len(slot["runs"]) - len(ok_only)
        )
        slot["runs"] = ok_only
    while len([v for v in slot["runs"] if v.get("status") == "ok"]) < N_RUNS:
        index = len(slot["runs"]) + 1
        value = run_pass(question, gold, entries, client, args, index, seed_key)
        slot["runs"].append(value)
        core.atomic_write_json(path, state)
        if value.get("status") != "ok" and len(slot["runs"]) >= N_RUNS + 5:
            break


def stage_b_query(
    row: dict[str, Any], recovering_ids: list[str], client: core.ChatClient,
    args: argparse.Namespace, state_dir: Path, proto_hash: str,
) -> dict[str, Any]:
    case_key = f"{row['dataset']}|{row['qid']}"
    path = state_dir / f"B_{core.sha256_text(case_key)}.json"
    top = row["context"][: int(row.get("retrieval_K", 50))]
    ids = [core.entry_id(e) for e in top]
    by_id = {core.entry_id(e): e for e in top}
    evidence_ids = {str(v) for v in row["evidence_ids"]}
    pool = [i for i in ids if i not in evidence_ids]
    index = 13 + zlib.crc32(case_key.encode("utf-8")) % 10000
    random_id = random.Random(index).choice(pool)
    state = core.load_case_state(path)
    if state is None:
        state = {
            "case_id": case_key,
            "stage": "B",
            "protocol_version": VERSION,
            "protocol_hash": proto_hash,
            "dataset": row["dataset"],
            "qid": row["qid"],
            "random_id": random_id,
            "recovering_ids": recovering_ids,
            "full": {"runs": []},
            "delete_random": {"runs": []},
            "edges": {cid: {"runs": []} for cid in recovering_ids},
            "status": "pending",
        }
        core.atomic_write_json(path, state)
    elif state.get("protocol_hash") != proto_hash:
        raise RuntimeError(f"stage-B resume protocol mismatch: {case_key}")
    question, gold = str(row["question"]), str(row["gold"])
    run_arm(state, state["full"], top, question, gold, client, args, path,
            f"{VERSION}|B|{case_key}|full")
    run_arm(
        state, state["delete_random"],
        [by_id[i] for i in ids if i != random_id],
        question, gold, client, args, path,
        f"{VERSION}|B|{case_key}|delete_random",
    )
    for cid in recovering_ids:
        slot = state["edges"].setdefault(cid, {"runs": []})
        run_arm(
            state, slot, [by_id[i] for i in ids if i != cid],
            question, gold, client, args, path,
            f"{VERSION}|B|{case_key}|delete_conf|{cid}",
        )
    slots = [state["full"], state["delete_random"], *state["edges"].values()]
    state["status"] = (
        "complete"
        if all(
            len([v for v in s["runs"] if v.get("status") == "ok"]) >= N_RUNS for s in slots
        )
        else "partial"
    )
    core.atomic_write_json(path, state)
    return state


# ---------------------------------------------------------------- summary


def screen_stats(complete: list[dict[str, Any]], recover_arm: str) -> dict[str, Any]:
    first = [sum(r["full"][:5]) <= 1 and sum(r[recover_arm][:5]) >= 4 for r in complete]
    second = [sum(r["full"][5:]) <= 1 and sum(r[recover_arm][5:]) >= 4 for r in complete]
    selected = [r for r, f in zip(complete, first) if f]
    precision_k = sum(1 for r, a, b in zip(complete, first, second) if a and b)
    false_k = sum(1 for r, a, b in zip(complete, first, second) if (not a) and b)
    false_n = len(complete) - len(selected)
    return {
        "recover_arm": recover_arm,
        "selected_first_half": len(selected),
        "selected_keys": [r["key"] for r in selected],
        "selection_rate": len(selected) / len(complete) if complete else None,
        "selection_rate_wilson95": wilson_interval(len(selected), len(complete)),
        "held_out_precision_k": precision_k,
        "held_out_precision_n": len(selected),
        "held_out_precision": precision_k / len(selected) if selected else None,
        "held_out_precision_wilson95": wilson_interval(precision_k, len(selected)) if selected else None,
        "false_alarms_k": false_k,
        "false_alarms_n": false_n,
        "false_alarm_rate": false_k / false_n if false_n else None,
        "false_alarm_wilson95": wilson_interval(false_k, false_n) if false_n else None,
        "held_out_recovery_mean_selected": (
            float(np.mean([sum(r[recover_arm][5:]) / 5 for r in selected])) if selected else None
        ),
        "held_out_full_failure_mean_selected": (
            float(np.mean([1 - sum(r["full"][5:]) / 5 for r in selected])) if selected else None
        ),
    }


def summarize(
    a_states: list[dict[str, Any]], b_states: list[dict[str, Any]],
    args: argparse.Namespace, proto_hash: str, cases: list[str],
) -> dict[str, Any]:
    complete_a = [s for s in a_states if s.get("status") == "complete"]
    single_source = [s for s in complete_a if s.get("recovering_ids")]
    n_edges_planned = sum(len(s.get("recovering_ids", [])) for s in complete_a)

    def oks(slot: dict[str, Any]) -> list[bool]:
        return [bool(v["correct"]) for v in slot["runs"] if v.get("status") == "ok"][:N_RUNS]

    complete: list[dict[str, Any]] = []   # edge-level rows with shared arms
    queries: list[dict[str, Any]] = []    # query-level rows
    for s in b_states:
        if s.get("status") != "complete":
            continue
        full = oks(s["full"])
        rand = oks(s["delete_random"])
        queries.append({"qid": s["qid"], "full": full, "delete_random": rand,
                        "n_edges": len(s.get("edges", {}))})
        for cid, slot in s.get("edges", {}).items():
            complete.append({
                "key": f"{s['case_id']}|{cid}",
                "dataset": s["dataset"], "qid": s["qid"], "confuser_id": cid,
                "full": full, "delete_conf": oks(slot), "delete_random": rand,
            })
    mean_full_confusion = (
        float(np.mean([1 - sum(q["full"]) / N_RUNS for q in queries])) if queries else None
    )
    mean_delete_conf = (
        float(np.mean([sum(r["delete_conf"]) / N_RUNS for r in complete])) if complete else None
    )
    mean_delete_random = (
        float(np.mean([sum(q["delete_random"]) / N_RUNS for q in queries])) if queries else None
    )
    per_edge_diff = [
        (sum(r["delete_conf"]) - sum(r["delete_random"])) / N_RUNS for r in complete
    ]
    positive = sum(v > 0 for v in per_edge_diff)
    negative = sum(v < 0 for v in per_edge_diff)
    dvr_ci = query_cluster_bootstrap_difference(complete) if complete else None
    screen = screen_stats(complete, "delete_conf") if complete else None
    # query-level any-edge view of the same frozen rule
    q_view = None
    if complete and screen:
        sel_q = {r["qid"] for r, f in zip(
            complete,
            [sum(r["full"][:5]) <= 1 and sum(r["delete_conf"][:5]) >= 4 for r in complete],
        ) if f}
        conf_q = {r["qid"] for r, f in zip(
            complete,
            [(sum(r["full"][:5]) <= 1 and sum(r["delete_conf"][:5]) >= 4)
             and (sum(r["full"][5:]) <= 1 and sum(r["delete_conf"][5:]) >= 4) for r in complete],
        ) if f}
        q_view = {
            "queries_with_any_selected_edge": len(sel_q),
            "queries_with_any_confirmed_edge": len(conf_q),
            "n_queries": len(queries),
        }
    placebo = None
    if queries:
        pl_rows = [{"key": q["qid"], "qid": q["qid"], "full": q["full"],
                    "delete_random": q["delete_random"]} for q in queries]
        placebo = screen_stats(pl_rows, "delete_random")
    report = {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "models": {"reader": args.reader_model, "judge": args.judge_model},
        "ktrend_per_row": str(args.ktrend_per_row),
        "n_confused_queries": len(cases),
        "datasets": sorted(args.datasets) if args.datasets else "all",
        "max_edges_per_query": args.max_edges_per_query,
        "stage_a": {
            "n_complete": len(complete_a),
            "n_single_source_queries": len(single_source),
            "single_source_rate": len(single_source) / len(complete_a) if complete_a else None,
            "n_recovering_edges": n_edges_planned,
            "recovering_counts_per_query": sorted(
                (len(s.get("recovering_ids", [])) for s in complete_a), reverse=True
            ),
            "median_recovering_per_query": (
                float(np.median([len(s.get("recovering_ids", [])) for s in complete_a]))
                if complete_a else None
            ),
        },
        "stage_b": {
            "n_queries_complete": len(queries),
            "n_edges_complete": len(complete),
            "mean_per_run_full_confusion_query_level": mean_full_confusion,
            "mean_delete_conf_accuracy_edge_level": mean_delete_conf,
            "mean_delete_random_accuracy_query_level": mean_delete_random,
            "diagnosed_vs_random": {
                "difference_points": (
                    100 * (float(np.mean([sum(r["delete_conf"]) / N_RUNS for r in complete]))
                           - float(np.mean([sum(r["delete_random"]) / N_RUNS for r in complete])))
                    if complete else None
                ),
                "query_cluster_bootstrap_95": dvr_ci,
                "sign_counts": f"{positive}:{negative}",
                "sign_p": exact_sign_test(positive, negative) if complete else None,
            },
            "screen_edge_level": screen,
            "screen_query_level_any_edge": q_view,
            "placebo_screen_random_arm_query_level": placebo,
        },
        "api_key_persisted": False,
    }
    return report


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("hosted", "local"), default="hosted")
    p.add_argument("--ktrend-per-row", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", default=None,
                   help="restrict the confused-query pool to these datasets")
    p.add_argument("--max-edges-per-query", type=int, default=None,
                   help="screen only the first N recovering candidates per query (budget-constrained mode)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--reader-model", default="gemini-2.5-flash")
    p.add_argument("--judge-model", default="gpt-5-nano")
    p.add_argument("--judge-attempts", type=int, default=2)
    p.add_argument("--network-retries", type=int, default=5)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", ""))
    p.add_argument("--proxy", default=os.environ.get("https_proxy") or "")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args(argv)
    if args.backend == "local":
        args.reader_model = local.READER_MODEL
        args.judge_model = local.JUDGE_MODEL

    by_case, contexts_sha = load_contexts()
    cases = load_confused_cases(args.ktrend_per_row)
    if args.datasets:
        keep = set(args.datasets)
        cases = [c for c in cases if c.split("|", 1)[0] in keep]
    proto_hash = protocol_hash(args, contexts_sha, cases)
    out = args.out
    state_dir = out / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    rows = [by_case[c] for c in cases]
    if args.dry_run:
        plan = {
            "n_confused_queries": len(cases),
            "cases": cases,
            "max_stage_a_candidate_calls": sum(
                2 * (len(r["context"][:50]) - len(r["evidence_ids"])) for r in rows
            ),
            "protocol_hash": proto_hash,
        }
        print(json.dumps(plan, indent=2))
        return 0

    a_states: list[dict[str, Any]] = []
    b_states: list[dict[str, Any]] = []
    if not args.summarize_only:
        if args.backend == "local":
            client = local.LocalClient(timeout=args.timeout)
        else:
            client = core.ChatClient(args)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = [
                ex.submit(stage_a_case, row, client, args, state_dir, proto_hash)
                for row in rows
            ]
            for f in concurrent.futures.as_completed(futures):
                a_states.append(f.result())
        incomplete = [s["case_id"] for s in a_states if s.get("status") != "complete"]
        if incomplete:
            print(f"stage A incomplete for {len(incomplete)} queries: {incomplete[:5]}", file=sys.stderr)
            return 1
        edges_payload = [
            {"case_id": s["case_id"], "confuser_id": cid}
            for s in sorted(a_states, key=lambda x: x["case_id"])
            for cid in s.get("recovering_ids", [])
        ]
        (out / "edges.jsonl").write_text(
            "".join(json.dumps(e) + "\n" for e in edges_payload), encoding="utf-8"
        )
        cap = args.max_edges_per_query
        by_case_recovering = {
            s["case_id"]: (list(s.get("recovering_ids", []))[:cap] if cap
                           else list(s.get("recovering_ids", [])))
            for s in a_states
        }
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = [
                ex.submit(stage_b_query, by_case[c], rec, client, args, state_dir, proto_hash)
                for c, rec in sorted(by_case_recovering.items())
                if rec
            ]
            for f in concurrent.futures.as_completed(futures):
                b_states.append(f.result())
    else:
        for f in sorted(state_dir.glob("A_*.json")):
            a_states.append(json.loads(f.read_text(encoding="utf-8")))
        for f in sorted(state_dir.glob("B_*.json")):
            b_states.append(json.loads(f.read_text(encoding="utf-8")))

    report = summarize(a_states, b_states, args, proto_hash, cases)
    core.atomic_write_json(out / "report.json", report)
    print(json.dumps({k: report[k] for k in ("n_confused_queries",)}, indent=2))
    print(json.dumps(report["stage_a"], indent=2, default=str))
    if report["stage_b"]["n_edges_complete"]:
        print(json.dumps(report["stage_b"], indent=2, default=str))
    incomplete_b = [s.get("case_id") for s in b_states if s.get("status") != "complete"]
    if not args.summarize_only and incomplete_b:
        print(f"stage B incomplete for {len(incomplete_b)} edges", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
