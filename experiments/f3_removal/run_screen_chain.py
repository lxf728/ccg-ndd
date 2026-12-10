#!/usr/bin/env python3
"""Single-reader screen chain: ten fresh runs per arm on the 225 singleton records.

The retired discovery stack's screen (multi_run_edges + edge_calibration_10run)
cannot be regenerated.  This script re-derives the entire repeated-removal
screen within ONE live reader: for each of the 225 single-source natural
records it runs ten fresh single-pass evaluations of the three arms

  full          : the frozen K=50 diagnosis context
  delete_conf   : the context minus the diagnosed record
  delete_random : the context minus one matched random non-evidence record
                  (the SAME per-edge random record as the legacy screen, CRC32)

and then applies the frozen screen rule (>=4/5 full-context failures AND
>=4/5 diagnosed-deletion recoveries on the first five runs; validation on the
fresh second five).  Backends:

  --backend hosted : core.ChatClient (OPENAI_API_KEY), e.g. reader gemini-2.5-flash,
                     judge gpt-5-nano, temperature 0, no cache (primary chain).
  --backend local  : local vLLM Qwen3-8B reader with per-call CRC32-seeded
                     sampling (temperature 0.7/top-p 0.8, thinking disabled)
                     and greedy Ministral-8B judge (open-weight convention).

Usage:
  OPENAI_API_KEY=... python3 experiments/f3_removal/run_screen_chain.py --backend hosted \
      --reader-model gemini-2.5-flash --out runs/screen_chain_flash_v1
  python3 experiments/f3_removal/run_screen_chain.py --backend local \
      --out runs/screen_chain_qwen_v1

State: per-edge JSON under <out>/state; fully resumable; --summarize-only
rebuilds the report with zero calls.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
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
    EDGES,
    JUDGE_PROMPT,
    contexts,
    cohen_kappa,
    exact_sign_test,
    key,
    query_cluster_bootstrap_difference,
    wilson_width,
)

VERSION = "screen-chain-single-reader-v1"
ARMS = ("full", "delete_conf", "delete_random")
N_RUNS = 10


def wilson_interval(k: int, n: int) -> list[float]:
    z = 1.959963984540054
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def run_pass_hosted(
    row: dict[str, Any], entries: list[dict[str, Any]], pass_index: int,
    client: core.ChatClient, args: argparse.Namespace,
) -> dict[str, Any]:
    result: dict[str, Any] = {"pass": pass_index, "status": "error", "correct": None}
    try:
        user = core.READER_USR.replace("{context}", core.format_context(entries)).replace(
            "{question}", str(row["question"])
        )
        reader = client.chat(
            [{"role": "system", "content": core.READER_SYS}, {"role": "user", "content": user}],
            args.reader_model,
        )
        result["reader_answer"] = reader["content"]
        result["reader_call"] = {name: value for name, value in reader.items() if name != "content"}
        prompt = (
            JUDGE_PROMPT.replace("{question}", str(row["question"]))
            .replace("{gold}", str(row["gold"]))
            .replace("{answer}", reader["content"])
        )
        attempts = []
        for attempt in range(1, args.judge_attempts + 1):
            judge = client.chat([{"role": "user", "content": prompt}], args.judge_model)
            tokens = set(re.findall(r"\b(CORRECT|INCORRECT)\b", judge["content"].upper()))
            if tokens == {"CORRECT"}:
                correct = True
            elif tokens == {"INCORRECT"}:
                correct = False
            else:
                attempts.append({**judge, "semantic_attempt": attempt, "parse_status": "ambiguous"})
                continue
            attempts.append({**judge, "semantic_attempt": attempt, "parsed_correct": correct})
            result.update(
                {"status": "ok", "correct": correct, "judge_raw": judge["content"], "judge_attempts": attempts}
            )
            return result
        result["error"] = "judge response remains ambiguous"
        result["judge_attempts"] = attempts
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {str(exc)[:700]}"
    return result


def run_pass_local(
    row: dict[str, Any], entries: list[dict[str, Any]], arm: str, pass_index: int,
    client: local.LocalClient, args: argparse.Namespace,
) -> dict[str, Any]:
    seed_key = f"{VERSION}|{key(row)}|{arm}"
    result = local.reader_judge_pass(
        str(row["question"]), str(row["gold"]), entries, client, pass_index, seed_key,
        judge_attempts=args.judge_attempts,
    )
    return result


def protocol_hash(args: argparse.Namespace) -> str:
    return core.sha256_text(
        core.canonical_json(
            {
                "version": VERSION,
                "edges_sha256": core.sha256_text(EDGES.read_text(encoding="utf-8")),
                "backend": args.backend,
                "reader": args.reader_model,
                "judge": args.judge_model,
                "judge_prompt": JUDGE_PROMPT,
                "n_runs": N_RUNS,
            }
        )
    )


def state_path(state_dir: Path, edge_key: str) -> Path:
    return state_dir / f"{core.sha256_text(edge_key)}.json"


def execute_edge(
    row: dict[str, Any], arm_contexts: dict[str, list[dict[str, Any]]],
    client: Any, args: argparse.Namespace, state_dir: Path, proto_hash: str,
) -> dict[str, Any]:
    edge_key = key(row)
    path = state_path(state_dir, edge_key)
    state = core.load_case_state(path)
    if state is None:
        state = {
            "key": edge_key,
            "protocol_version": VERSION,
            "protocol_hash": proto_hash,
            "dataset": row["dataset"],
            "qid": row["qid"],
            "confuser_id": row["confuser_id"],
            "question": row["question"],
            "gold": row["gold"],
            "runs": {arm: [] for arm in ARMS},
            "status": "pending",
        }
        core.atomic_write_json(path, state)
    elif state.get("protocol_hash") != proto_hash:
        raise RuntimeError(f"resume protocol mismatch for {edge_key}")
    for arm in ARMS:
        while len([value for value in state["runs"][arm] if value.get("status") == "ok"]) < N_RUNS:
            pass_index = len(state["runs"][arm]) + 1
            if args.backend == "local":
                value = run_pass_local(row, arm_contexts[arm], arm, pass_index, client, args)
            else:
                value = run_pass_hosted(row, arm_contexts[arm], pass_index, client, args)
            state["runs"][arm].append(value)
            core.atomic_write_json(path, state)
            if value.get("status") != "ok" and len(state["runs"][arm]) >= N_RUNS + 5:
                break
    state["status"] = (
        "complete"
        if all(
            len([value for value in state["runs"][arm] if value.get("status") == "ok"]) >= N_RUNS
            for arm in ARMS
        )
        else "partial"
    )
    core.atomic_write_json(path, state)
    return state


def summarize(
    edges: list[dict[str, Any]], states: list[dict[str, Any]],
    args: argparse.Namespace, proto_hash: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    state_by_key = {row["key"]: row for row in states}
    combined = []
    for edge in edges:
        edge_key = key(edge)
        state = state_by_key.get(edge_key)
        if state is None:
            continue
        arms = {}
        for arm in ARMS:
            arms[arm] = [
                bool(value["correct"]) for value in state["runs"][arm] if value.get("status") == "ok"
            ][:N_RUNS]
        combined.append(
            {
                "key": edge_key,
                "dataset": edge["dataset"],
                "qid": edge["qid"],
                "confuser_id": edge["confuser_id"],
                **arms,
            }
        )
    complete = [row for row in combined if all(len(row[arm]) == N_RUNS for arm in ARMS)]
    full_wrong = [N_RUNS - sum(row["full"]) for row in complete]
    deletion_correct = [sum(row["delete_conf"]) for row in complete]
    random_correct = [sum(row["delete_random"]) for row in complete]
    # Screen rule, frozen from the legacy calibration: selection on the first
    # five runs, validation on the fresh second five.
    first = [sum(row["full"][:5]) <= 1 and sum(row["delete_conf"][:5]) >= 4 for row in complete]
    second = [sum(row["full"][5:]) <= 1 and sum(row["delete_conf"][5:]) >= 4 for row in complete]
    ten = [sum(row["full"]) <= 2 and sum(row["delete_conf"]) >= 8 for row in complete]
    selected = [row for row, flag in zip(complete, first) if flag]
    selected_second = sum(
        1 for row, a, b in zip(complete, first, second) if a and b
    )
    unselected = [row for row, flag in zip(complete, first) if not flag]
    false_alarm = sum(
        1 for row, a, b in zip(complete, first, second) if (not a) and b
    )
    # Single-rerun analogues of the legacy 80.4% / 46-181 numbers: the first
    # run reproduces the confusion state; the first diagnosed deletion recovers.
    first_run_confused = [row for row in complete if not row["full"][0]]
    first_run_recovered = [row for row in first_run_confused if row["delete_conf"][0]]
    stable_confused_2of2 = [row for row in complete if not row["full"][0] and not row["full"][1]]
    per_edge_difference = [
        (sum(row["delete_conf"]) - sum(row["delete_random"])) / N_RUNS for row in complete
    ]
    positive = sum(value > 0 for value in per_edge_difference)
    negative = sum(value < 0 for value in per_edge_difference)
    distribution = Counter(f"{value}/{N_RUNS}" for value in full_wrong)
    held_out_selected = (
        float(np.mean([sum(row["delete_conf"][5:]) / 5 for row in selected])) if selected else None
    )
    report = {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "backend": args.backend,
        "models": {"reader": args.reader_model, "judge": args.judge_model},
        "n_edges": len(combined),
        "n_complete": len(complete),
        "runs_per_arm": N_RUNS,
        "mean_empirical_P_confused_full": float(np.mean(np.asarray(full_wrong) / N_RUNS)) if complete else None,
        "mean_empirical_P_correct_delete_conf": float(np.mean(np.asarray(deletion_correct) / N_RUNS)) if complete else None,
        "mean_empirical_P_correct_delete_random": float(np.mean(np.asarray(random_correct) / N_RUNS)) if complete else None,
        "confusion_count_distribution": dict(sorted(distribution.items())),
        "single_rerun_analogue": {
            "state_reproduced_first_run": len(first_run_confused),
            "state_reproduced_rate": len(first_run_confused) / len(complete) if complete else None,
            "same_removal_recovers_first_run": len(first_run_recovered),
            "stable_confused_first_two_runs": len(stable_confused_2of2),
        },
        "screen": {
            "rule": ">=4/5 full-context failures AND >=4/5 diagnosed-deletion recoveries (first five runs)",
            "selected_first_5": int(sum(first)),
            "selection_rate": float(sum(first)) / len(complete) if complete else None,
            "selected_second_5": int(sum(second)),
            "replication_precision_second_five": {
                "k": int(selected_second),
                "n": int(sum(first)),
                "rate": (selected_second / sum(first)) if sum(first) else None,
                "wilson95": wilson_interval(selected_second, sum(first)) if sum(first) else None,
            },
            "false_alarm_unselected_replicating": {"k": int(false_alarm), "n": len(unselected)},
            "kappa_first_vs_second": cohen_kappa(first, second) if complete else None,
            "ten_run_criterion_8_of_10_both_arms": int(sum(ten)),
            "held_out_delete_recovery_selected_mean_second5": held_out_selected,
        },
        "diagnosed_vs_random_deletion": {
            "mean_accuracy_difference": float(np.mean(per_edge_difference)) if complete else None,
            "query_cluster_bootstrap_95": query_cluster_bootstrap_difference(complete) if complete else None,
            "per_edge_positive": positive,
            "per_edge_negative": negative,
            "per_edge_ties": len(per_edge_difference) - positive - negative,
            "per_edge_exact_sign_p": exact_sign_test(positive, negative),
        },
        "wilson_interval_width_by_prefix_runs": {
            str(n): {
                "median": float(np.median([wilson_width(sum(row["full"][:n]), n) for row in complete])),
            }
            for n in (2, 5, 10)
        } if complete else {},
        "api_key_persisted": False,
    }
    return complete, report


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--backend", choices=("hosted", "local"), required=True)
    value.add_argument("--dry-run", action="store_true")
    value.add_argument("--summarize-only", action="store_true")
    value.add_argument("--out", type=Path, required=True)
    value.add_argument("--workers", type=int, default=24)
    value.add_argument("--reader-model", default=None)
    value.add_argument("--judge-model", default=None)
    value.add_argument("--judge-attempts", type=int, default=2)
    value.add_argument("--network-retries", type=int, default=4)
    value.add_argument("--timeout", type=int, default=180)
    value.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", ""))
    value.add_argument("--proxy", default=os.environ.get("https_proxy") or "")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.backend == "local":
        args.reader_model = args.reader_model or local.READER_MODEL
        args.judge_model = args.judge_model or local.JUDGE_MODEL
        args.workers = min(args.workers, 32)
    else:
        args.reader_model = args.reader_model or "gemini-2.5-flash"
        args.judge_model = args.judge_model or core.DEFAULT_JUDGE
    edges = core.read_jsonl(EDGES)
    if len(edges) != 225:
        raise RuntimeError(f"expected 225 edges, got {len(edges)}")
    arm_contexts = contexts(edges)
    proto_hash = protocol_hash(args)
    audit = {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "backend": args.backend,
        "models": {"reader": args.reader_model, "judge": args.judge_model},
        "edges": len(edges),
        "runs_per_arm": N_RUNS,
        "arms": list(ARMS),
        "planned_reader_judge_pairs": len(edges) * len(ARMS) * N_RUNS,
        "mode": "dry-run" if args.dry_run else "summarize-only" if args.summarize_only else "run",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    core.atomic_write_json(args.out / "input_audit.json", audit)
    if args.dry_run:
        print(json.dumps(audit, indent=2))
        return 0
    state_dir = args.out / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        if args.backend == "local":
            client: Any = local.LocalClient(timeout=args.timeout * 5, retries=args.network_retries)
        else:
            if not os.environ.get("OPENAI_API_KEY"):
                raise RuntimeError("OPENAI_API_KEY is required")
            client = core.ChatClient(args)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(execute_edge, row, arm_contexts[key(row)], client, args, state_dir, proto_hash)
                for row in edges
            ]
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                future.result()
                if index % 15 == 0 or index == len(futures):
                    core.log(f"screen chain [{args.backend}] progress {index}/{len(futures)}")
    states = [core.load_case_state(state_path(state_dir, key(row))) for row in edges]
    materialized = [row for row in states if row is not None]
    combined, report = summarize(edges, materialized, args, proto_hash)
    core.atomic_write_text(
        args.out / "per_edge_10run.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in combined),
    )
    core.atomic_write_json(args.out / "report.json", report)
    print(json.dumps(core.compact_long_string_lists(report), indent=1))
    return 0 if report["n_complete"] == len(edges) else 1


if __name__ == "__main__":
    raise SystemExit(main())
