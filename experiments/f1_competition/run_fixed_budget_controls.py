#!/usr/bin/env python3
"""Run the frozen fixed-length, fixed-position semantic-competition control.

Within each trial block, all five conditions contain the same number of slots,
the same whitespace-token budget per slot, and the same evidence positions.
Only the number of candidate slots containing their real text changes.  The
remaining candidate slots contain an equally long sequence of ``x`` tokens.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_prep import freeze_evidence_chain as freeze
from experiments import hosted_core as core


MANIFEST = ROOT / "data_frozen/evidence_chain/fixed_budget_controls.jsonl"
PROTOCOL = ROOT / "data_frozen/evidence_chain/protocol.json"
DEFAULT_OUT = ROOT / "results/experiments/fixed_budget_controls"
VERSION = "fixed-budget-controls-v1"


def load_queries() -> dict[tuple[str, str], dict[str, Any]]:
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for spec in freeze.DATASET_SPECS:
        for row in freeze.read_json(spec["processed"] / "queries.json"):
            result[(spec["dataset"], str(row["question_id"]))] = row
    return result


def load_records() -> dict[tuple[str, str], dict[str, Any]]:
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for spec in freeze.DATASET_SPECS:
        for cached in freeze.read_jsonl(spec["context"]):
            for row in cached.get("entries", []):
                result[(spec["dataset"], core.entry_id(row))] = row
    return result


def load_blocks() -> list[dict[str, Any]]:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    expected = protocol["manifest_sha256"]["fixed_budget_controls"]
    actual = core.sha256_text(MANIFEST.read_text(encoding="utf-8"))
    if actual != expected:
        raise RuntimeError(f"control manifest hash changed: {actual} != {expected}")
    rows = freeze.read_jsonl(MANIFEST)
    if len(rows) != 384:
        raise RuntimeError(f"expected 384 trial blocks, got {len(rows)}")
    return rows


def context_text(entries: list[dict[str, Any]]) -> str:
    parts = []
    for index, row in enumerate(entries, 1):
        timestamp = str(row.get("timestamp", ""))
        suffix = f" ({timestamp})" if timestamp else ""
        parts.append(f"[{index}]{suffix} {str(row.get('text', '')).strip()}")
    return "\n\n".join(parts)


def run_pass(
    question: str,
    gold: str,
    entries: list[dict[str, Any]],
    pass_index: int,
    client: core.ChatClient,
    args: argparse.Namespace,
) -> dict[str, Any]:
    result: dict[str, Any] = {"pass": pass_index, "status": "error", "correct": None}
    try:
        user = core.READER_USR.replace("{context}", context_text(entries)).replace(
            "{question}", question
        )
        reader = client.chat(
            [{"role": "system", "content": core.READER_SYS}, {"role": "user", "content": user}],
            args.reader_model,
        )
        result["reader_answer"] = reader["content"]
        result["reader_call"] = {key: value for key, value in reader.items() if key != "content"}
        prompt = (
            core.JUDGE_PROMPT.replace("{question}", question)
            .replace("{gold}", gold)
            .replace("{answer}", reader["content"])
        )
        attempts = []
        for semantic_attempt in range(1, args.judge_attempts + 1):
            judge = client.chat([{"role": "user", "content": prompt}], args.judge_model)
            try:
                correct = core.parse_judge(judge["content"])
            except ValueError as exc:
                attempts.append({**judge, "semantic_attempt": semantic_attempt, "error": str(exc)})
                continue
            attempts.append({**judge, "semantic_attempt": semantic_attempt, "parsed_correct": correct})
            result.update(
                {
                    "status": "ok",
                    "correct": correct,
                    "judge_raw": judge["content"],
                    "judge_attempts": attempts,
                }
            )
            return result
        result["error"] = "judge response remains ambiguous"
        result["judge_attempts"] = attempts
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {str(exc)[:700]}"
    return result


def exact_record(
    records: dict[tuple[str, str], dict[str, Any]], dataset: str, descriptor: dict[str, Any]
) -> dict[str, Any]:
    key = (dataset, str(descriptor["entry_id"]))
    if key not in records:
        raise RuntimeError(f"record absent from frozen cache: {key}")
    row = dict(records[key])
    if core.source_variant_sha256(row) != descriptor["source_variant_sha256"]:
        raise RuntimeError(f"source hash changed for {key}")
    return row


def active_candidate_ids(block: dict[str, Any], count: int) -> set[str]:
    candidates = [row for row in block["slot_plan"] if row["slot_type"] == "candidate"]
    ordered = sorted(
        candidates,
        key=lambda row: freeze.stable_key(
            freeze.VERSION,
            block["case_id"],
            block["permutation"],
            "candidate",
            row["entry_id"],
        ),
    )
    return {str(row["entry_id"]) for row in ordered[:count]}


def build_condition(
    block: dict[str, Any], count: int, records: dict[tuple[str, str], dict[str, Any]]
) -> list[dict[str, Any]]:
    active = active_candidate_ids(block, count)
    result = []
    for descriptor in block["slot_plan"]:
        row = exact_record(records, block["dataset"], descriptor)
        if descriptor["slot_type"] == "candidate" and descriptor["entry_id"] not in active:
            words = max(1, int(descriptor["word_count"]))
            row["text"] = " ".join(["x"] * words)
            row["neutral_placeholder"] = True
        result.append(row)
    return result


def state_path(state_dir: Path, block_id: str) -> Path:
    return state_dir / f"{core.sha256_text(block_id)}.json"


def protocol_hash(args: argparse.Namespace) -> str:
    value = {
        "version": VERSION,
        "manifest_sha256": core.sha256_text(MANIFEST.read_text(encoding="utf-8")),
        "reader": args.reader_model,
        "judge": args.judge_model,
        "reader_system": core.READER_SYS,
        "reader_user": core.READER_USR,
        "judge_prompt": core.JUDGE_PROMPT,
        "passes": 2,
        "neutral_token": "x",
        "seed": args.seed,
    }
    return core.sha256_text(core.canonical_json(value))


def execute_block(
    block: dict[str, Any],
    queries: dict[tuple[str, str], dict[str, Any]],
    records: dict[tuple[str, str], dict[str, Any]],
    client: core.ChatClient,
    args: argparse.Namespace,
    state_dir: Path,
    proto_hash: str,
) -> dict[str, Any]:
    query = queries[(block["dataset"], block["qid"])]
    question = str(query["question"])
    gold = str(query["gold"])
    path = state_path(state_dir, block["trial_block_id"])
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
    for count in block["semantic_counts"]:
        name = str(count)
        if state["conditions"].get(name, {}).get("status") == "ok":
            continue
        entries = build_condition(block, int(count), records)
        passes = [run_pass(question, gold, entries, p, client, args) for p in (1, 2)]
        ok = all(row["status"] == "ok" for row in passes)
        state["conditions"][name] = {
            "semantic_count": int(count),
            "status": "ok" if ok else "error",
            "stable_correct": all(bool(row["correct"]) for row in passes) if ok else None,
            "passes": passes,
            "context_ids": [core.entry_id(row) for row in entries],
            "context_text_sha256": core.sha256_text(context_text(entries)),
            "slot_word_counts": [len(str(row.get("text", "")).split()) for row in entries],
        }
        state["status"] = (
            "complete"
            if all(state["conditions"].get(str(value), {}).get("status") == "ok" for value in block["semantic_counts"])
            else "partial"
        )
        core.atomic_write_json(path, state)
    return state


def exact_mcnemar(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    n10 = sum(a and not b for a, b in pairs)
    n01 = sum((not a) and b for a, b in pairs)
    n = n10 + n01
    p = 1.0 if n == 0 else min(
        1.0, 2 * sum(math.comb(n, k) for k in range(min(n10, n01) + 1)) / (2**n)
    )
    return {"n": len(pairs), "n10": n10, "n01": n01, "p_exact": p}


def add_holm_adjustment(tests: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Add step-down Holm-adjusted p-values to the four frozen contrasts."""
    names = list(tests)
    order = sorted(names, key=lambda name: float(tests[name]["p_exact"]))
    running = 0.0
    adjusted: dict[str, float] = {}
    for rank, name in enumerate(order):
        candidate = min(1.0, (len(order) - rank) * float(tests[name]["p_exact"]))
        running = max(running, candidate)
        adjusted[name] = running
    return {
        name: {**test, "p_holm": adjusted[name], "holm_family_size": len(order)}
        for name, test in tests.items()
    }


def summarize(rows: list[dict[str, Any]], args: argparse.Namespace, proto_hash: str) -> dict[str, Any]:
    by_count: dict[int, list[bool]] = defaultdict(list)
    pass_rows: list[dict[str, Any]] = []
    for row in rows:
        for name, condition in row["conditions"].items():
            if condition.get("status") != "ok":
                continue
            count = int(name)
            by_count[count].append(bool(condition["stable_correct"]))
            for value in condition["passes"]:
                pass_rows.append(
                    {
                        "case_id": row["case_id"],
                        "dataset": row["dataset"],
                        "permutation": row["permutation"],
                        "semantic_count": count,
                        "correct": int(bool(value["correct"])),
                    }
                )
    rates = {
        str(count): {"n": len(values), "correct": sum(values), "rate": sum(values) / len(values)}
        for count, values in sorted(by_count.items())
    }
    pairwise = {}
    for count in (1, 2, 4, 8):
        pairs = []
        for row in rows:
            left = row["conditions"].get("0", {})
            right = row["conditions"].get(str(count), {})
            if left.get("status") == "ok" and right.get("status") == "ok":
                pairs.append((bool(left["stable_correct"]), bool(right["stable_correct"])))
        pairwise[f"0_vs_{count}"] = exact_mcnemar(pairs)
    pairwise = add_holm_adjustment(pairwise)
    model: dict[str, Any]
    try:
        import pandas as pd
        import statsmodels.api as sm
        import statsmodels.formula.api as smf

        frame = pd.DataFrame(pass_rows)
        fit = smf.gee(
            "correct ~ semantic_count + C(permutation) + C(dataset) + semantic_count:C(dataset)",
            groups="case_id",
            data=frame,
            family=sm.families.Binomial(),
            cov_struct=sm.cov_struct.Exchangeable(),
        ).fit()
        model = {
            "formula": "correct ~ semantic_count + C(permutation) + C(dataset) + semantic_count:C(dataset)",
            "n_observations": int(fit.nobs),
            "parameters": {name: float(value) for name, value in fit.params.items()},
            "standard_errors": {name: float(value) for name, value in fit.bse.items()},
            "p_values": {name: float(value) for name, value in fit.pvalues.items()},
            "confidence_intervals": {
                name: [float(low), float(high)]
                for name, (low, high) in fit.conf_int().iterrows()
            },
        }
    except Exception as exc:
        model = {"error": f"{type(exc).__name__}: {exc}"}
    return {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "models": {"reader": args.reader_model, "judge": args.judge_model},
        "n_blocks": len(rows),
        "n_complete": sum(row.get("status") == "complete" for row in rows),
        "stable_rates": rates,
        "paired_against_zero": pairwise,
        "gee_pass_level": model,
        "api_key_persisted": False,
    }


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--dry-run", action="store_true")
    value.add_argument("--summarize-only", action="store_true", help="rebuild reports from persisted state without API calls")
    value.add_argument("--out", type=Path, default=DEFAULT_OUT)
    value.add_argument("--workers", type=int, default=24)
    value.add_argument("--seed", type=int, default=13)
    value.add_argument("--reader-model", default=core.DEFAULT_READER)
    value.add_argument("--judge-model", default=core.DEFAULT_JUDGE)
    value.add_argument("--judge-attempts", type=int, default=2)
    value.add_argument("--network-retries", type=int, default=4)
    value.add_argument("--timeout", type=int, default=120)
    value.add_argument("--base-url", default=core.DEFAULT_BASE_URL)
    value.add_argument("--proxy", default=os.environ.get("https_proxy") or "")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    for name in ("workers", "judge_attempts", "network_retries", "timeout"):
        if getattr(args, name) < 1:
            raise RuntimeError(f"--{name.replace('_', '-')} must be positive")
    blocks = load_blocks()
    queries = load_queries()
    records = load_records()
    proto_hash = protocol_hash(args)
    audit = {
        "protocol_version": VERSION,
        "blocks": len(blocks),
        "queries": len({row["case_id"] for row in blocks}),
        "conditions": list(blocks[0]["semantic_counts"]),
        "planned_reader_judge_pairs": len(blocks) * len(blocks[0]["semantic_counts"]) * 2,
        "mode": "dry-run" if args.dry_run else "summarize-only" if args.summarize_only else "run",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    audit_path = args.out / "input_audit.json"
    if not args.summarize_only or not audit_path.exists():
        core.atomic_write_json(audit_path, audit)
    if args.dry_run:
        print(json.dumps(audit, indent=2))
        return 0
    if args.summarize_only:
        state_dir = args.out / "state"
        rows = [core.load_case_state(state_path(state_dir, row["trial_block_id"])) for row in blocks]
        materialized = [row for row in rows if row is not None]
        core.atomic_write_text(
            args.out / "per_block.jsonl",
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in materialized),
        )
        report = summarize(materialized, args, proto_hash)
        core.atomic_write_json(args.out / "report.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["n_complete"] == len(blocks) else 1
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required")
    state_dir = args.out / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    client = core.ChatClient(args)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(execute_block, row, queries, records, client, args, state_dir, proto_hash)
            for row in blocks
        ]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            future.result()
            if index % 25 == 0 or index == len(futures):
                core.log(f"fixed-budget progress {index}/{len(futures)}")
    rows = [core.load_case_state(state_path(state_dir, row["trial_block_id"])) for row in blocks]
    materialized = [row for row in rows if row is not None]
    core.atomic_write_text(
        args.out / "per_block.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in materialized),
    )
    report = summarize(materialized, args, proto_hash)
    core.atomic_write_json(args.out / "report.json", report)
    return 0 if report["n_complete"] == len(blocks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
