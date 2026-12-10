#!/usr/bin/env python3
"""Run all constructed intervention arms in one random-order protocol.

The 300 traps, one deterministic permutation per trap, prompts, models, and
precomputed query-blind enrichment map are hashed before calls.  Deletion uses
a one-pass leave-one-out screen within this same randomized protocol.  Every
reported target and preservation verdict then uses the same two-pass reader
and judge rule.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import sys
import zlib
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core


DATA = ROOT / "data/suite_llm_closed_hard_v3"
TRAPS = DATA / "selected_traps.jsonl"
STORE = DATA / "store.jsonl"
ENRICH_MAPS = ROOT / "data_frozen/enrichment/enrich_maps.jsonl"
DEFAULT_OUT = ROOT / "results/experiments/unified_random_order_suite"
VERSION = "unified-random-order-suite-v1"
ARMS = ("no_edit", "deletion", "selection", "append", "enrich", "cas")
APPEND_SYSTEM = "You write a short distinguishing tag for each memory record. Output only JSON."
APPEND_TEMPLATE = (
    "For EACH record, write a concise tag (at most 15 words) stating its specific entity, event, "
    "explicit time, and scope. Add no new facts beyond the record and its date, and do not answer "
    "any question.\n\nRecords:\n{records}\n\n"
    'Output JSON: {"tags":["...", "..."]}, one tag per record in the same order.'
)


def inputs() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, str]]]:
    traps = core.read_jsonl(TRAPS)
    store = {str(row["entry_id"]): row for row in core.read_jsonl(STORE)}
    maps: dict[str, dict[str, str]] = {}
    for row in core.read_jsonl(ENRICH_MAPS):
        cid = str(row["cluster_id"])
        if cid in maps:
            raise RuntimeError(f"duplicate enrichment map for {cid}")
        maps[cid] = {str(key): str(value) for key, value in row["indep"].items()}
    if len(traps) != 300 or len(maps) != 300:
        raise RuntimeError(f"expected 300 traps/maps, got {len(traps)}/{len(maps)}")
    for trap in traps:
        cid = str(trap["cluster_id"])
        ids = [trap["target_id"], *trap["confuser_ids"], *trap.get("filler_ids", [])]
        if any(str(value) not in store for value in ids):
            raise RuntimeError(f"missing store row for {cid}")
        if set(map(str, ids)) != set(maps[cid]):
            raise RuntimeError(f"enrichment map does not match trap records for {cid}")
    return traps, store, maps


def ordered_ids(trap: dict[str, Any]) -> list[str]:
    ids = [str(trap["target_id"]), *map(str, trap["confuser_ids"]), *map(str, trap.get("filler_ids", []))]
    random.Random(zlib.crc32(str(trap["cluster_id"]).encode("utf-8")) & 0xFFFF).shuffle(ids)
    return ids


def materialize_manifest(
    out: Path, traps: list[dict[str, Any]], store: dict[str, dict[str, Any]], maps: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], str]:
    rows = []
    for trap in traps:
        cid = str(trap["cluster_id"])
        order = ordered_ids(trap)
        rows.append(
            {
                "cluster_id": cid,
                "group": trap["group"],
                "order": order,
                "order_hash": core.sha256_text(core.canonical_json(order)),
                "target_id": str(trap["target_id"]),
                "confuser_ids": list(map(str, trap["confuser_ids"])),
                "filler_ids": list(map(str, trap.get("filler_ids", []))),
                "q_T": trap["q_T"],
                "q_C": trap["q_C"],
                "raw_context": [store[value] for value in order],
                "enriched_context": [{**store[value], "text": maps[cid][value]} for value in order],
            }
        )
    path = out / "frozen_manifest.jsonl"
    serialized = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if path.exists() and path.read_text(encoding="utf-8") != serialized:
        raise RuntimeError("existing unified random-order manifest changed")
    if not path.exists():
        core.atomic_write_text(path, serialized)
    return rows, core.sha256_text(path.read_text(encoding="utf-8"))


def load_frozen_manifest(out: Path) -> tuple[list[dict[str, Any]], str]:
    """Load the persisted manifest for an offline report rebuild."""
    path = out / "frozen_manifest.jsonl"
    if not path.exists():
        raise RuntimeError(f"summarize-only requires the persisted manifest: {path}")
    rows = core.read_jsonl(path)
    if len(rows) != 300:
        raise RuntimeError(f"expected 300 frozen manifest rows, got {len(rows)}")
    return rows, core.sha256_text(path.read_text(encoding="utf-8"))


def protocol_hash(args: argparse.Namespace, manifest_hash: str) -> str:
    return core.sha256_text(
        core.canonical_json(
            {
                "version": VERSION,
                "manifest_sha256": manifest_hash,
                "arms": ARMS,
                "reader": args.reader_model,
                "judge": args.judge_model,
                "selector": args.selector_model,
                "generator": args.generator_model,
                "reader_system": core.READER_SYS,
                "reader_user": core.READER_USR,
                "judge_prompt": core.JUDGE_PROMPT,
                "selector_system": core.SELECTOR_SYS,
                "selector_template": core.SELECTOR_TEMPLATE,
                "append_system": APPEND_SYSTEM,
                "append_template": APPEND_TEMPLATE,
                "passes": 2,
                "loo_passes": 1,
            }
        )
    )


def generate_tags(case: dict[str, Any], client: core.ChatClient, args: argparse.Namespace) -> dict[str, Any]:
    listing = "\n".join(
        f"[{index}] {str(row.get('text', '')).strip()}"
        for index, row in enumerate(case["raw_context"], 1)
    )
    prompt = APPEND_TEMPLATE.replace("{records}", listing)
    attempts = []
    for attempt in range(1, args.enrich_attempts + 1):
        try:
            response = client.chat(
                [{"role": "system", "content": APPEND_SYSTEM}, {"role": "user", "content": prompt}],
                args.generator_model,
                json_mode=True,
            )
            match = re.search(r"\{.*\}", response["content"], re.DOTALL)
            value = json.loads(match.group(0) if match else response["content"])
            tags = value.get("tags")
            if not isinstance(tags, list) or len(tags) != len(case["raw_context"]):
                raise ValueError("tag list has wrong length")
            tags = [str(tag).strip() for tag in tags]
            attempts.append({**response, "content": response["content"], "attempt": attempt, "status": "ok"})
            return {"status": "ok", "tags": tags, "attempts": attempts}
        except Exception as exc:
            attempts.append({"attempt": attempt, "status": "error", "error": f"{type(exc).__name__}: {str(exc)[:500]}"})
    return {"status": "error", "tags": None, "attempts": attempts}


def with_tags(entries: list[dict[str, Any]], tags: list[str]) -> list[dict[str, Any]]:
    return [
        {**row, "text": str(row["text"]) + (f" [note: {tag}]" if tag else "")}
        for row, tag in zip(entries, tags)
    ]


def state_path(state_dir: Path, cid: str) -> Path:
    return state_dir / f"{core.sha256_text(cid)}.json"


def execute_case(
    case: dict[str, Any], client: core.ChatClient, args: argparse.Namespace,
    state_dir: Path, proto_hash: str,
) -> dict[str, Any]:
    cid = case["cluster_id"]
    path = state_path(state_dir, cid)
    state = core.load_case_state(path)
    if state is None:
        state = {
            "cluster_id": cid,
            "group": case["group"],
            "protocol_version": VERSION,
            "protocol_hash": proto_hash,
            "order": case["order"],
            "order_hash": case["order_hash"],
            "append": None,
            "loo": {},
            "deleted_ids": None,
            "arms": {},
            "status": "pending",
        }
        core.atomic_write_json(path, state)
    elif state.get("protocol_hash") != proto_hash or state.get("order_hash") != case["order_hash"]:
        raise RuntimeError(f"resume mismatch for {cid}")
    if not isinstance(state.get("append"), dict) or state["append"].get("status") != "ok":
        state["append"] = generate_tags(case, client, args)
        core.atomic_write_json(path, state)
    if state["append"].get("status") != "ok":
        state["status"] = "partial"
        core.atomic_write_json(path, state)
        return state
    if state.get("deleted_ids") is None:
        for confuser in case["confuser_ids"]:
            if state["loo"].get(confuser, {}).get("status") == "ok":
                continue
            entries = [row for row in case["raw_context"] if core.entry_id(row) != confuser]
            state["loo"][confuser] = core.run_reader_judge_pass(
                case["q_T"]["question"], case["q_T"]["gold"], entries, client, args, 0
            )
            core.atomic_write_json(path, state)
        recovering = [key for key, value in state["loo"].items() if value.get("status") == "ok" and value.get("correct")]
        state["deleted_ids"] = recovering if recovering else list(case["confuser_ids"])
        core.atomic_write_json(path, state)
    raw = case["raw_context"]
    enriched = case["enriched_context"]
    appended = with_tags(raw, state["append"]["tags"])
    deletion = [row for row in raw if core.entry_id(row) not in set(state["deleted_ids"])]
    arm_order = core.stable_arm_order(cid, ARMS, args.seed)
    for arm in arm_order:
        if all(state["arms"].get(arm, {}).get(kind, {}).get("status") == "ok" for kind in ("q_T", "q_C")):
            continue
        arm_state = state["arms"].setdefault(arm, {})
        for kind in ("q_T", "q_C"):
            if arm_state.get(kind, {}).get("status") == "ok":
                continue
            question = case[kind]["question"]
            gold = case[kind]["gold"]
            selector = None
            if arm == "no_edit":
                entries = raw
            elif arm == "deletion":
                entries = deletion
            elif arm == "selection":
                entries, selector = core.run_selector(question, raw, client, args)
            elif arm == "append":
                entries = appended
            elif arm == "enrich":
                entries = enriched
            elif arm == "cas":
                entries, selector = core.run_selector(question, enriched, client, args)
            else:
                raise RuntimeError(arm)
            result = core.run_reader_judge_arm(question, gold, entries, client, args)
            if selector is not None:
                result["selector"] = selector
            arm_state[kind] = result
            core.atomic_write_json(path, state)
    state["status"] = (
        "complete"
        if all(state["arms"].get(arm, {}).get(kind, {}).get("status") == "ok" for arm in ARMS for kind in ("q_T", "q_C"))
        else "partial"
    )
    core.atomic_write_json(path, state)
    return state


def exact_mcnemar(rows: list[dict[str, Any]], left: str, right: str, kind: str) -> dict[str, Any]:
    pairs = []
    for row in rows:
        a = row["arms"][left][kind]
        b = row["arms"][right][kind]
        if a.get("status") == "ok" and b.get("status") == "ok":
            pairs.append((bool(a["correct"]), bool(b["correct"])))
    n10 = sum(a and not b for a, b in pairs)
    n01 = sum((not a) and b for a, b in pairs)
    n = n10 + n01
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, value) for value in range(min(n10, n01) + 1)) / (2**n))
    return {"left": left, "right": right, "kind": kind, "n": len(pairs), "n10": n10, "n01": n01, "p_exact": p}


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


def summarize(rows: list[dict[str, Any]], args: argparse.Namespace, proto_hash: str, manifest_hash: str) -> dict[str, Any]:
    complete = [row for row in rows if row.get("status") == "complete"]
    arms = {}
    for arm in ARMS:
        target = [bool(row["arms"][arm]["q_T"]["correct"]) for row in complete]
        probe = [bool(row["arms"][arm]["q_C"]["correct"]) for row in complete]
        baseline = [bool(row["arms"]["no_edit"]["q_T"]["correct"]) for row in complete]
        arms[arm] = {
            "n": len(target),
            "target_correct": sum(target),
            "target_accuracy": sum(target) / len(target),
            "probe_correct": sum(probe),
            "probe_accuracy": sum(probe) / len(probe),
            "baseline_wrong_to_correct": sum(not before and after for before, after in zip(baseline, target)),
            "baseline_correct_to_wrong": sum(before and not after for before, after in zip(baseline, target)),
        }
    comparisons = add_holm_adjustment([
        exact_mcnemar(complete, left, right, "q_T")
        for left, right in (
            ("selection", "no_edit"), ("append", "no_edit"), ("enrich", "no_edit"),
            ("cas", "no_edit"), ("cas", "selection"), ("cas", "enrich"),
            ("deletion", "cas"),
        )
    ])
    return {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "manifest_sha256": manifest_hash,
        "models": {
            "reader": args.reader_model, "judge": args.judge_model,
            "selector": args.selector_model, "append_generator": args.generator_model,
            "enrichment_generator": "gpt-5.4-mini (frozen independent per-record map)",
        },
        "n": len(rows),
        "n_complete": len(complete),
        "random_order": True,
        "shared_reader_judge_prompt_and_two_pass_rule": True,
        "deletion_rule": "one-pass randomized-context LOO; delete recovering confusers, or all known confusers if none recover",
        "arms": arms,
        "paired_target_comparisons": comparisons,
        "deleted_count_distribution": dict(sorted(Counter(str(len(row["deleted_ids"])) for row in complete).items())),
        "api_key_persisted": False,
    }


def validate_persisted_protocol(rows: list[dict[str, Any]], expected_hash: str) -> None:
    """Prevent summarize-only from assigning CLI metadata to incompatible state."""
    observed = Counter(str(row.get("protocol_hash", "")) for row in rows)
    if observed != Counter({expected_hash: len(rows)}):
        detail = ", ".join(f"{key or '<missing>'}: {count}" for key, count in sorted(observed.items()))
        raise RuntimeError(
            "persisted state does not match the requested protocol; "
            f"expected {expected_hash} for all {len(rows)} rows, observed {{{detail}}}. "
            "Pass the exact model/configuration overrides used for the stored run."
        )


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--freeze-only", action="store_true")
    value.add_argument("--dry-run", action="store_true")
    value.add_argument("--summarize-only", action="store_true", help="rebuild reports from persisted state without API calls")
    value.add_argument("--out", type=Path, default=DEFAULT_OUT)
    value.add_argument("--workers", type=int, default=20)
    value.add_argument("--seed", type=int, default=13)
    value.add_argument("--reader-model", default="gpt-4o-mini")
    value.add_argument("--judge-model", default="claude-haiku-4-5-20251001")
    value.add_argument("--selector-model", default="gpt-4.1-mini")
    value.add_argument("--generator-model", default="gpt-5.4-mini")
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
    args.out.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        manifest, manifest_hash = load_frozen_manifest(args.out)
    else:
        traps, store, maps = inputs()
        manifest, manifest_hash = materialize_manifest(args.out, traps, store, maps)
    proto_hash = protocol_hash(args, manifest_hash)
    audit = {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "manifest_sha256": manifest_hash,
        "n": len(manifest),
        "arms": list(ARMS),
        "models": {
            "reader": args.reader_model,
            "judge": args.judge_model,
            "selector": args.selector_model,
            "append_generator": args.generator_model,
        },
        "prompt_hashes": {
            "reader_system": core.sha256_text(core.READER_SYS),
            "reader_user": core.sha256_text(core.READER_USR),
            "judge": core.sha256_text(core.JUDGE_PROMPT),
            "selector_system": core.sha256_text(core.SELECTOR_SYS),
            "selector_template": core.sha256_text(core.SELECTOR_TEMPLATE),
            "append_system": core.sha256_text(APPEND_SYSTEM),
            "append_template": core.sha256_text(APPEND_TEMPLATE),
        },
        "planned_loo_reader_judge_pairs": sum(len(row["confuser_ids"]) for row in manifest),
        "planned_arm_reader_judge_pairs": len(manifest) * len(ARMS) * 2 * 2,
        "planned_selector_calls": len(manifest) * 4,
        "planned_append_calls": len(manifest),
        "mode": (
            "freeze-only" if args.freeze_only
            else "dry-run" if args.dry_run
            else "summarize-only" if args.summarize_only
            else "run"
        ),
    }
    audit_path = args.out / "input_audit.json"
    if not args.summarize_only or not audit_path.exists():
        core.atomic_write_json(audit_path, audit)
    if args.freeze_only or args.dry_run:
        print(json.dumps(audit, indent=2))
        return 0
    if args.summarize_only:
        state_dir = args.out / "state"
        rows = [core.load_case_state(state_path(state_dir, case["cluster_id"])) for case in manifest]
        materialized = [row for row in rows if row is not None]
        validate_persisted_protocol(materialized, proto_hash)
        core.atomic_write_text(
            args.out / "per_case.jsonl",
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in materialized),
        )
        report = summarize(materialized, args, proto_hash, manifest_hash)
        core.atomic_write_json(args.out / "report.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["n_complete"] == len(manifest) else 1
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required")
    client = core.ChatClient(args)
    state_dir = args.out / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(execute_case, case, client, args, state_dir, proto_hash) for case in manifest]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            future.result()
            if index % 20 == 0 or index == len(futures):
                core.log(f"unified random-order progress {index}/{len(futures)}")
    rows = [core.load_case_state(state_path(state_dir, case["cluster_id"])) for case in manifest]
    materialized = [row for row in rows if row is not None]
    core.atomic_write_text(args.out / "per_case.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in materialized))
    report = summarize(materialized, args, proto_hash, manifest_hash)
    core.atomic_write_json(args.out / "report.json", report)
    return 0 if report["n_complete"] == len(manifest) else 1


if __name__ == "__main__":
    raise SystemExit(main())
