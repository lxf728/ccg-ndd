#!/usr/bin/env python3
"""Offline audit of failure transfer and attribution transfer.

This script reads only frozen K=50 breadth states and reader-native screen
states.  It makes no model calls.

The two estimands are kept separate:

1. Failure transfer is overlap between stable-confusion query sets on the
   common frozen 876-query context file.
2. Attribution transfer is evaluated only on queries where both readers are
   stably confused.  Stage-A recovering records are compared directly.  A
   source reader's held-out-confirmed Stage-B certificates are also checked
   against the target reader's two-pass Stage-A recovery and, when available,
   the target reader's own held-out-confirmed certificate.

Stage A tests every non-evidence record and calls it recovering only when
deletion produces a correct answer in both passes.  Stage B applies the frozen
4/5 selection plus disjoint 4/5 held-out rule.  These remain deletion-based
behavioral quantities, not semantic-causation labels.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/experiments"
VERSION = "common-failure-transfer-audit-v1"
OUTPUT = RESULTS / "common_failure_transfer_audit.json"

READERS: tuple[dict[str, str], ...] = (
    {
        "id": "gemini_2_5_flash",
        "ktrend": "flash_ktrend",
        "per_case": "per_row.jsonl",
        "native": "native_screen_flash_v1",
    },
    {
        "id": "gpt_4o_mini",
        "ktrend": "ktrend_gpt4omini_v1",
        "per_case": "per_row.jsonl",
        "native": "native_screen_gpt4omini_v1",
    },
    {
        "id": "qwen3_8b",
        "ktrend": "open_ktrend",
        "per_case": "per_case.jsonl",
        "native": "native_screen_qwen_v1",
    },
    {
        "id": "llama_3_1_8b",
        "ktrend": "open_ktrend_llama_v1",
        "per_case": "per_case.jsonl",
        "native": "native_screen_llama_v1",
    },
    {
        "id": "ministral_8b",
        "ktrend": "open_ktrend_ministral_v1",
        "per_case": "per_case.jsonl",
        "native": "native_screen_ministral_v1",
    },
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_digest(paths: Iterable[Path], base: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(base)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def ok_passes(cell: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        value
        for value in cell.get("passes", [])
        if value.get("iso", {}).get("status") == "ok"
        and value.get("full", {}).get("status") == "ok"
    ]


def is_capability_ok(cell: dict[str, Any]) -> bool:
    passes = ok_passes(cell)
    return len(passes) >= 2 and all(bool(value["iso"]["correct"]) for value in passes[:2])


def is_stable_confusion(cell: dict[str, Any]) -> bool:
    passes = ok_passes(cell)
    return (
        len(passes) >= 2
        and all(bool(value["iso"]["correct"]) for value in passes[:2])
        and all(not bool(value["full"]["correct"]) for value in passes[:2])
        and all(
            value.get("recovery", {}).get("status") == "ok"
            and bool(value["recovery"]["correct"])
            for value in passes[:2]
        )
    )


def is_stable_full_correct(cell: dict[str, Any]) -> bool:
    passes = ok_passes(cell)
    return len(passes) >= 2 and all(bool(value["full"]["correct"]) for value in passes[:2])


def safe_ratio(k: int, n: int) -> float | None:
    return k / n if n else None


def jaccard(left: set[str], right: set[str]) -> float | None:
    union = left | right
    return len(left & right) / len(union) if union else None


def mean_or_none(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def median_or_none(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    mean_l = statistics.fmean(left)
    mean_r = statistics.fmean(right)
    centered_l = [value - mean_l for value in left]
    centered_r = [value - mean_r for value in right]
    denom = math.sqrt(
        sum(value * value for value in centered_l)
        * sum(value * value for value in centered_r)
    )
    if denom == 0:
        return None
    return sum(a * b for a, b in zip(centered_l, centered_r)) / denom


def average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while end < len(order) and values[order[end]] == values[order[cursor]]:
            end += 1
        rank = (cursor + 1 + end) / 2
        for index in order[cursor:end]:
            ranks[index] = rank
        cursor = end
    return ranks


def spearman(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    return pearson(average_ranks(left), average_ranks(right))


def load_state_map(native_dir: Path, stage: str) -> tuple[dict[str, dict[str, Any]], list[Path]]:
    paths = sorted((native_dir / "state").glob(f"{stage}_*.json"))
    states = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    return {str(state["case_id"]): state for state in states}, paths


def correct_runs(slot: dict[str, Any]) -> list[bool]:
    return [
        bool(value["correct"])
        for value in slot.get("runs", [])
        if value.get("status") == "ok"
    ][:10]


def stage_b_sets(state: dict[str, Any] | None) -> dict[str, Any]:
    if not state or state.get("status") != "complete":
        return {
            "complete": False,
            "tested": set(),
            "selected": set(),
            "confirmed": set(),
            "rates": {},
        }
    full = correct_runs(state["full"])
    if len(full) != 10:
        return {
            "complete": False,
            "tested": set(),
            "selected": set(),
            "confirmed": set(),
            "rates": {},
        }
    selected: set[str] = set()
    confirmed: set[str] = set()
    rates: dict[str, float] = {}
    for candidate_id, slot in state.get("edges", {}).items():
        recovery = correct_runs(slot)
        if len(recovery) != 10:
            continue
        rates[candidate_id] = sum(recovery) / 10
        first = sum(full[:5]) <= 1 and sum(recovery[:5]) >= 4
        second = sum(full[5:]) <= 1 and sum(recovery[5:]) >= 4
        if first:
            selected.add(candidate_id)
        if first and second:
            confirmed.add(candidate_id)
    return {
        "complete": True,
        "tested": set(rates),
        "selected": selected,
        "confirmed": confirmed,
        "rates": rates,
    }


def read_reader(spec: dict[str, str], context_cases: set[str]) -> dict[str, Any]:
    experiment_dir = RESULTS / spec["ktrend"]
    per_case_path = experiment_dir / spec["per_case"]
    report_path = experiment_dir / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    rows = load_jsonl(per_case_path)
    by_case = {str(row["case_id"]): row for row in rows}
    if set(by_case) != context_cases:
        raise RuntimeError(f"{spec['id']}: K-trend cases do not match frozen contexts")

    stable: set[str] = set()
    capability: set[str] = set()
    full_correct: set[str] = set()
    final_confusion: set[str] = set()
    final_distribution: Counter[str] = Counter()
    for case_id, row in by_case.items():
        cell = row.get("cells", {}).get("50", {})
        final_distribution[str(cell.get("final", "missing"))] += 1
        if cell.get("final") == "confusion":
            final_confusion.add(case_id)
        if is_capability_ok(cell):
            capability.add(case_id)
        if is_stable_confusion(cell):
            stable.add(case_id)
        if is_stable_full_correct(cell):
            full_correct.add(case_id)
    if stable != final_confusion:
        raise RuntimeError(
            f"{spec['id']}: final=confusion differs from explicit 2/2 gate "
            f"({len(final_confusion)} vs {len(stable)})"
        )

    native_dir = RESULTS / spec["native"]
    stage_a, paths_a = load_state_map(native_dir, "A")
    stage_b, paths_b = load_state_map(native_dir, "B")
    complete_a = {
        case_id: state for case_id, state in stage_a.items() if state.get("status") == "complete"
    }
    complete_b = {
        case_id: state for case_id, state in stage_b.items() if state.get("status") == "complete"
    }
    native_report_path = native_dir / "report.json"
    native_report = (
        json.loads(native_report_path.read_text(encoding="utf-8"))
        if native_report_path.exists()
        else None
    )
    return {
        "id": spec["id"],
        "models": report["models"],
        "contexts_sha256": report["contexts_sha256"],
        "rows": by_case,
        "stable": stable,
        "capability": capability,
        "full_correct": full_correct,
        "final_distribution": dict(sorted(final_distribution.items())),
        "stage_a": stage_a,
        "complete_a": complete_a,
        "stage_b": stage_b,
        "complete_b": complete_b,
        "native_report": native_report,
        "provenance": {
            "ktrend_report": str(report_path.relative_to(ROOT)),
            "ktrend_report_sha256": sha256_file(report_path),
            "ktrend_per_case": str(per_case_path.relative_to(ROOT)),
            "ktrend_per_case_sha256": sha256_file(per_case_path),
            "native_directory": str(native_dir.relative_to(ROOT)),
            "native_report_sha256": (
                sha256_file(native_report_path) if native_report_path.exists() else None
            ),
            "native_stage_a_file_count": len(paths_a),
            "native_stage_a_digest": state_digest(paths_a, native_dir) if paths_a else None,
            "native_stage_b_file_count": len(paths_b),
            "native_stage_b_digest": state_digest(paths_b, native_dir) if paths_b else None,
        },
    }


def failure_pair(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    common = left["stable"] & right["stable"]
    union = left["stable"] | right["stable"]
    shared_capability = left["capability"] & right["capability"]
    left_target_distribution = Counter(
        str(right["rows"][case_id]["cells"]["50"].get("final", "missing"))
        for case_id in left["stable"]
    )
    right_target_distribution = Counter(
        str(left["rows"][case_id]["cells"]["50"].get("final", "missing"))
        for case_id in right["stable"]
    )
    left_with_target_capability = left["stable"] & right["capability"]
    right_with_target_capability = right["stable"] & left["capability"]
    return {
        "left_reader": left["id"],
        "right_reader": right["id"],
        "same_judge_model": left["models"]["judge"] == right["models"]["judge"],
        "left_stable_confusion_n": len(left["stable"]),
        "right_stable_confusion_n": len(right["stable"]),
        "common_stable_confusion_n": len(common),
        "union_stable_confusion_n": len(union),
        "failure_set_jaccard": safe_ratio(len(common), len(union)),
        "left_to_right_failure_transfer": {
            "common_failure_k": len(common),
            "source_failure_n": len(left["stable"]),
            "rate": safe_ratio(len(common), len(left["stable"])),
            "target_capability_ok_n": len(left_with_target_capability),
            "rate_given_target_capability_ok": safe_ratio(
                len(common), len(left_with_target_capability)
            ),
            "target_final_distribution": dict(sorted(left_target_distribution.items())),
        },
        "right_to_left_failure_transfer": {
            "common_failure_k": len(common),
            "source_failure_n": len(right["stable"]),
            "rate": safe_ratio(len(common), len(right["stable"])),
            "target_capability_ok_n": len(right_with_target_capability),
            "rate_given_target_capability_ok": safe_ratio(
                len(common), len(right_with_target_capability)
            ),
            "target_final_distribution": dict(sorted(right_target_distribution.items())),
        },
        "shared_capability_frame_n": len(shared_capability),
        "left_confusions_in_shared_capability_frame": len(left["stable"] & shared_capability),
        "right_confusions_in_shared_capability_frame": len(right["stable"] & shared_capability),
        "common_failure_case_ids": sorted(common),
    }


def topk_summary(
    common_cases: list[str],
    a_states: dict[str, dict[str, Any]],
    b_states: dict[str, dict[str, Any]],
    k: int,
) -> dict[str, Any]:
    micro_left: set[str] = set()
    micro_right: set[str] = set()
    per_case_jaccard: list[float] = []
    both_nonempty = 0
    exact_top1 = 0
    for case_id in common_cases:
        left = list(a_states[case_id].get("recovering_ids", []))[:k]
        right = list(b_states[case_id].get("recovering_ids", []))[:k]
        left_set = set(left)
        right_set = set(right)
        micro_left.update(f"{case_id}|{candidate_id}" for candidate_id in left_set)
        micro_right.update(f"{case_id}|{candidate_id}" for candidate_id in right_set)
        value = jaccard(left_set, right_set)
        if value is not None:
            per_case_jaccard.append(value)
        if left and right:
            both_nonempty += 1
            if left[0] == right[0]:
                exact_top1 += 1
    return {
        "k": k,
        "micro_jaccard": jaccard(micro_left, micro_right),
        "mean_per_case_jaccard_nonempty_union": mean_or_none(per_case_jaccard),
        "cases_with_both_nonempty": both_nonempty,
        "same_first_candidate_k": exact_top1 if k == 1 else None,
        "same_first_candidate_n": both_nonempty if k == 1 else None,
        "same_first_candidate_rate": (
            safe_ratio(exact_top1, both_nonempty) if k == 1 else None
        ),
    }


def directional_certificate_transfer(
    common_cases: list[str],
    source_a: dict[str, dict[str, Any]],
    source_b: dict[str, dict[str, Any]],
    target_a: dict[str, dict[str, Any]],
    target_b: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    source_confirmed: set[str] = set()
    target_stage_a_recovered: set[str] = set()
    target_native_confirmed: set[str] = set()
    source_certificate_cases: set[str] = set()
    target_universe_missing: set[str] = set()
    for case_id in common_cases:
        source_b_sets = stage_b_sets(source_b.get(case_id))
        target_b_sets = stage_b_sets(target_b.get(case_id))
        target_candidates = set(target_a[case_id].get("candidates", {}))
        target_recovering = set(target_a[case_id].get("recovering_ids", []))
        for candidate_id in source_b_sets["confirmed"]:
            key = f"{case_id}|{candidate_id}"
            source_confirmed.add(key)
            source_certificate_cases.add(case_id)
            if candidate_id not in target_candidates:
                target_universe_missing.add(key)
            if candidate_id in target_recovering:
                target_stage_a_recovered.add(key)
            if candidate_id in target_b_sets["confirmed"]:
                target_native_confirmed.add(key)
    return {
        "source_confirmed_certificate_edges_n": len(source_confirmed),
        "source_queries_with_certificate_n": len(source_certificate_cases),
        "target_candidate_universe_missing_n": len(target_universe_missing),
        "target_two_pass_recovery_k": len(target_stage_a_recovered),
        "target_two_pass_recovery_n": len(source_confirmed),
        "target_two_pass_recovery_rate": safe_ratio(
            len(target_stage_a_recovered), len(source_confirmed)
        ),
        "target_native_heldout_confirmation_k": len(target_native_confirmed),
        "target_native_heldout_confirmation_n": len(source_confirmed),
        "target_native_heldout_confirmation_rate": safe_ratio(
            len(target_native_confirmed), len(source_confirmed)
        ),
        "source_confirmed_edge_ids": sorted(source_confirmed),
        "target_two_pass_recovered_edge_ids": sorted(target_stage_a_recovered),
        "target_native_confirmed_edge_ids": sorted(target_native_confirmed),
    }


def attribution_pair(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    common_cases = sorted(left["stable"] & right["stable"])
    left_a_coverage = sum(case_id in left["complete_a"] for case_id in common_cases)
    right_a_coverage = sum(case_id in right["complete_a"] for case_id in common_cases)
    base: dict[str, Any] = {
        "left_reader": left["id"],
        "right_reader": right["id"],
        "same_judge_model": left["models"]["judge"] == right["models"]["judge"],
        "common_stable_confusion_n": len(common_cases),
        "left_complete_stage_a_on_common_n": left_a_coverage,
        "right_complete_stage_a_on_common_n": right_a_coverage,
    }
    if not common_cases:
        base.update(
            {
                "analysis_available": False,
                "reason": "no common stable-confusion queries",
            }
        )
        return base
    if left_a_coverage != len(common_cases) or right_a_coverage != len(common_cases):
        base.update(
            {
                "analysis_available": False,
                "reason": (
                    "native Stage-A singleton-removal states do not cover every "
                    "common-failure query"
                ),
            }
        )
        return base

    universe_mismatches: list[str] = []
    left_edges: set[str] = set()
    right_edges: set[str] = set()
    case_jaccards: list[float] = []
    both_empty = 0
    binary_left: list[float] = []
    binary_right: list[float] = []
    for case_id in common_cases:
        left_state = left["complete_a"][case_id]
        right_state = right["complete_a"][case_id]
        left_universe = set(left_state.get("candidates", {}))
        right_universe = set(right_state.get("candidates", {}))
        if left_universe != right_universe:
            universe_mismatches.append(case_id)
        universe = left_universe | right_universe
        left_recovering = set(left_state.get("recovering_ids", []))
        right_recovering = set(right_state.get("recovering_ids", []))
        left_edges.update(f"{case_id}|{candidate_id}" for candidate_id in left_recovering)
        right_edges.update(f"{case_id}|{candidate_id}" for candidate_id in right_recovering)
        value = jaccard(left_recovering, right_recovering)
        if value is None:
            both_empty += 1
        else:
            case_jaccards.append(value)
        for candidate_id in sorted(universe):
            binary_left.append(float(candidate_id in left_recovering))
            binary_right.append(float(candidate_id in right_recovering))

    shared_ten_run_edges: list[str] = []
    left_rates: list[float] = []
    right_rates: list[float] = []
    left_confirmed: set[str] = set()
    right_confirmed: set[str] = set()
    for case_id in common_cases:
        left_b_sets = stage_b_sets(left["complete_b"].get(case_id))
        right_b_sets = stage_b_sets(right["complete_b"].get(case_id))
        left_confirmed.update(
            f"{case_id}|{candidate_id}" for candidate_id in left_b_sets["confirmed"]
        )
        right_confirmed.update(
            f"{case_id}|{candidate_id}" for candidate_id in right_b_sets["confirmed"]
        )
        for candidate_id in sorted(set(left_b_sets["rates"]) & set(right_b_sets["rates"])):
            shared_ten_run_edges.append(f"{case_id}|{candidate_id}")
            left_rates.append(left_b_sets["rates"][candidate_id])
            right_rates.append(right_b_sets["rates"][candidate_id])

    base.update(
        {
            "analysis_available": True,
            "candidate_universe_equal_on_all_common_queries": not universe_mismatches,
            "candidate_universe_mismatch_case_ids": universe_mismatches,
            "stage_a_recovering_sets": {
                "left_recovering_edges_n": len(left_edges),
                "right_recovering_edges_n": len(right_edges),
                "shared_recovering_edges_n": len(left_edges & right_edges),
                "union_recovering_edges_n": len(left_edges | right_edges),
                "micro_jaccard": jaccard(left_edges, right_edges),
                "left_to_right_two_pass_recovery_rate": safe_ratio(
                    len(left_edges & right_edges), len(left_edges)
                ),
                "right_to_left_two_pass_recovery_rate": safe_ratio(
                    len(left_edges & right_edges), len(right_edges)
                ),
                "mean_per_query_jaccard_nonempty_union": mean_or_none(case_jaccards),
                "median_per_query_jaccard_nonempty_union": median_or_none(case_jaccards),
                "queries_with_both_empty_recovery_sets": both_empty,
                "binary_recovery_phi_all_shared_candidates": pearson(
                    binary_left, binary_right
                ),
                "top_k_retrieval_ranked_recovering_overlap": [
                    topk_summary(
                        common_cases, left["complete_a"], right["complete_a"], k
                    )
                    for k in (1, 3, 5)
                ],
            },
            "heldout_confirmed_certificate_sets": {
                "left_confirmed_edges_n": len(left_confirmed),
                "right_confirmed_edges_n": len(right_confirmed),
                "shared_confirmed_edges_n": len(left_confirmed & right_confirmed),
                "union_confirmed_edges_n": len(left_confirmed | right_confirmed),
                "micro_jaccard": jaccard(left_confirmed, right_confirmed),
            },
            "left_to_right_certificate_transfer": directional_certificate_transfer(
                common_cases,
                left["complete_a"],
                left["complete_b"],
                right["complete_a"],
                right["complete_b"],
            ),
            "right_to_left_certificate_transfer": directional_certificate_transfer(
                common_cases,
                right["complete_a"],
                right["complete_b"],
                left["complete_a"],
                left["complete_b"],
            ),
            "shared_stage_b_ten_run_recovery_rates": {
                "n_edges": len(shared_ten_run_edges),
                "pearson": pearson(left_rates, right_rates),
                "spearman": spearman(left_rates, right_rates),
                "edge_ids": shared_ten_run_edges,
                "left_rates": left_rates,
                "right_rates": right_rates,
                "selection_note": (
                    "Only edges that recovered 2/2 in both readers enter both "
                    "Stage-B screens; correlations are therefore conditional on "
                    "double Stage-A recovery."
                ),
            },
        }
    )
    return base


def public_reader_summary(reader: dict[str, Any]) -> dict[str, Any]:
    native_report = reader["native_report"]
    return {
        "models": reader["models"],
        "frozen_rows_n": len(reader["rows"]),
        "capability_ok_2of2_n": len(reader["capability"]),
        "stable_confusion_2of2_n": len(reader["stable"]),
        "stable_full_correct_2of2_n": len(reader["full_correct"]),
        "k50_final_distribution": reader["final_distribution"],
        "contexts_sha256": reader["contexts_sha256"],
        "native_screen": {
            "stage_a_state_n": len(reader["stage_a"]),
            "stage_a_complete_n": len(reader["complete_a"]),
            "stage_a_complete_stable_confusion_coverage": safe_ratio(
                len(reader["stable"] & set(reader["complete_a"])),
                len(reader["stable"]),
            ),
            "stage_b_state_n": len(reader["stage_b"]),
            "stage_b_complete_n": len(reader["complete_b"]),
            "report_available": native_report is not None,
            "max_edges_per_query": (
                native_report.get("max_edges_per_query") if native_report else None
            ),
        },
        "provenance": reader["provenance"],
    }


def main() -> int:
    contexts_path = RESULTS / "prospective_contexts/contexts.jsonl"
    context_sha = sha256_file(contexts_path)
    contexts = load_jsonl(contexts_path)
    context_cases = {
        f"{row['dataset']}|{row['qid']}"
        for row in contexts
    }
    if len(contexts) != 876 or len(context_cases) != 876:
        raise RuntimeError("expected 876 unique frozen prospective contexts")

    readers = {spec["id"]: read_reader(spec, context_cases) for spec in READERS}
    reported_hashes = {reader["contexts_sha256"] for reader in readers.values()}
    if reported_hashes != {context_sha}:
        raise RuntimeError(
            f"reader context hashes do not all match frozen contexts: {reported_hashes}"
        )

    reader_ids = [spec["id"] for spec in READERS]
    failure_pairs: list[dict[str, Any]] = []
    attribution_pairs: list[dict[str, Any]] = []
    for index, left_id in enumerate(reader_ids):
        for right_id in reader_ids[index + 1 :]:
            left = readers[left_id]
            right = readers[right_id]
            failure_pairs.append(failure_pair(left, right))
            attribution_pairs.append(attribution_pair(left, right))

    failure_membership = Counter(
        sum(case_id in readers[reader_id]["stable"] for reader_id in reader_ids)
        for case_id in context_cases
    )
    failure_union_n = sum(
        count for membership, count in failure_membership.items() if membership >= 1
    )
    failure_two_plus_n = sum(
        count for membership, count in failure_membership.items() if membership >= 2
    )
    all_reader_capability = set.intersection(
        *(readers[reader_id]["capability"] for reader_id in reader_ids)
    )
    capability_membership = Counter(
        sum(case_id in readers[reader_id]["stable"] for reader_id in reader_ids)
        for case_id in all_reader_capability
    )
    capability_union_n = sum(
        count for membership, count in capability_membership.items() if membership >= 1
    )
    capability_two_plus_n = sum(
        count for membership, count in capability_membership.items() if membership >= 2
    )

    output = {
        "analysis_version": VERSION,
        "model_calls_made": 0,
        "frozen_contexts": {
            "path": str(contexts_path.relative_to(ROOT)),
            "sha256": context_sha,
            "n_queries": len(contexts),
            "all_five_reader_reports_match_sha256": True,
        },
        "definitions": {
            "stable_confusion": (
                "K=50 evidence-only correct in both passes and full-context "
                "incorrect in both passes, followed in each pass by a correct "
                "evidence-only recovery read (the frozen K-trend rule)"
            ),
            "failure_transfer": (
                "shared stable-confusion query under the identical frozen context"
            ),
            "stage_a_recovering_record": (
                "same record deletion yields a judged-correct answer in both "
                "target-reader passes"
            ),
            "heldout_confirmed_certificate": (
                "full context fails >=4/5 and deletion recovers >=4/5 in the "
                "selection half, with the same rule satisfied in the disjoint "
                "held-out half"
            ),
            "scope": (
                "All attribution quantities remain deletion sensitivity.  They "
                "do not identify semantic cause or control length/position."
            ),
        },
        "reader_summaries": {
            reader_id: public_reader_summary(readers[reader_id])
            for reader_id in reader_ids
        },
        "failure_membership_across_five_reader_judge_chains": {
            "all_876_queries": {
                "membership_histogram": {
                    str(key): value for key, value in sorted(failure_membership.items())
                },
                "confused_by_at_least_one_n": failure_union_n,
                "confused_by_at_least_two_n": failure_two_plus_n,
                "at_least_two_share_of_failure_union": safe_ratio(
                    failure_two_plus_n, failure_union_n
                ),
            },
            "shared_five_reader_capability_frame": {
                "frame_n": len(all_reader_capability),
                "membership_histogram": {
                    str(key): value for key, value in sorted(capability_membership.items())
                },
                "confused_by_at_least_one_n": capability_union_n,
                "confused_by_at_least_two_n": capability_two_plus_n,
                "at_least_two_share_of_failure_union": safe_ratio(
                    capability_two_plus_n, capability_union_n
                ),
            },
            "scope_note": (
                "The five chains do not all use the same judge, so this is "
                "reader-plus-judge-chain overlap rather than a judge-controlled "
                "five-reader estimate."
            ),
        },
        "failure_transfer_pairwise": failure_pairs,
        "attribution_transfer_pairwise_common_failures": attribution_pairs,
        "identification_limits": [
            (
                "gpt-4o-mini has only six native Stage-A states and no native "
                "Stage-B states, so its failure set is included in failure "
                "transfer but it cannot support complete attribution-transfer "
                "analysis."
            ),
            (
                "Only Qwen3-8B and Llama-3.1-8B share the same judge among the "
                "four readers with complete native Stage-A screens.  Other "
                "attribution comparisons are reader-plus-judge-chain conditioned."
            ),
            (
                "Stage-B ten-run rate correlations condition on records that "
                "already recovered 2/2 for both readers and can be very small."
            ),
            (
                "Gemini Stage B screens at most the first two retrieval-ranked "
                "Stage-A recovering records per query; strict certificate-set "
                "overlap involving Gemini is therefore capped asymmetrically."
            ),
        ],
    }
    OUTPUT.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(OUTPUT),
        "sha256": sha256_file(OUTPUT),
        "failure_pairs": len(failure_pairs),
        "attribution_pairs": len(attribution_pairs),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
