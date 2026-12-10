#!/usr/bin/env python3
"""Calibrate natural harmful-confusion prevalence with ten paired runs.

The sample is frozen from the failure-unselected prospective contexts before
any calls made by this script.  Each pass evaluates the same full context and
its evidence-only counterpart.  A pass is confused exactly when the evidence
answer is correct and the full-context answer is wrong.

The deterministic freeze is exposed via --freeze-only: balanced_sample draws a
category-stratified round-robin sample per dataset, ordering the candidates in
each category by a fixed sha256 salt, and writes frozen_sample.jsonl before any
model call; later invocations verify the frozen file byte-for-byte.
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

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, gammaln


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core


CONTEXTS = ROOT / "results/experiments/prospective_contexts/contexts.jsonl"
CONTEXT_REPORT = ROOT / "results/experiments/prospective_contexts/report.json"
DEFAULT_OUT = ROOT / "results/experiments/prevalence_calibration"
VERSION = "prevalence-calibration-10run-v1"
RUNS = 10
TARGETS = {"locomo": 120, "longmemeval": 68, "longmemeval_m": 52}


def entry_id(row: dict[str, Any]) -> str:
    return str(row.get("entry_id") or row.get("id"))


def load_contexts() -> tuple[list[dict[str, Any]], str]:
    report = json.loads(CONTEXT_REPORT.read_text(encoding="utf-8"))
    actual = core.sha256_text(CONTEXTS.read_text(encoding="utf-8"))
    if actual != report["contexts_sha256"]:
        raise RuntimeError("prospective context manifest changed")
    rows = core.read_jsonl(CONTEXTS)
    if len(rows) != 876:
        raise RuntimeError(f"expected 876 contexts, got {len(rows)}")
    return rows, actual


def balanced_sample(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select a deterministic category-stratified sample without model outputs."""
    eligible = [row for row in rows if row.get("all_evidence_retrieved")]
    selected: list[dict[str, Any]] = []
    for dataset, target in TARGETS.items():
        candidates = [row for row in eligible if row["dataset"] == dataset]
        if len(candidates) < target:
            raise RuntimeError(f"{dataset} has {len(candidates)} eligible rows, need {target}")
        by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in candidates:
            by_category[str(row.get("category", "unknown"))].append(row)
        for category in by_category:
            by_category[category].sort(
                key=lambda row: core.sha256_text(f"13|{dataset}|{category}|{row['case_id']}")
            )
        categories = sorted(by_category)
        index = {category: 0 for category in categories}
        while sum(1 for row in selected if row["dataset"] == dataset) < target:
            progressed = False
            for category in categories:
                position = index[category]
                if position < len(by_category[category]):
                    selected.append(by_category[category][position])
                    index[category] += 1
                    progressed = True
                    if sum(1 for row in selected if row["dataset"] == dataset) == target:
                        break
            if not progressed:
                raise RuntimeError(f"cannot fill sample for {dataset}")
    selected.sort(key=lambda row: (row["dataset"], row["case_id"]))
    return selected


def sample_payload(rows: list[dict[str, Any]], context_sha256: str) -> list[dict[str, Any]]:
    payload = []
    for row in rows:
        evidence_ids = set(map(str, row["evidence_ids"]))
        evidence = [entry for entry in row["context"] if entry_id(entry) in evidence_ids]
        if {entry_id(entry) for entry in evidence} != evidence_ids:
            raise RuntimeError(f"missing evidence in selected context {row['case_id']}")
        payload.append(
            {
                "case_id": row["case_id"],
                "dataset": row["dataset"],
                "qid": row["qid"],
                "category": row["category"],
                "question": row["question"],
                "gold": row["gold"],
                "evidence_ids": row["evidence_ids"],
                "full_context": row["context"],
                "evidence_context": evidence,
                "full_context_hash": core.context_hash(row["context"]),
                "evidence_context_hash": core.context_hash(evidence),
                "source_contexts_sha256": context_sha256,
            }
        )
    return payload


def freeze_sample(out: Path) -> tuple[list[dict[str, Any]], str]:
    rows, context_sha256 = load_contexts()
    expected = sample_payload(balanced_sample(rows), context_sha256)
    path = out / "frozen_sample.jsonl"
    serialized = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in expected)
    if path.exists() and path.read_text(encoding="utf-8") != serialized:
        raise RuntimeError("existing frozen calibration sample differs from deterministic selection")
    if not path.exists():
        core.atomic_write_text(path, serialized)
    sample_hash = core.sha256_text(path.read_text(encoding="utf-8"))
    return expected, sample_hash


def protocol_hash(args: argparse.Namespace, sample_hash: str) -> str:
    return core.sha256_text(
        core.canonical_json(
            {
                "version": VERSION,
                "sample_sha256": sample_hash,
                "runs": RUNS,
                "reader": args.reader_model,
                "judge": args.judge_model,
                "reader_system": core.READER_SYS,
                "reader_user": core.READER_USR,
                "judge_prompt": core.JUDGE_PROMPT,
            }
        )
    )


def run_one(
    case: dict[str, Any], arm: str, pass_index: int,
    client: core.ChatClient, args: argparse.Namespace,
) -> dict[str, Any]:
    entries = case["full_context" if arm == "full" else "evidence_context"]
    return core.run_reader_judge_pass(
        case["question"], case["gold"], entries, client, args, pass_index
    )


def execute_case(
    case: dict[str, Any], client: core.ChatClient, args: argparse.Namespace,
    state_dir: Path, proto_hash: str,
) -> dict[str, Any]:
    path = state_dir / f"{core.sha256_text(case['case_id'])}.json"
    state = core.load_case_state(path)
    if state is None:
        state = {
            "case_id": case["case_id"],
            "dataset": case["dataset"],
            "category": case["category"],
            "protocol_version": VERSION,
            "protocol_hash": proto_hash,
            "full_context_hash": case["full_context_hash"],
            "evidence_context_hash": case["evidence_context_hash"],
            "runs": [],
            "status": "pending",
        }
        core.atomic_write_json(path, state)
    elif state.get("protocol_hash") != proto_hash:
        raise RuntimeError(f"resume protocol mismatch for {case['case_id']}")
    while len([row for row in state["runs"] if row.get("status") == "ok"]) < RUNS:
        pass_index = len(state["runs"]) + 1
        full = run_one(case, "full", pass_index, client, args)
        evidence = run_one(case, "evidence", pass_index, client, args)
        ok = full.get("status") == "ok" and evidence.get("status") == "ok"
        value = {
            "pass": pass_index,
            "status": "ok" if ok else "error",
            "full": full,
            "evidence": evidence,
            "confused": bool(evidence.get("correct")) and not bool(full.get("correct")) if ok else None,
        }
        state["runs"].append(value)
        core.atomic_write_json(path, state)
        if not ok and len(state["runs"]) >= RUNS + 3:
            break
    state["status"] = (
        "complete"
        if len([row for row in state["runs"] if row.get("status") == "ok"]) >= RUNS
        else "partial"
    )
    core.atomic_write_json(path, state)
    return state


def beta_binomial(successes: list[int], trials: int) -> dict[str, Any]:
    values = np.asarray(successes, dtype=float)

    def objective(log_params: np.ndarray) -> float:
        alpha, beta_value = np.exp(log_params)
        log_choose = gammaln(trials + 1) - gammaln(values + 1) - gammaln(trials - values + 1)
        log_likelihood = log_choose + betaln(values + alpha, trials - values + beta_value) - betaln(alpha, beta_value)
        return float(-np.sum(log_likelihood))

    mean = min(max(float(np.mean(values) / trials), 1e-3), 1 - 1e-3)
    fit = minimize(objective, np.log([mean * 4, (1 - mean) * 4]), method="Nelder-Mead")
    alpha, beta_value = np.exp(fit.x)
    return {
        "alpha": float(alpha),
        "beta": float(beta_value),
        "population_mean": float(alpha / (alpha + beta_value)),
        "intra_query_correlation": float(1 / (alpha + beta_value + 1)),
        "optimizer_success": bool(fit.success),
    }


def kappa(left: list[bool], right: list[bool]) -> float:
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    pa = sum(left) / len(left)
    pb = sum(right) / len(right)
    expected = pa * pb + (1 - pa) * (1 - pb)
    return float((observed - expected) / (1 - expected)) if expected < 1 else 1.0


def split_half_bootstrap_95(
    first: list[bool], second: list[bool], seed: int = 13, draws: int = 5000
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    size = len(first)
    kappa_values = []
    precision_values = []
    recall_values = []
    for _ in range(draws):
        indices = rng.integers(0, size, size=size)
        left = [first[index] for index in indices]
        right = [second[index] for index in indices]
        true_positive = sum(a and b for a, b in zip(left, right))
        selected_first = sum(left)
        selected_second = sum(right)
        kappa_values.append(kappa(left, right))
        if selected_first:
            precision_values.append(true_positive / selected_first)
        if selected_second:
            recall_values.append(true_positive / selected_second)

    def interval(values: list[float]) -> list[float]:
        return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]

    return {
        "kappa_95": interval(kappa_values),
        "first_to_second_precision_95": interval(precision_values),
        "first_to_second_recall_95": interval(recall_values),
    }


def query_bootstrap_mean_95(values: list[float], seed: int = 13, draws: int = 5000) -> list[float]:
    """Bootstrap queries, preserving the repeated-run block within each query."""
    data = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    sampled = rng.choice(data, size=(draws, len(data)), replace=True).mean(axis=1)
    return [float(np.quantile(sampled, 0.025)), float(np.quantile(sampled, 0.975))]


def eligible_sampling_frame() -> dict[str, Any]:
    rows, context_sha256 = load_contexts()
    eligible = [row for row in rows if row.get("all_evidence_retrieved")]
    by_dataset = Counter(str(row["dataset"]) for row in eligible)
    by_stratum = Counter(
        f"{row['dataset']}|{row.get('category', 'unknown')}" for row in eligible
    )
    return {
        "source_contexts_sha256": context_sha256,
        "eligibility": "all benchmark evidence appears in the frozen top-50 context",
        "n": len(eligible),
        "by_dataset": dict(sorted(by_dataset.items())),
        "by_dataset_category": dict(sorted(by_stratum.items())),
    }


def stratum_key(row: dict[str, Any]) -> str:
    return f"{row['dataset']}|{row.get('category', 'unknown')}"


def poststratified_ratio(
    rows: list[dict[str, Any]],
    numerators: list[float],
    denominators: list[float],
    frame_counts: dict[str, int],
    seed: int = 13,
    draws: int = 5000,
) -> dict[str, Any]:
    """Estimate a ratio over the eligible frame and bootstrap within strata."""
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[stratum_key(row)].append(index)
    missing = sorted(set(frame_counts) - set(groups))
    if missing:
        raise RuntimeError(f"completed calibration sample misses strata: {missing}")
    frame_total = float(sum(frame_counts.values()))

    def estimate(sampled: dict[str, np.ndarray] | None = None) -> float:
        numerator_total = 0.0
        denominator_total = 0.0
        for key, indices in groups.items():
            chosen = np.asarray(indices, dtype=int) if sampled is None else sampled[key]
            weight = float(frame_counts[key])
            numerator_total += weight * float(np.mean([numerators[index] for index in chosen]))
            denominator_total += weight * float(np.mean([denominators[index] for index in chosen]))
        return numerator_total / denominator_total if denominator_total else float("nan")

    rng = np.random.default_rng(seed)
    bootstrap = []
    for _ in range(draws):
        sampled = {
            key: rng.choice(np.asarray(indices, dtype=int), size=len(indices), replace=True)
            for key, indices in groups.items()
        }
        value = estimate(sampled)
        if math.isfinite(value):
            bootstrap.append(value)
    point = estimate()
    return {
        "estimate": float(point),
        "stratified_query_bootstrap_95": [
            float(np.quantile(bootstrap, 0.025)),
            float(np.quantile(bootstrap, 0.975)),
        ],
        "eligible_frame_n": int(frame_total),
        "sample_n": len(rows),
        "weighting": "dataset-by-category post-stratification to the all-evidence-retrieved frozen frame",
    }


def summarize(
    states: list[dict[str, Any]],
    args: argparse.Namespace,
    proto_hash: str,
    sample_hash: str,
    sampling_frame: dict[str, Any],
) -> dict[str, Any]:
    complete = [row for row in states if row.get("status") == "complete"]
    incomplete = [row for row in states if row.get("status") != "complete"]
    successful = [
        [run for run in row["runs"] if run.get("status") == "ok"][:RUNS]
        for row in complete
    ]
    counts = [sum(bool(run["confused"]) for run in runs) for runs in successful]
    first = [sum(bool(run["confused"]) for run in runs[:5]) >= 4 for runs in successful]
    second = [sum(bool(run["confused"]) for run in runs[5:10]) >= 4 for runs in successful]
    sensitivities = {}
    for prefix in (2, 5, 10):
        prefix_counts = [sum(bool(run["confused"]) for run in runs[:prefix]) for runs in successful]
        empirical = [value / prefix for value in prefix_counts]
        all_runs = sum(value == prefix for value in prefix_counts)
        at_least_half = sum(value >= math.ceil(prefix / 2) for value in prefix_counts)
        sensitivities[str(prefix)] = {
            "mean_empirical_probability": float(np.mean(empirical)),
            "mean_query_bootstrap_95": query_bootstrap_mean_95(empirical, seed=13 + prefix),
            "all_runs_confused": int(all_runs),
            "all_runs_prevalence": float(all_runs / len(prefix_counts)),
            "all_runs_wilson_95": core.wilson_interval(all_runs, len(prefix_counts)),
            "at_least_half_runs": int(at_least_half),
            "at_least_half_prevalence": float(at_least_half / len(prefix_counts)),
            "at_least_half_wilson_95": core.wilson_interval(at_least_half, len(prefix_counts)),
        }
    per_dataset = {}
    for dataset in sorted({row["dataset"] for row in complete}):
        dataset_indices = [index for index, row in enumerate(complete) if row["dataset"] == dataset]
        dataset_rows = [complete[index] for index in dataset_indices]
        values = [counts[index] for index in dataset_indices]
        empirical = [value / 10 for value in values]
        two_pass_values = [
            sum(bool(run["confused"]) for run in successful[index][:2]) >= 2
            for index in dataset_indices
        ]
        two_pass = sum(two_pass_values)
        eight_of_ten = sum(value >= 8 for value in values)
        dataset_frame_counts = {
            str(key): int(value)
            for key, value in sampling_frame["by_dataset_category"].items()
            if str(key).startswith(f"{dataset}|")
        }
        per_dataset[dataset] = {
            "n": len(values),
            "mean_empirical_probability": float(np.mean(empirical)),
            "mean_query_bootstrap_95": query_bootstrap_mean_95(empirical, seed=31 + len(values)),
            "two_pass_stable_count": int(two_pass),
            "two_pass_stable_prevalence": float(two_pass / len(values)),
            "two_pass_stable_wilson_95": core.wilson_interval(two_pass, len(values)),
            "eight_of_ten_count": int(eight_of_ten),
            "eight_of_ten_prevalence": float(eight_of_ten / len(values)),
            "eight_of_ten_wilson_95": core.wilson_interval(eight_of_ten, len(values)),
            "poststratified_mean_empirical_probability": poststratified_ratio(
                dataset_rows,
                empirical,
                [1.0] * len(dataset_rows),
                dataset_frame_counts,
                seed=71 + len(values),
            ),
            "poststratified_two_pass_joint_prevalence": poststratified_ratio(
                dataset_rows,
                [float(value) for value in two_pass_values],
                [1.0] * len(dataset_rows),
                dataset_frame_counts,
                seed=81 + len(values),
            ),
        }
    empirical_probabilities = [value / 10 for value in counts]
    frame_counts = {
        str(key): int(value)
        for key, value in sampling_frame["by_dataset_category"].items()
    }
    evidence_counts = [
        sum(bool(run["evidence"].get("correct")) for run in runs)
        for runs in successful
    ]
    two_pass_capable = [
        all(bool(run["evidence"].get("correct")) for run in runs[:2])
        for runs in successful
    ]
    two_pass_stable = [
        capable and all(not bool(run["full"].get("correct")) for run in runs[:2])
        for capable, runs in zip(two_pass_capable, successful)
    ]
    threshold_specs = {
        "two_of_two": (2, 2),
        "four_of_five": (5, 4),
        "eight_of_ten": (10, 8),
    }
    threshold_sensitivity = {}
    for name, (prefix, threshold) in threshold_specs.items():
        selected = [
            sum(bool(run["confused"]) for run in runs[:prefix]) >= threshold
            for runs in successful
        ]
        count = sum(selected)
        threshold_sensitivity[name] = {
            "runs": prefix,
            "threshold": threshold,
            "balanced_sample_count": int(count),
            "balanced_sample_prevalence": float(count / len(selected)),
            "balanced_sample_wilson_95": core.wilson_interval(count, len(selected)),
            "poststratified": poststratified_ratio(
                complete,
                [float(value) for value in selected],
                [1.0] * len(selected),
                frame_counts,
                seed=100 + prefix,
            ),
        }
    split_table = {
        "first0_second0": sum(not a and not b for a, b in zip(first, second)),
        "first0_second1": sum(not a and b for a, b in zip(first, second)),
        "first1_second0": sum(a and not b for a, b in zip(first, second)),
        "first1_second1": sum(a and b for a, b in zip(first, second)),
    }
    split_precision = split_table["first1_second1"] / sum(first) if sum(first) else None
    split_recall = split_table["first1_second1"] / sum(second) if sum(second) else None
    split_intervals = split_half_bootstrap_95(first, second)
    return {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "sample_sha256": sample_hash,
        "models": {"reader": args.reader_model, "judge": args.judge_model},
        "sampling": {
            "failure_selected": False,
            "design": "deterministic category-round-robin sample within each dataset; unweighted values describe the balanced sample",
            "eligibility": "all benchmark evidence appears in frozen top-50 context",
            "targets": TARGETS,
            "eligible_frame": sampling_frame,
        },
        "n_sample": len(states),
        "n_complete": len(complete),
        "n_excluded": len(incomplete),
        "analysis_scope": (
            f"Estimates use the {len(complete)} cases with ten paired runs."
        ),
        "runs_per_case": RUNS,
        "confusion_count_distribution": dict(sorted(Counter(f"{value}/10" for value in counts).items())),
        "mean_empirical_confusion_probability": float(np.mean(empirical_probabilities)),
        "mean_query_bootstrap_95": query_bootstrap_mean_95(empirical_probabilities),
        "poststratified_mean_empirical_confusion_probability": poststratified_ratio(
            complete,
            empirical_probabilities,
            [1.0] * len(complete),
            frame_counts,
            seed=41,
        ),
        "pass_level_capability_and_confusion": {
            "balanced_sample_evidence_correct_rate": float(sum(evidence_counts) / (len(complete) * RUNS)),
            "balanced_sample_confusion_given_evidence_correct": float(sum(counts) / sum(evidence_counts)),
            "poststratified_evidence_correct_rate": poststratified_ratio(
                complete,
                [float(value) for value in evidence_counts],
                [float(RUNS)] * len(complete),
                frame_counts,
                seed=51,
            ),
            "poststratified_confusion_given_evidence_correct": poststratified_ratio(
                complete,
                [float(value) for value in counts],
                [float(value) for value in evidence_counts],
                frame_counts,
                seed=52,
            ),
        },
        "two_pass_capability_conditioned": {
            "balanced_sample_capability_ok": int(sum(two_pass_capable)),
            "balanced_sample_stable_confusion": int(sum(two_pass_stable)),
            "balanced_sample_rate": float(sum(two_pass_stable) / sum(two_pass_capable)),
            "balanced_sample_wilson_95": core.wilson_interval(
                sum(two_pass_stable), sum(two_pass_capable)
            ),
            "poststratified": poststratified_ratio(
                complete,
                [float(value) for value in two_pass_stable],
                [float(value) for value in two_pass_capable],
                frame_counts,
                seed=53,
            ),
        },
        "beta_binomial": beta_binomial(counts, 10),
        "run_count_sensitivity": sensitivities,
        "frozen_threshold_sensitivity": threshold_sensitivity,
        "split_half_four_of_five": {
            "first_half": sum(first),
            "second_half": sum(second),
            "both": sum(a and b for a, b in zip(first, second)),
            "agreement": float(sum(a == b for a, b in zip(first, second)) / len(first)),
            "kappa": kappa(first, second),
            "kappa_bootstrap_95": split_intervals["kappa_95"],
            "first_to_second_precision": split_precision,
            "first_to_second_precision_bootstrap_95": split_intervals[
                "first_to_second_precision_95"
            ],
            "first_to_second_recall": split_recall,
            "first_to_second_recall_bootstrap_95": split_intervals[
                "first_to_second_recall_95"
            ],
            "table": split_table,
        },
        "per_dataset": per_dataset,
        "api_key_persisted": False,
    }


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--freeze-only", action="store_true")
    value.add_argument("--dry-run", action="store_true")
    value.add_argument("--summarize-only", action="store_true", help="rebuild reports from persisted state without API calls")
    value.add_argument("--out", type=Path, default=DEFAULT_OUT)
    value.add_argument("--workers", type=int, default=24)
    value.add_argument("--reader-model", default=core.DEFAULT_READER)
    value.add_argument("--judge-model", default=core.DEFAULT_JUDGE)
    value.add_argument("--judge-attempts", type=int, default=2)
    value.add_argument("--network-retries", type=int, default=4)
    value.add_argument("--timeout", type=int, default=120)
    value.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", ""))
    value.add_argument("--proxy", default=os.environ.get("https_proxy") or "")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    sample, sample_hash = freeze_sample(args.out)
    sampling_frame = eligible_sampling_frame()
    core.atomic_write_json(args.out / "sampling_frame.json", sampling_frame)
    proto_hash = protocol_hash(args, sample_hash)
    audit = {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "sample_sha256": sample_hash,
        "sample_size": len(sample),
        "per_dataset": dict(Counter(row["dataset"] for row in sample)),
        "eligible_frame": sampling_frame,
        "runs": RUNS,
        "planned_reader_judge_pairs": len(sample) * RUNS * 2,
        "planned_minimum_api_calls": len(sample) * RUNS * 2 * 2,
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
        states = [
            core.load_case_state(state_dir / f"{core.sha256_text(case['case_id'])}.json")
            for case in sample
        ]
        rows = [row for row in states if row is not None]
        core.atomic_write_text(
            args.out / "per_case.jsonl",
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        )
        report = summarize(rows, args, proto_hash, sample_hash, sampling_frame)
        core.atomic_write_json(args.out / "report.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["n_complete"] == len(sample) else 1
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required")
    client = core.ChatClient(args)
    state_dir = args.out / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(execute_case, case, client, args, state_dir, proto_hash) for case in sample]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            future.result()
            if index % 20 == 0 or index == len(futures):
                core.log(f"prevalence calibration progress {index}/{len(futures)}")
    states = [core.load_case_state(state_dir / f"{core.sha256_text(case['case_id'])}.json") for case in sample]
    rows = [row for row in states if row is not None]
    core.atomic_write_text(args.out / "per_case.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    report = summarize(rows, args, proto_hash, sample_hash, sampling_frame)
    core.atomic_write_json(args.out / "report.json", report)
    return 0 if report["n_complete"] == len(sample) else 1


if __name__ == "__main__":
    raise SystemExit(main())
