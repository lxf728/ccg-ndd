#!/usr/bin/env python3
"""Extend the 225 natural singleton records from five to ten runs per arm.

The first five binary outcomes are frozen in multi_run_edges/per_edge.jsonl.
This script adds five fresh, fully logged reader/judge outcomes for the same
full, diagnosed-deletion, and matched-random-deletion contexts.  It then fits
empirical-Bayes beta-binomial models and reports split-half test-retest results.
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
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, gammaln
from scipy.stats import beta


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core

if str(ROOT / "experiments") not in sys.path:
    # lets shared helper modules resolve their own sibling imports
    sys.path.append(str(ROOT / "experiments"))
try:
    from experiments import natural_v2_common as natural
except ImportError:
    try:
        from mechanism import natural_v2_common as natural
    except ImportError:
        import natural_v2_common as natural


SOURCE = ROOT / "results/experiments/multi_run_edges/per_edge.jsonl"
EDGES = ROOT / "results/longterm/natural_neutral_replacement_newkg/neutral_eval.jsonl"
DEFAULT_OUT = ROOT / "results/experiments/edge_calibration_10run"
VERSION = "edge-calibration-10run-v1"
ARMS = ("full", "delete_conf", "delete_random")
N_NEW = 5
JUDGE_PROMPT = (
    "Question: {question}\nGold answer: {gold}\nCandidate answer: {answer}\n\n"
    "Does the candidate correctly answer the question? A candidate is CORRECT if it conveys the same "
    "factual content as the gold (different wording, fuller sentence, or minor extra context are fine). "
    "INCORRECT only if the candidate states wrong facts or is clearly off-topic.\n\n"
    "Respond with exactly: CORRECT or INCORRECT"
)


def key(row: dict[str, Any]) -> str:
    return f"{row['dataset']}|{row['qid']}|{row['confuser_id']}"


def source_data() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    edges = core.read_jsonl(EDGES)
    prior = {str(row["key"]): row for row in core.read_jsonl(SOURCE)}
    if len(edges) != 225 or len(prior) != 225:
        raise RuntimeError(f"expected 225 edges and prior rows, got {len(edges)} and {len(prior)}")
    if {key(row) for row in edges} != set(prior):
        raise RuntimeError("edge and prior five-run key sets differ")
    for row in prior.values():
        for arm in ARMS:
            if len(row.get(arm) or []) != 5 or any(value is None for value in row[arm]):
                raise RuntimeError(f"prior arm is not five complete binary runs: {row['key']} {arm}")
    return edges, prior


def contexts(edges: list[dict[str, Any]]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    caches = {dataset: natural.load_ctx_cache(dataset) for dataset in {row["dataset"] for row in edges}}
    result: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in edges:
        edge_key = key(row)
        cached = caches[row["dataset"]].get(str(row["qid"]))
        if not cached:
            raise RuntimeError(f"missing cached context for {edge_key}")
        by_id = {core.entry_id(item): item for item in cached}
        ids = [str(value) for value in row["context_ids"] if str(value) in by_id]
        full = [by_id[value] for value in ids]
        excluded = set(map(str, row["target_ids"])) | {str(row["confuser_id"])}
        pool = [value for value in ids if value not in excluded]
        if not pool:
            raise RuntimeError(f"no random-deletion pool for {edge_key}")
        index = (13 + zlib.crc32(edge_key.encode("utf-8")) % 10000)
        import random

        random_id = random.Random(index).choice(pool)
        result[edge_key] = {
            "full": full,
            "delete_conf": [item for item in full if core.entry_id(item) != str(row["confuser_id"])],
            "delete_random": [item for item in full if core.entry_id(item) != random_id],
        }
    return result


def run_pass(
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


def protocol_hash(args: argparse.Namespace) -> str:
    return core.sha256_text(
        core.canonical_json(
            {
                "version": VERSION,
                "source_sha256": core.sha256_text(SOURCE.read_text(encoding="utf-8")),
                "edges_sha256": core.sha256_text(EDGES.read_text(encoding="utf-8")),
                "reader": args.reader_model,
                "judge": args.judge_model,
                "judge_prompt": JUDGE_PROMPT,
                "new_runs": N_NEW,
            }
        )
    )


def state_path(state_dir: Path, edge_key: str) -> Path:
    return state_dir / f"{core.sha256_text(edge_key)}.json"


def execute_edge(
    row: dict[str, Any], arm_contexts: dict[str, list[dict[str, Any]]],
    client: core.ChatClient, args: argparse.Namespace, state_dir: Path, proto_hash: str,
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
            "new_runs": {arm: [] for arm in ARMS},
            "status": "pending",
        }
        core.atomic_write_json(path, state)
    elif state.get("protocol_hash") != proto_hash:
        raise RuntimeError(f"resume protocol mismatch for {edge_key}")
    for arm in ARMS:
        while len([value for value in state["new_runs"][arm] if value.get("status") == "ok"]) < N_NEW:
            pass_index = len(state["new_runs"][arm]) + 6
            value = run_pass(row, arm_contexts[arm], pass_index, client, args)
            state["new_runs"][arm].append(value)
            core.atomic_write_json(path, state)
            if value.get("status") != "ok" and len(state["new_runs"][arm]) >= N_NEW + 3:
                break
    state["status"] = (
        "complete"
        if all(len([value for value in state["new_runs"][arm] if value.get("status") == "ok"]) >= N_NEW for arm in ARMS)
        else "partial"
    )
    core.atomic_write_json(path, state)
    return state


def beta_binomial_fit(successes: list[int], trials: int) -> dict[str, Any]:
    values = np.asarray(successes, dtype=float)

    def objective(log_params: np.ndarray) -> float:
        alpha, beta_value = np.exp(log_params)
        log_choose = gammaln(trials + 1) - gammaln(values + 1) - gammaln(trials - values + 1)
        likelihood = log_choose + betaln(values + alpha, trials - values + beta_value) - betaln(alpha, beta_value)
        return float(-np.sum(likelihood))

    mean = min(max(float(np.mean(values) / trials), 1e-3), 1 - 1e-3)
    fit = minimize(objective, np.log([mean * 4, (1 - mean) * 4]), method="Nelder-Mead")
    alpha, beta_value = np.exp(fit.x)
    posterior = []
    for value in values:
        a = alpha + value
        b = beta_value + trials - value
        posterior.append(
            {
                "mean": float(a / (a + b)),
                "low": float(beta.ppf(0.025, a, b)),
                "high": float(beta.ppf(0.975, a, b)),
            }
        )
    return {
        "alpha": float(alpha),
        "beta": float(beta_value),
        "population_mean": float(alpha / (alpha + beta_value)),
        "optimizer_success": bool(fit.success),
        "posterior": posterior,
    }


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    observed = sum(x == y for x, y in zip(a, b)) / len(a)
    pa = sum(a) / len(a)
    pb = sum(b) / len(b)
    expected = pa * pb + (1 - pa) * (1 - pb)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def wilson_width(k: int, n: int) -> float:
    z = 1.959963984540054
    p = k / n
    denominator = 1 + z * z / n
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return 2 * half


def exact_sign_test(positive: int, negative: int) -> float:
    """Two-sided exact sign test after dropping ties."""
    total = positive + negative
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, value) for value in range(min(positive, negative) + 1)) / (2**total)
    return min(1.0, 2 * tail)


def query_cluster_bootstrap_difference(
    rows: list[dict[str, Any]], seed: int = 13, draws: int = 10_000,
) -> list[float]:
    """Bootstrap the diagnosed-minus-random deletion accuracy difference by query."""
    clusters: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        difference = (sum(row["delete_conf"]) - sum(row["delete_random"])) / 10
        clusters[f"{row['dataset']}|{row['qid']}"].append(float(difference))
    keys = sorted(clusters)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(draws):
        sampled = rng.choice(keys, size=len(keys), replace=True)
        values = [value for cluster in sampled for value in clusters[str(cluster)]]
        estimates.append(float(np.mean(values)))
    return [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))]


def summarize(
    edges: list[dict[str, Any]], prior: dict[str, dict[str, Any]], states: list[dict[str, Any]],
    args: argparse.Namespace, proto_hash: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    state_by_key = {row["key"]: row for row in states}
    combined = []
    for edge in edges:
        edge_key = key(edge)
        state = state_by_key[edge_key]
        arms = {}
        for arm in ARMS:
            fresh = [bool(row["correct"]) for row in state["new_runs"][arm] if row.get("status") == "ok"][:N_NEW]
            arms[arm] = [bool(value) for value in prior[edge_key][arm]] + fresh
        combined.append(
            {
                "key": edge_key,
                "dataset": edge["dataset"],
                "qid": edge["qid"],
                "confuser_id": edge["confuser_id"],
                **arms,
            }
        )
    complete = [row for row in combined if all(len(row[arm]) == 10 for arm in ARMS)]
    full_wrong = [10 - sum(row["full"]) for row in complete]
    deletion_correct = [sum(row["delete_conf"]) for row in complete]
    random_correct = [sum(row["delete_random"]) for row in complete]
    full_model = beta_binomial_fit(full_wrong, 10)
    deletion_model = beta_binomial_fit(deletion_correct, 10)
    random_model = beta_binomial_fit(random_correct, 10)
    for index, row in enumerate(complete):
        row["posterior_P_confused_full"] = full_model["posterior"][index]
        row["posterior_P_correct_delete_conf"] = deletion_model["posterior"][index]
        row["posterior_P_correct_delete_random"] = random_model["posterior"][index]
    first = [sum(row["full"][:5]) <= 1 and sum(row["delete_conf"][:5]) >= 4 for row in complete]
    second = [sum(row["full"][5:]) <= 1 and sum(row["delete_conf"][5:]) >= 4 for row in complete]
    ten = [sum(row["full"]) <= 2 and sum(row["delete_conf"]) >= 8 for row in complete]
    two = [sum(row["full"][:2]) == 0 and sum(row["delete_conf"][:2]) == 2 for row in complete]
    per_edge_difference = [
        (sum(row["delete_conf"]) - sum(row["delete_random"])) / 10 for row in complete
    ]
    positive = sum(value > 0 for value in per_edge_difference)
    negative = sum(value < 0 for value in per_edge_difference)
    paired_conf_only = sum(
        conf and not random
        for row in complete
        for conf, random in zip(row["delete_conf"], row["delete_random"])
    )
    paired_random_only = sum(
        random and not conf
        for row in complete
        for conf, random in zip(row["delete_conf"], row["delete_random"])
    )
    widths = {}
    for n in (2, 5, 10):
        observed = [wilson_width(sum(row["full"][:n]), n) for row in complete]
        widths[str(n)] = {
            "median": float(np.median(observed)),
            "mean": float(np.mean(observed)),
            "max": float(np.max(observed)),
        }
    distribution = Counter(f"{value}/10" for value in full_wrong)
    report = {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "models": {"reader": args.reader_model, "judge": args.judge_model},
        "n_edges": len(combined),
        "n_complete": len(complete),
        "runs_per_arm": 10,
        "mean_empirical_P_confused_full": float(np.mean(np.asarray(full_wrong) / 10)),
        "mean_empirical_P_correct_delete_conf": float(np.mean(np.asarray(deletion_correct) / 10)),
        "mean_empirical_P_correct_delete_random": float(np.mean(np.asarray(random_correct) / 10)),
        "mean_empirical_removal_effect_conf": float(np.mean((np.asarray(deletion_correct) + np.asarray(full_wrong) - 10) / 10)),
        "mean_empirical_removal_effect_random": float(np.mean((np.asarray(random_correct) + np.asarray(full_wrong) - 10) / 10)),
        "confusion_count_distribution": dict(sorted(distribution.items())),
        "beta_binomial": {
            "P_confused_full": {key: value for key, value in full_model.items() if key != "posterior"},
            "P_correct_delete_conf": {key: value for key, value in deletion_model.items() if key != "posterior"},
            "P_correct_delete_random": {key: value for key, value in random_model.items() if key != "posterior"},
        },
        "split_half_high_confidence": {
            "first_5": sum(first),
            "second_5": sum(second),
            "both": sum(a and b for a, b in zip(first, second)),
            "agreement": sum(a == b for a, b in zip(first, second)) / len(first),
            "kappa": cohen_kappa(first, second),
        },
        "high_confidence_threshold_sensitivity": {
            "2_of_2_both_arms": sum(two),
            "4_of_5_both_arms": sum(first),
            "8_of_10_both_arms": sum(ten),
        },
        "ten_run_high_confidence_8_of_10_both_arms": sum(ten),
        "diagnosed_vs_random_deletion": {
            "mean_accuracy_difference": float(np.mean(per_edge_difference)),
            "query_cluster_bootstrap_95": query_cluster_bootstrap_difference(complete),
            "per_edge_positive": positive,
            "per_edge_negative": negative,
            "per_edge_ties": len(per_edge_difference) - positive - negative,
            "per_edge_exact_sign_p": exact_sign_test(positive, negative),
            "paired_run_confuser_only_correct": paired_conf_only,
            "paired_run_random_only_correct": paired_random_only,
            "paired_run_note": "Descriptive only; runs within a query are not independent.",
        },
        "wilson_interval_width_by_prefix_runs": widths,
        "api_key_persisted": False,
    }
    return complete, report


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--dry-run", action="store_true")
    value.add_argument("--summarize-only", action="store_true")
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
    edges, prior = source_data()
    arm_contexts = contexts(edges)
    proto_hash = protocol_hash(args)
    audit = {
        "protocol_version": VERSION,
        "edges": len(edges),
        "prior_runs": 5,
        "new_runs": N_NEW,
        "arms": list(ARMS),
        "planned_reader_judge_pairs": len(edges) * len(ARMS) * N_NEW,
        "mode": "dry-run" if args.dry_run else "run",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    core.atomic_write_json(args.out / "input_audit.json", audit)
    if args.dry_run:
        print(json.dumps(audit, indent=2))
        return 0
    state_dir = args.out / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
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
                if index % 20 == 0 or index == len(futures):
                    core.log(f"edge calibration progress {index}/{len(futures)}")
    states = [core.load_case_state(state_path(state_dir, key(row))) for row in edges]
    materialized = [row for row in states if row is not None]
    combined, report = summarize(edges, prior, materialized, args, proto_hash)
    core.atomic_write_text(
        args.out / "per_edge_10run.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in combined),
    )
    core.atomic_write_json(args.out / "report.json", report)
    return 0 if report["n_complete"] == len(edges) else 1


if __name__ == "__main__":
    raise SystemExit(main())
