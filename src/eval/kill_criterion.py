from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from src.audit.auditor import audit_one
from src.eval.answer import answer_and_judge, run_batch
from src.eval.stats import cluster_bootstrap
from src.repair.edit_selectors import _edge_confusers, load_entries
from src.retrieve.hybrid import HybridRetriever
from src.store.datasets import processed_dir


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
REPAIR_DIR = PROJECT_ROOT / "results" / "repair"
RESULTS_DIR = PROJECT_ROOT / "results" / "kill_criterion"
CONFUSION_CATEGORIES = {"single_source_confusion", "multi_source_confusion"}
STRATEGIES = ("ccg", "sim_cos", "sim_qd")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _load_final_queries(dataset: str) -> list[dict[str, Any]]:
    return json.loads((SPLIT_DIR / f"{dataset}_test.json").read_text(encoding="utf-8"))


def _load_evidence_map(dataset: str) -> dict[str, list[str]]:
    return json.loads((processed_dir(dataset) / "evidence_map.json").read_text(encoding="utf-8"))


def _load_store(path: Path) -> dict[str, dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return {str(row["entry_id"]): row for row in (json.loads(line) for line in fh if line.strip())}


def _original_entries(dataset: str) -> dict[str, dict[str, Any]]:
    return _load_store(processed_dir(dataset) / "store.jsonl")


def _prepare_final_audit(dataset: str, limit: int | None = None) -> tuple[list[tuple[dict[str, Any], list[str], list[dict[str, Any]]]], dict[str, dict[str, Any]]]:
    entries_by_id = _original_entries(dataset)
    evidence_map = _load_evidence_map(dataset)
    retriever = HybridRetriever.from_dataset(dataset)
    queries = [query for query in _load_final_queries(dataset) if not query.get("is_abstention")]
    if limit is not None:
        queries = queries[:limit]
    prepared = []
    for query in queries:
        qid = str(query["question_id"])
        evidence_ids = [entry_id for entry_id in evidence_map.get(qid, []) if entry_id in entries_by_id]
        retrieved = retriever.retrieve(qid, str(query.get("question", "")))
        prepared.append((query, evidence_ids, retrieved))
    return prepared, entries_by_id


def run_original_final_audit(
    dataset: str,
    seeds: tuple[int, ...] = (13, 42),
    workers: int = 16,
    limit: int | None = None,
) -> dict[str, Any]:
    out_dir = RESULTS_DIR / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    prepared, entries_by_id = _prepare_final_audit(dataset, limit=limit)
    seed_summaries = {}
    for seed in seeds:
        def run(item: tuple[dict[str, Any], list[str], list[dict[str, Any]]]) -> dict[str, Any]:
            query, evidence_ids, retrieved = item
            return audit_one(query, evidence_ids, retrieved, entries_by_id, seed=seed, forced_context=False)

        rows = run_batch(prepared, run, max_workers=workers)
        _write_jsonl(out_dir / f"original_ledger_seed{seed}.jsonl", rows)
        counts = Counter(str(row.get("category")) for row in rows)
        seed_summaries[str(seed)] = {
            "queries": len(rows),
            "category_counts": dict(sorted(counts.items())),
            "confusion_failures": sum(counts.get(category, 0) for category in CONFUSION_CATEGORIES),
        }
    summary = {"dataset": dataset, "seeds": list(seeds), "limit": limit, "seed_summaries": seed_summaries}
    (out_dir / "original_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def _load_original_ledgers(dataset: str, seeds: tuple[int, ...]) -> dict[int, list[dict[str, Any]]]:
    out_dir = RESULTS_DIR / dataset
    ledgers = {seed: _read_jsonl(out_dir / f"original_ledger_seed{seed}.jsonl") for seed in seeds}
    if any(not rows for rows in ledgers.values()):
        raise FileNotFoundError(f"Missing original final-audit ledgers under {out_dir}; run without --analysis-only first.")
    return ledgers


def _stable_ids(ledgers: dict[int, list[dict[str, Any]]], categories: set[str]) -> set[str]:
    sets = []
    for rows in ledgers.values():
        sets.append({str(row["question_id"]) for row in rows if str(row.get("category")) in categories})
    return set.intersection(*sets) if sets else set()


def _query_lookup(dataset: str) -> dict[str, dict[str, Any]]:
    return {str(query["question_id"]): query for query in _load_final_queries(dataset)}


def _baseline_contexts(ledgers: dict[int, list[dict[str, Any]]]) -> dict[int, dict[str, list[str]]]:
    output: dict[int, dict[str, list[str]]] = {}
    for seed, rows in ledgers.items():
        output[seed] = {str(row["question_id"]): [str(entry_id) for entry_id in row.get("C_entry_ids", [])] for row in rows}
    return output


def evaluate_strategy_fixed_contexts(
    dataset: str,
    strategy: str,
    store_path: Path,
    ledgers: dict[int, list[dict[str, Any]]],
    workers: int = 16,
) -> list[dict[str, Any]]:
    entries_by_id = _load_store(store_path)
    queries = _query_lookup(dataset)
    contexts = _baseline_contexts(ledgers)
    jobs = []
    for seed, qid_to_context in contexts.items():
        for qid, c_ids in qid_to_context.items():
            query = queries[qid]
            entries = [entries_by_id[entry_id] for entry_id in c_ids if entry_id in entries_by_id]
            jobs.append((seed, query, entries))

    def run(item: tuple[int, dict[str, Any], list[dict[str, Any]]]) -> dict[str, Any]:
        seed, query, entries = item
        result = answer_and_judge(
            question=str(query.get("question", "")),
            gold=str(query.get("gold", "")),
            entries=entries,
            is_abstention=bool(query.get("is_abstention", False)),
            seed=seed,
        )
        return {
            "strategy": strategy,
            "seed": seed,
            "question_id": str(query["question_id"]),
            "haystack_id": str(query.get("haystack_id", query["question_id"])),
            "correct": bool(result.correct),
            "answer": result.answer,
            "cache_hits": result.cache_hits,
            "cache_misses": result.cache_misses,
        }

    return run_batch(jobs, run, max_workers=workers)


def _stable_correct(eval_rows: list[dict[str, Any]]) -> dict[str, bool]:
    by_qid: dict[str, list[bool]] = defaultdict(list)
    for row in eval_rows:
        by_qid[str(row["question_id"])].append(bool(row.get("correct")))
    return {qid: bool(values) and all(values) for qid, values in by_qid.items()}


def mcnemar_exact(left: list[bool], right: list[bool]) -> dict[str, Any]:
    if len(left) != len(right):
        raise ValueError("McNemar inputs must have equal length")
    b = sum(1 for a, c in zip(left, right) if a and not c)
    c = sum(1 for a, c_ in zip(left, right) if (not a) and c_)
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p": 1.0}
    tail = sum(math.comb(n, k) * (0.5 ** n) for k in range(0, min(b, c) + 1))
    return {"b": b, "c": c, "p": min(1.0, 2 * tail)}


def _rate(successes: int, total: int) -> float:
    return successes / total if total else 0.0


def recovery_summary(
    dataset: str,
    ledgers: dict[int, list[dict[str, Any]]],
    eval_by_strategy: dict[str, list[dict[str, Any]]],
    bootstrap_b: int = 1000,
) -> dict[str, Any]:
    f_test = _stable_ids(ledgers, CONFUSION_CATEGORIES)
    stable_success_original = _stable_ids(ledgers, {"no_failure"})
    stable_by_strategy = {strategy: _stable_correct(rows) for strategy, rows in eval_by_strategy.items()}

    strategies = {}
    for strategy, stable_correct in stable_by_strategy.items():
        recovered = {qid for qid in f_test if stable_correct.get(qid, False)}
        introduced = {qid for qid in stable_success_original if not stable_correct.get(qid, False)}
        strategies[strategy] = {
            "f_test": len(f_test),
            "recovered": len(recovered),
            "recovery_rate": _rate(len(recovered), len(f_test)),
            "original_success_questions": len(stable_success_original),
            "new_failures": len(introduced),
            "new_failure_rate": _rate(len(introduced), len(stable_success_original)),
        }

    paired_rows = []
    q_lookup = _query_lookup(dataset)
    ccg = stable_by_strategy.get("ccg", {})
    sim = stable_by_strategy.get("sim_cos", {})
    for qid in sorted(f_test):
        query = q_lookup.get(qid, {})
        paired_rows.append(
            {
                "question_id": qid,
                "haystack_id": str(query.get("haystack_id", qid)),
                "ccg": bool(ccg.get(qid, False)),
                "sim_cos": bool(sim.get(qid, False)),
            }
        )

    def ratio_metric(rows: list[dict[str, Any]]) -> float:
        ccg_rate = _rate(sum(1 for row in rows if row["ccg"]), len(rows))
        sim_rate = _rate(sum(1 for row in rows if row["sim_cos"]), len(rows))
        return sim_rate / ccg_rate if ccg_rate else 0.0

    ccg_rate = strategies.get("ccg", {}).get("recovery_rate", 0.0)
    sim_rate = strategies.get("sim_cos", {}).get("recovery_rate", 0.0)
    ratio = sim_rate / ccg_rate if ccg_rate else None
    ratio_ci = cluster_bootstrap(
        paired_rows,
        cluster_fn=lambda row: str(row["haystack_id"]),
        metric_fn=ratio_metric,
        b=bootstrap_b,
    ) if paired_rows else {"estimate": 0.0, "low": 0.0, "high": 0.0}
    return {
        "dataset": dataset,
        "f_test_questions": len(f_test),
        "stable_original_success_questions": len(stable_success_original),
        "strategies": strategies,
        "ccg_vs_sim_cos": {
            "ratio": ratio,
            "ratio_ci": ratio_ci,
            "recovery_rate_difference_pp": (ccg_rate - sim_rate) * 100,
            "mcnemar": mcnemar_exact([row["ccg"] for row in paired_rows], [row["sim_cos"] for row in paired_rows]) if paired_rows else {"b": 0, "c": 0, "p": 1.0},
            "ratio_reliability": "unreliable_ccg_recovery_below_0.1" if ccg_rate < 0.1 else "ok",
        },
        "paired_rows": paired_rows,
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, dict[str, float | int]]:
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    m = len(ordered)
    adjusted: dict[str, dict[str, float | int]] = {}
    running = 0.0
    for idx, (name, p_value) in enumerate(ordered):
        adj = min(1.0, (m - idx) * p_value)
        running = max(running, adj)
        adjusted[name] = {"rank": idx + 1, "raw_p": p_value, "holm_p": running}
    return adjusted


def _suite_entry_type(entry: dict[str, Any]) -> str:
    blob = " ".join([str(entry.get("entry_id", ""))] + [str(value) for value in entry.get("source_ids", []) or []])
    if "::filler_" in blob:
        return "filler"
    if "::distractor" in blob:
        return "designed_distractor"
    if "::target" in blob:
        return "target"
    return "other"


def suite_confuser_composition() -> dict[str, Any]:
    entries = load_entries("suite")
    edges = _read_jsonl(PROJECT_ROOT / "results" / "audit" / "suite" / "edges.jsonl")
    slot_counts: Counter[str] = Counter()
    single_counts: Counter[str] = Counter()
    edge_types: dict[str, set[str]] = defaultdict(set)
    for edge in edges:
        confuser_types = []
        for confuser in _edge_confusers(edge):
            label = _suite_entry_type(entries.get(confuser, {}))
            confuser_types.append(label)
            slot_counts[label] += 1
            edge_types[str(edge["question_id"])].add(label)
        if edge.get("type") == "single":
            for label in confuser_types:
                single_counts[label] += 1
    return {
        "edges": len(edges),
        "confuser_slot_counts": dict(sorted(slot_counts.items())),
        "single_source_counts": dict(sorted(single_counts.items())),
        "question_confuser_types": {qid: sorted(values) for qid, values in sorted(edge_types.items())},
    }


def run_kill_criterion(
    dataset: str,
    workers: int = 16,
    bootstrap_b: int = 1000,
    limit: int | None = None,
    analysis_only: bool = False,
    stratify_confuser: bool = False,
) -> dict[str, Any]:
    seeds = (13, 42)
    out_dir = RESULTS_DIR / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    if not analysis_only:
        run_original_final_audit(dataset, seeds=seeds, workers=workers, limit=limit)
    ledgers = _load_original_ledgers(dataset, seeds)

    eval_by_strategy: dict[str, list[dict[str, Any]]] = {}
    for strategy in STRATEGIES:
        store_path = REPAIR_DIR / dataset / f"{strategy}_store.jsonl"
        if not store_path.exists():
            raise FileNotFoundError(f"Missing edited store for {strategy}: {store_path}. Run src.repair.build_edits first.")
        rows = evaluate_strategy_fixed_contexts(dataset, strategy, store_path, ledgers, workers=workers)
        eval_by_strategy[strategy] = rows
        _write_jsonl(out_dir / f"{strategy}_eval.jsonl", rows)

    report = recovery_summary(dataset, ledgers, eval_by_strategy, bootstrap_b=bootstrap_b)
    report["holm"] = holm_adjust({"locomo_ccg_vs_sim_cos": report["ccg_vs_sim_cos"]["mcnemar"]["p"]})
    if stratify_confuser and dataset == "suite":
        report["suite_confuser_composition"] = suite_confuser_composition()
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["locomo", "suite"], required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--bootstrap-b", type=int, default=1000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--analysis-only", action="store_true")
    parser.add_argument("--stratify-confuser", action="store_true")
    args = parser.parse_args()
    report = run_kill_criterion(
        args.dataset,
        workers=args.workers,
        bootstrap_b=args.bootstrap_b,
        limit=args.limit,
        analysis_only=args.analysis_only,
        stratify_confuser=args.stratify_confuser,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
