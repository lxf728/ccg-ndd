from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from src.audit.auditor import RESULTS_DIR as AUDIT_RESULTS_DIR
from src.common import llm_client
from src.common.tokens import count_tokens
from src.eval.answer import answer_and_judge, run_batch
from src.eval.kill_criterion import holm_adjust, mcnemar_exact
from src.eval.splits import load_audit
from src.eval.stats import cluster_bootstrap
from src.repair.edit_selectors import _edge_confusers, _edge_targets, _pair_id, build_shared_pool, load_entries, select_pairs
from src.repair.ndd import generate_ndd_cues, parse_ndd_output
from src.store.datasets import processed_dir


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "per_edge_repair"
STRATEGIES = ("no_edit", "ccg_ndd", "ccg_deletion", "uniform_ctx", "sim_edit")
NATURAL_DATASETS = ("locomo", "longmemeval")
SEEDS = (13, 42)


@dataclass(frozen=True)
class EdgeUnit:
    edge_id: str
    dataset: str
    question_id: str
    haystack_id: str
    confuser_id: str
    target_ids: tuple[str, ...]
    confuser_type: str
    source_edge_type: str

    def to_json(self) -> dict[str, Any]:
        row = asdict(self)
        row["target_ids"] = list(self.target_ids)
        return row


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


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


def _budget_config() -> dict[str, Any]:
    path = PROJECT_ROOT / "configs" / "budget" / "default.yaml"
    values: dict[str, Any] = {"B_store_delta": 0.02, "cue_T": 25}
    if path.exists():
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()
            if key not in values:
                continue
            values[key] = float(value) if "." in value else int(value)
    return {"B_store_delta": float(values["B_store_delta"]), "cue_T": int(values["cue_T"])}


def _load_ledgers(dataset: str, seeds: tuple[int, ...] = SEEDS) -> dict[int, list[dict[str, Any]]]:
    ledgers = {
        seed: _read_jsonl(AUDIT_RESULTS_DIR / dataset / f"ledger_seed{seed}.jsonl")
        for seed in seeds
    }
    missing = [seed for seed, rows in ledgers.items() if not rows]
    if missing:
        raise FileNotFoundError(f"Missing audit ledgers for {dataset}, seeds={missing}")
    return ledgers


def _query_lookup(dataset: str) -> dict[str, dict[str, Any]]:
    return {str(row["question_id"]): row for row in load_audit(dataset)}


def _ledger_by_qid(ledger: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["question_id"]): row for row in ledger}


def _suite_entry_type(entry: dict[str, Any]) -> str:
    blob = " ".join([str(entry.get("entry_id", ""))] + [str(value) for value in entry.get("source_ids", []) or []])
    if "::filler_" in blob:
        return "filler"
    if "::distractor" in blob:
        return "designed_distractor"
    if "::target" in blob:
        return "target"
    return "other"


def _confuser_type(dataset: str, entry: dict[str, Any]) -> str:
    if dataset == "suite":
        return _suite_entry_type(entry)
    return "natural_confuser"


def load_edge_units(dataset: str, single_only: bool = True) -> tuple[list[EdgeUnit], dict[str, Any]]:
    entries = load_entries(dataset)
    queries = _query_lookup(dataset)
    raw_edges = _read_jsonl(AUDIT_RESULTS_DIR / dataset / "edges.jsonl")
    units: list[EdgeUnit] = []
    skipped = Counter()
    for idx, edge in enumerate(raw_edges):
        source_type = str(edge.get("type", ""))
        if single_only and source_type != "single":
            skipped[source_type or "unknown"] += 1
            continue
        confusers = _edge_confusers(edge)
        if len(confusers) != 1:
            skipped["non_single_confuser"] += 1
            continue
        targets = tuple(_edge_targets(edge))
        if not targets:
            skipped["missing_target"] += 1
            continue
        qid = str(edge["question_id"])
        confuser = confusers[0]
        query = queries.get(qid, {})
        edge_id = f"{dataset}::{qid}::{confuser}::{'|'.join(targets)}::{idx}"
        units.append(
            EdgeUnit(
                edge_id=edge_id,
                dataset=dataset,
                question_id=qid,
                haystack_id=str(query.get("haystack_id", qid)),
                confuser_id=confuser,
                target_ids=targets,
                confuser_type=_confuser_type(dataset, entries.get(confuser, {})),
                source_edge_type=source_type,
            )
        )
    summary = {
        "raw_edges": len(raw_edges),
        "edge_units": len(units),
        "skipped_edges": dict(sorted(skipped.items())),
        "single_only": single_only,
    }
    return units, summary


def _store_token_total(entries: dict[str, dict[str, Any]]) -> int:
    return sum(int(entry.get("token_count", 0)) for entry in entries.values())


def sim_selected_edge_ids(dataset: str, edge_units: list[EdgeUnit]) -> tuple[set[str], dict[str, Any]]:
    entries = load_entries(dataset)
    pool, pool_summary = build_shared_pool(dataset, entries=entries)
    budget = _budget_config()
    budget_tokens = int(_store_token_total(entries) * budget["B_store_delta"])
    selected = select_pairs(pool, "sim_cos", budget_tokens=budget_tokens, cue_T=int(budget["cue_T"]))
    selected_pair_ids = {pair.pair_id for pair in selected}
    selected_edges = set()
    for edge in edge_units:
        if any(_pair_id(edge.confuser_id, target_id)[0] in selected_pair_ids for target_id in edge.target_ids):
            selected_edges.add(edge.edge_id)
    return selected_edges, {
        "sim_selected_pairs": len(selected_pair_ids),
        "edge_units": len(edge_units),
        "selected_edge_units": len(selected_edges),
        "selection_recall": len(selected_edges) / len(edge_units) if edge_units else 0.0,
        "store_budget_tokens": budget_tokens,
        "pool": pool_summary,
    }


def _context_entries(row: dict[str, Any], entries: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [dict(entries[entry_id]) for entry_id in row.get("C_entry_ids", []) if entry_id in entries]


def _timestamp_group(rows: Iterable[dict[str, Any]]) -> str:
    values = [str(row.get("timestamp", "")) for row in rows if row.get("timestamp")]
    return "; ".join(values[:2])


def _text_group(rows: Iterable[dict[str, Any]]) -> str:
    return "\n\n".join(str(row.get("text", "")) for row in rows)


def _cue_line(cue: str) -> str:
    return f"NDD cue: {cue.strip()}"


def _append_cue(entry: dict[str, Any], cue: str) -> dict[str, Any]:
    row = dict(entry)
    addition = _cue_line(cue)
    row["text"] = f"{row.get('text', '')}\n{addition}"
    row["token_count"] = int(row.get("token_count", 0)) + count_tokens(addition, allow_fallback=True)
    return row


def _apply_cues(context: list[dict[str, Any]], cue_by_entry: dict[str, str]) -> list[dict[str, Any]]:
    output = []
    for entry in context:
        entry_id = str(entry.get("entry_id", ""))
        cue = cue_by_entry.get(entry_id)
        output.append(_append_cue(entry, cue) if cue else dict(entry))
    return output


def _build_ndd_cues(edge: EdgeUnit, entries: dict[str, dict[str, Any]], T: int, seed: int) -> dict[str, str]:
    targets = [entries[target_id] for target_id in edge.target_ids if target_id in entries]
    confuser = entries[edge.confuser_id]
    cues = generate_ndd_cues(
        text_i=_text_group(targets),
        text_j=str(confuser.get("text", "")),
        ts_i=_timestamp_group(targets),
        ts_j=str(confuser.get("timestamp", "")),
        T=T,
        seed=seed,
    )
    cue_by_entry = {target_id: cues.cue_i for target_id in edge.target_ids}
    cue_by_entry[edge.confuser_id] = cues.cue_j
    return cue_by_entry


def _uniform_prompt(entry: dict[str, Any], T: int) -> str:
    template = (PROJECT_ROOT / "prompts" / "uniform_ctx.txt").read_text(encoding="utf-8")
    return template.replace("{T}", str(T)).replace("{ts}", str(entry.get("timestamp", ""))).replace("{text}", str(entry.get("text", "")))


def _uniform_cue(entry: dict[str, Any], T: int, seed: int) -> str:
    raw, _cache_hit, _usage = llm_client.chat_with_info(
        "reader_s",
        [{"role": "user", "content": _uniform_prompt(entry, T)}],
        seed=seed,
        max_tokens=max(32, T * 2),
    )
    cue, _unused = parse_ndd_output(f"CUE_A: {raw} / CUE_B: {raw}", T=T)
    return cue


def _build_uniform_cues(context: list[dict[str, Any]], T: int, seed: int) -> dict[str, str]:
    budget = T * 2
    used = 0
    cues: dict[str, str] = {}
    for entry in context:
        cue = _uniform_cue(entry, T=T, seed=seed)
        cost = count_tokens(_cue_line(cue), allow_fallback=True)
        if cues and used + cost > budget:
            break
        if cost > budget:
            continue
        cues[str(entry["entry_id"])] = cue
        used += cost
        if used >= budget:
            break
    return cues


def _strategy_context(
    strategy: str,
    edge: EdgeUnit,
    base_context: list[dict[str, Any]],
    entries: dict[str, dict[str, Any]],
    ndd_cues: dict[str, str],
    sim_selected: set[str],
    T: int,
    seed: int,
) -> list[dict[str, Any]]:
    if strategy == "no_edit":
        return [dict(entry) for entry in base_context]
    if strategy == "ccg_deletion":
        return [dict(entry) for entry in base_context if str(entry.get("entry_id")) != edge.confuser_id]
    if strategy == "ccg_ndd":
        return _apply_cues(base_context, ndd_cues)
    if strategy == "sim_edit":
        return _apply_cues(base_context, ndd_cues) if edge.edge_id in sim_selected else [dict(entry) for entry in base_context]
    if strategy == "uniform_ctx":
        return _apply_cues(base_context, _build_uniform_cues(base_context, T=T, seed=seed))
    raise ValueError(f"Unknown per-edge strategy: {strategy}")


def evaluate_edge_repairs(
    dataset: str,
    edge_units: list[EdgeUnit],
    sim_selected: set[str],
    workers: int = 16,
) -> list[dict[str, Any]]:
    entries = load_entries(dataset)
    ledgers = _load_ledgers(dataset)
    by_seed_qid = {seed: _ledger_by_qid(rows) for seed, rows in ledgers.items()}
    queries = _query_lookup(dataset)
    T = int(_budget_config()["cue_T"])
    jobs = []
    ndd_by_edge = {
        edge.edge_id: _build_ndd_cues(edge, entries, T=T, seed=13)
        for edge in edge_units
    }
    for edge in edge_units:
        query = queries[edge.question_id]
        for strategy in STRATEGIES:
            for seed in SEEDS:
                row = by_seed_qid[seed].get(edge.question_id)
                if row is None:
                    continue
                base_context = _context_entries(row, entries)
                context = _strategy_context(
                    strategy,
                    edge,
                    base_context,
                    entries,
                    ndd_by_edge[edge.edge_id],
                    sim_selected,
                    T=T,
                    seed=seed,
                )
                jobs.append((edge, strategy, seed, query, context))

    def run(job: tuple[EdgeUnit, str, int, dict[str, Any], list[dict[str, Any]]]) -> dict[str, Any]:
        edge, strategy, seed, query, context = job
        result = answer_and_judge(
            question=str(query.get("question", "")),
            gold=str(query.get("gold", "")),
            entries=context,
            is_abstention=bool(query.get("is_abstention", False)),
            seed=seed,
        )
        return {
            **edge.to_json(),
            "strategy": strategy,
            "seed": seed,
            "correct": bool(result.correct),
            "answer": result.answer,
            "cache_hits": result.cache_hits,
            "cache_misses": result.cache_misses,
            "sim_selected": edge.edge_id in sim_selected,
        }

    return run_batch(jobs, run, max_workers=workers)


def _stable_strategy_flags(eval_rows: list[dict[str, Any]]) -> dict[str, dict[str, bool]]:
    by_strategy_edge: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for row in eval_rows:
        by_strategy_edge[str(row["strategy"])][str(row["edge_id"])].append(bool(row.get("correct")))
    return {
        strategy: {edge_id: bool(values) and all(values) for edge_id, values in edge_rows.items()}
        for strategy, edge_rows in by_strategy_edge.items()
    }


def _rate(values: Iterable[bool]) -> float:
    rows = list(values)
    return sum(1 for value in rows if value) / len(rows) if rows else 0.0


def _strategy_summary(edge_units: list[EdgeUnit], flags: dict[str, dict[str, bool]], bootstrap_b: int) -> dict[str, Any]:
    output = {}
    for strategy in STRATEGIES:
        rows = [
            {"edge_id": edge.edge_id, "question_id": edge.question_id, "repaired": bool(flags.get(strategy, {}).get(edge.edge_id, False))}
            for edge in edge_units
        ]
        output[strategy] = {
            "n": len(rows),
            "repaired": sum(1 for row in rows if row["repaired"]),
            "repair_rate": cluster_bootstrap(
                rows,
                cluster_fn=lambda row: str(row["question_id"]),
                metric_fn=lambda sample: _rate(row["repaired"] for row in sample),
                b=bootstrap_b,
            ),
        }
    return output


def _mcnemar_family(edge_units: list[EdgeUnit], flags: dict[str, dict[str, bool]]) -> tuple[dict[str, Any], dict[str, Any]]:
    ccg = flags.get("ccg_ndd", {})
    tests = {}
    p_values = {}
    for control in ("no_edit", "ccg_deletion", "uniform_ctx", "sim_edit"):
        left = [bool(ccg.get(edge.edge_id, False)) for edge in edge_units]
        right = [bool(flags.get(control, {}).get(edge.edge_id, False)) for edge in edge_units]
        test = mcnemar_exact(left, right)
        tests[f"ccg_ndd_vs_{control}"] = test
        p_values[f"ccg_ndd_vs_{control}"] = float(test["p"])
    return tests, holm_adjust(p_values)


def _edge_outcomes(edge_units: list[EdgeUnit], flags: dict[str, dict[str, bool]], sim_selected_edges: set[str]) -> list[dict[str, Any]]:
    outcomes = []
    for edge in edge_units:
        outcomes.append(
            {
                **edge.to_json(),
                "repaired": {
                    strategy: bool(flags.get(strategy, {}).get(edge.edge_id, False))
                    for strategy in STRATEGIES
                },
                "sim_selected": edge.edge_id in sim_selected_edges,
            }
        )
    return outcomes


def deletion_g1_cost(dataset: str, edge_units: list[EdgeUnit]) -> dict[str, Any]:
    evidence = _read_json(processed_dir(dataset) / "evidence_map.json")
    qids_by_entry: dict[str, set[str]] = defaultdict(set)
    for qid, entry_ids in evidence.items():
        for entry_id in entry_ids:
            qids_by_entry[str(entry_id)].add(str(qid))
    edge_costs = []
    unique_harmed: set[str] = set()
    for edge in edge_units:
        qids = sorted(qid for qid in qids_by_entry.get(edge.confuser_id, set()) if qid != edge.question_id)
        unique_harmed.update(qids)
        edge_costs.append({"edge_id": edge.edge_id, "confuser_id": edge.confuser_id, "other_evidence_queries": qids, "count": len(qids)})
    return {
        "definition": "potential_queries_that_use_deleted_confuser_as_evidence_excluding_the_edge_query",
        "edge_cost_total": sum(row["count"] for row in edge_costs),
        "unique_other_evidence_queries": len(unique_harmed),
        "edge_costs": edge_costs,
    }


def _stratified_summary(edge_units: list[EdgeUnit], flags: dict[str, dict[str, bool]], bootstrap_b: int) -> dict[str, Any]:
    by_type: dict[str, list[EdgeUnit]] = defaultdict(list)
    for edge in edge_units:
        by_type[edge.confuser_type].append(edge)
    return {
        confuser_type: _strategy_summary(rows, flags, bootstrap_b)
        for confuser_type, rows in sorted(by_type.items())
    }


def summarize_edge_repairs(
    dataset: str,
    edge_units: list[EdgeUnit],
    eval_rows: list[dict[str, Any]],
    sim_summary: dict[str, Any],
    bootstrap_b: int = 1000,
    stratify_confuser: bool = False,
) -> dict[str, Any]:
    flags = _stable_strategy_flags(eval_rows)
    sim_selected_edges = {str(row["edge_id"]) for row in eval_rows if row.get("sim_selected")}
    mcnemar, holm = _mcnemar_family(edge_units, flags)
    report = {
        "dataset": dataset,
        "edge_units": len(edge_units),
        "strategies": _strategy_summary(edge_units, flags, bootstrap_b),
        "mcnemar": mcnemar,
        "holm": holm,
        "edge_outcomes": _edge_outcomes(edge_units, flags, sim_selected_edges),
        "sim_selection": sim_summary,
        "deletion_g1_cost": deletion_g1_cost(dataset, edge_units),
        "new_introduced_failures": {
            "status": "not_run_in_per_edge_v1",
            "reason": "per-edge edits are evaluated on the diagnosed edge context; neighbor-query harm is reported as deletion_g1_cost potential evidence harm.",
        },
    }
    if stratify_confuser:
        report["by_confuser_type"] = _stratified_summary(edge_units, flags, bootstrap_b)
    return report


def write_pooled_report(bootstrap_b: int = 1000) -> dict[str, Any] | None:
    reports = []
    for dataset in NATURAL_DATASETS:
        path = RESULTS_DIR / dataset / "report.json"
        if not path.exists():
            return None
        reports.append(_read_json(path))
    outcomes = [
        row
        for report in reports
        for row in report.get("edge_outcomes", [])
    ]
    edge_units = [
        EdgeUnit(
            edge_id=str(row["edge_id"]),
            dataset=str(row["dataset"]),
            question_id=str(row["question_id"]),
            haystack_id=str(row["haystack_id"]),
            confuser_id=str(row["confuser_id"]),
            target_ids=tuple(str(value) for value in row.get("target_ids", [])),
            confuser_type=str(row.get("confuser_type", "natural_confuser")),
            source_edge_type=str(row.get("source_edge_type", "single")),
        )
        for row in outcomes
    ]
    flags = {
        strategy: {
            str(row["edge_id"]): bool((row.get("repaired") or {}).get(strategy, False))
            for row in outcomes
        }
        for strategy in STRATEGIES
    }
    mcnemar, holm = _mcnemar_family(edge_units, flags)
    sim_selected = sum(int(row.get("sim_selected", False)) for row in outcomes)
    pooled = {
        "datasets": list(NATURAL_DATASETS),
        "edge_units": len(edge_units),
        "strategies": _strategy_summary(edge_units, flags, bootstrap_b),
        "mcnemar": mcnemar,
        "holm": holm,
        "sim_selection": {
            "selected_edge_units": sim_selected,
            "edge_units": len(edge_units),
            "selection_recall": sim_selected / len(edge_units) if edge_units else 0.0,
        },
        "deletion_g1_cost": {
            "edge_cost_total": sum(int(report.get("deletion_g1_cost", {}).get("edge_cost_total", 0)) for report in reports),
            "unique_other_evidence_queries_sum_by_dataset": sum(int(report.get("deletion_g1_cost", {}).get("unique_other_evidence_queries", 0)) for report in reports),
        },
    }
    out = RESULTS_DIR / "report_pooled.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(pooled, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return pooled


def run_per_edge_repair(
    dataset: str,
    workers: int = 16,
    bootstrap_b: int = 1000,
    stratify_confuser: bool = False,
    plan_only: bool = False,
) -> dict[str, Any]:
    out_dir = RESULTS_DIR / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    edge_units, edge_summary = load_edge_units(dataset, single_only=True)
    sim_selected, sim_summary = sim_selected_edge_ids(dataset, edge_units)
    report: dict[str, Any] = {
        "dataset": dataset,
        "edge_source": edge_summary,
        "edge_units": len(edge_units),
        "sim_selection": sim_summary,
    }
    if plan_only:
        report["status"] = "plan_only_no_llm_reaudit"
        report["deletion_g1_cost"] = deletion_g1_cost(dataset, edge_units)
        (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        return report

    rows = evaluate_edge_repairs(dataset, edge_units, sim_selected, workers=workers)
    _write_jsonl(out_dir / "edge_eval.jsonl", rows)
    report = {
        **report,
        **summarize_edge_repairs(
            dataset,
            edge_units,
            rows,
            sim_summary,
            bootstrap_b=bootstrap_b,
            stratify_confuser=stratify_confuser,
        ),
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    if dataset in NATURAL_DATASETS:
        write_pooled_report(bootstrap_b=bootstrap_b)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["locomo", "longmemeval", "suite"], required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--bootstrap-b", type=int, default=1000)
    parser.add_argument("--stratify-confuser", action="store_true")
    parser.add_argument("--plan-only", action="store_true", help="write edge counts, Sim recall, and deletion G1 potential harm without LLM re-audit")
    args = parser.parse_args()
    report = run_per_edge_repair(
        args.dataset,
        workers=args.workers,
        bootstrap_b=args.bootstrap_b,
        stratify_confuser=args.stratify_confuser,
        plan_only=args.plan_only,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
