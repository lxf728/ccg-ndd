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
from src.eval.ndd_strength_probe import generate_directive_cues
from src.eval.splits import load_audit
from src.eval.stats import wilson_ci
from src.repair.edit_selectors import (
    CandidatePair,
    _edge_confusers,
    _edge_targets,
    _pair_id,
    build_shared_pool,
    load_entries,
)
from src.repair.ndd import generate_ndd_cues, parse_ndd_output
from src.store.datasets import processed_dir


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "full_h2"
SUITE_PATH = PROJECT_ROOT / "data" / "suite" / "processed" / "suite.jsonl"
STORE_PATH = PROJECT_ROOT / "data" / "suite" / "processed" / "store.jsonl"
NATURAL_DATASETS = ("locomo", "longmemeval")
SEEDS = (13, 42)
STRATEGIES = (
    "no_edit",
    "ccg_ndd_directive",
    "ccg_ndd_descriptive",
    "ccg_deletion",
    "uniform_ctx",
    "sim_edit",
)
G1A_STRATEGIES = ("ccg_ndd_directive", "ccg_ndd_descriptive", "uniform_ctx", "ccg_deletion")
G1B_STRATEGIES = ("no_edit", "ccg_ndd_directive", "ccg_deletion")
STABLE_CONDITIONS = ("evidence_only", "full_context", "without_confuser")


@dataclass(frozen=True)
class H2EdgeUnit:
    edge_id: str
    dataset: str
    question_id: str
    haystack_id: str
    question: str
    gold: str
    is_abstention: bool
    category: str
    sim_band: str
    confuser_id: str
    target_ids: tuple[str, ...]
    context_ids: tuple[str, ...]
    confuser_type: str
    source_edge_type: str
    direction: str
    counterpart_question_id: str = ""
    sim_score: float = 0.0

    def to_json(self) -> dict[str, Any]:
        row = asdict(self)
        row["target_ids"] = list(self.target_ids)
        row["context_ids"] = list(self.context_ids)
        return row


@dataclass(frozen=True)
class G1Case:
    case_id: str
    dataset: str
    edge_id: str
    question_id: str
    haystack_id: str
    question: str
    gold: str
    is_abstention: bool
    context_ids: tuple[str, ...]
    confuser_id: str
    source: str

    def to_json(self) -> dict[str, Any]:
        row = asdict(self)
        row["context_ids"] = list(self.context_ids)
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
    values: dict[str, Any] = {"B_store_delta": 0.02}
    if path.exists():
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()
            if key == "B_store_delta":
                values[key] = float(value)
    return {"B_store_delta": float(values["B_store_delta"])}


def _load_ledgers(dataset: str, seeds: tuple[int, ...] = SEEDS) -> dict[int, list[dict[str, Any]]]:
    ledgers = {
        seed: _read_jsonl(AUDIT_RESULTS_DIR / dataset / f"ledger_seed{seed}.jsonl")
        for seed in seeds
    }
    missing = [seed for seed, rows in ledgers.items() if not rows]
    if missing:
        raise FileNotFoundError(f"Missing audit ledgers for {dataset}, seeds={missing}")
    return ledgers


def _ledger_by_qid(ledger: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["question_id"]): row for row in ledger}


def _load_processed_queries(dataset: str) -> list[dict[str, Any]]:
    path = processed_dir(dataset) / "queries.json"
    return _read_json(path) if path.exists() else []


def _query_lookup(dataset: str) -> dict[str, dict[str, Any]]:
    if dataset == "suite":
        return {str(row["question_id"]): row for row in _load_processed_queries(dataset)}
    return {str(row["question_id"]): row for row in load_audit(dataset)}


def _source_to_entry(entries: dict[str, dict[str, Any]]) -> dict[str, str]:
    mapping = {}
    for entry_id, entry in entries.items():
        for source_id in entry.get("source_ids", []) or []:
            mapping[str(source_id)] = entry_id
    return mapping


def _entry_tokens(entry: dict[str, Any]) -> int:
    value = entry.get("token_count")
    try:
        return int(value)
    except (TypeError, ValueError):
        return count_tokens(str(entry.get("text", "")), allow_fallback=True)


def _store_token_totals_by_haystack(entries: dict[str, dict[str, Any]]) -> dict[str, int]:
    totals: dict[str, int] = defaultdict(int)
    for entry in entries.values():
        haystack_id = str(entry.get("question_id", ""))
        if haystack_id:
            totals[haystack_id] += _entry_tokens(entry)
    return totals


def _ranked_context(entries: dict[str, dict[str, Any]], entry_ids: Iterable[str]) -> list[dict[str, Any]]:
    rows = []
    for rank, entry_id in enumerate(entry_ids, 1):
        if entry_id not in entries:
            continue
        row = dict(entries[entry_id])
        row["retrieval_score"] = 1.0 / rank
        rows.append(row)
    return rows


def _suite_records(path: Path = SUITE_PATH) -> list[dict[str, Any]]:
    return _read_jsonl(path)


def _suite_entries(path: Path = STORE_PATH) -> dict[str, dict[str, Any]]:
    return {str(row["entry_id"]): row for row in _read_jsonl(path)}


def _suite_filler_ids(scenario: dict[str, Any], source_map: dict[str, str]) -> list[str]:
    return [
        source_map[str(filler["filler_id"])]
        for filler in scenario.get("filler_sessions", []) or []
        if str(filler.get("filler_id")) in source_map
    ]


def build_suite_a_edge_units(
    scenarios: list[dict[str, Any]] | None = None,
    entries: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[H2EdgeUnit], dict[str, Any]]:
    scenarios = scenarios if scenarios is not None else _suite_records()
    entries = entries if entries is not None else _suite_entries()
    source_map = _source_to_entry(entries)
    edges: list[H2EdgeUnit] = []
    skipped: Counter[str] = Counter()
    for scenario in scenarios:
        if scenario.get("category") != "A":
            continue
        scenario_id = str(scenario["scenario_id"])
        probes = {str(row.get("probe_type")): row for row in scenario.get("probes", []) or []}
        needs_target = probes.get("needs_target")
        needs_distractor = probes.get("needs_distractor")
        if needs_target is None or needs_distractor is None:
            skipped["missing_direction_probe"] += 1
            continue
        target_id = source_map.get(f"{scenario_id}::target")
        distractor_id = source_map.get(f"{scenario_id}::distractor")
        filler_ids = _suite_filler_ids(scenario, source_map)
        if not target_id or not distractor_id:
            skipped["missing_target_or_distractor_entry"] += 1
            continue
        if len(filler_ids) < 8:
            skipped["missing_fillers"] += 1
            continue
        context_ids = (target_id, distractor_id, *filler_ids[:8])
        sim_score = float(scenario.get("sim_score") or 0.0)
        for direction, probe, evidence_id, confuser_id, counterpart, confuser_type in (
            ("needs_target", needs_target, target_id, distractor_id, needs_distractor, "designed_distractor"),
            ("needs_distractor", needs_distractor, distractor_id, target_id, needs_target, "designed_target_confuser"),
        ):
            probe_id = str(probe["probe_id"])
            edges.append(
                H2EdgeUnit(
                    edge_id=f"suite::{scenario_id}::{probe_id}::{direction}::{confuser_id}->{evidence_id}",
                    dataset="suite",
                    question_id=probe_id,
                    haystack_id=scenario_id,
                    question=str(probe.get("question", "")),
                    gold=str(probe.get("gold", "")),
                    is_abstention=False,
                    category="A",
                    sim_band=str(scenario.get("sim_band", "")),
                    confuser_id=confuser_id,
                    target_ids=(evidence_id,),
                    context_ids=context_ids,
                    confuser_type=confuser_type,
                    source_edge_type="suite_A_designed_pair",
                    direction=direction,
                    counterpart_question_id=str(counterpart["probe_id"]),
                    sim_score=sim_score,
                )
            )
    summary = {
        "source": "suite_A_designed_target_distractor_pairs",
        "suite_a_scenarios": sum(1 for scenario in scenarios if scenario.get("category") == "A"),
        "candidate_edges": len(edges),
        "candidate_band_counts": dict(sorted(Counter(edge.sim_band for edge in edges).items())),
        "candidate_direction_counts": dict(sorted(Counter(edge.direction for edge in edges).items())),
        "skipped": dict(sorted(skipped.items())),
    }
    return edges, summary


def build_natural_edge_units(dataset: str) -> tuple[list[H2EdgeUnit], dict[str, Any]]:
    if dataset not in NATURAL_DATASETS:
        raise ValueError(f"Natural edge units are only defined for {NATURAL_DATASETS}, got {dataset}")
    entries = load_entries(dataset)
    queries = _query_lookup(dataset)
    raw_edges = _read_jsonl(AUDIT_RESULTS_DIR / dataset / "edges.jsonl")
    ledgers = _load_ledgers(dataset)
    seed13 = _ledger_by_qid(ledgers[13])
    units: list[H2EdgeUnit] = []
    skipped: Counter[str] = Counter()
    for idx, edge in enumerate(raw_edges):
        source_type = str(edge.get("type", ""))
        if source_type != "single":
            skipped[source_type or "unknown"] += 1
            continue
        confusers = _edge_confusers(edge)
        if len(confusers) != 1:
            skipped["non_single_confuser"] += 1
            continue
        confuser_id = confusers[0]
        targets = tuple(target_id for target_id in _edge_targets(edge) if target_id in entries)
        if not targets:
            skipped["missing_target"] += 1
            continue
        if confuser_id not in entries:
            skipped["missing_confuser"] += 1
            continue
        qid = str(edge["question_id"])
        query = queries.get(qid)
        if query is None:
            skipped["question_not_in_audit_split"] += 1
            continue
        base_row = seed13.get(qid)
        if base_row is None:
            skipped["missing_seed13_context"] += 1
            continue
        context_ids = tuple(str(entry_id) for entry_id in base_row.get("C_entry_ids", []) if str(entry_id) in entries)
        if confuser_id not in context_ids:
            skipped["confuser_not_in_context"] += 1
            continue
        edge_id = f"{dataset}::{qid}::{confuser_id}::{'|'.join(targets)}::{idx}"
        units.append(
            H2EdgeUnit(
                edge_id=edge_id,
                dataset=dataset,
                question_id=qid,
                haystack_id=str(query.get("haystack_id", qid)),
                question=str(query.get("question", "")),
                gold=str(query.get("gold", "")),
                is_abstention=bool(query.get("is_abstention", False)),
                category=str(query.get("category", "")),
                sim_band="",
                confuser_id=confuser_id,
                target_ids=targets,
                context_ids=context_ids,
                confuser_type="natural_confuser",
                source_edge_type=source_type,
                direction="natural_confusion",
            )
        )
    summary = {
        "source": "audit_confusion_edges_single_confuser",
        "raw_edges": len(raw_edges),
        "candidate_edges": len(units),
        "skipped": dict(sorted(skipped.items())),
    }
    return units, summary


def load_candidate_edges(dataset: str) -> tuple[list[H2EdgeUnit], dict[str, Any]]:
    if dataset == "suite":
        return build_suite_a_edge_units()
    return build_natural_edge_units(dataset)


def _condition_context(edge: H2EdgeUnit, entries: dict[str, dict[str, Any]], condition: str) -> list[dict[str, Any]]:
    if condition == "evidence_only":
        return _ranked_context(entries, edge.target_ids)
    if condition == "full_context":
        return _ranked_context(entries, edge.context_ids)
    if condition == "without_confuser":
        return _ranked_context(entries, [entry_id for entry_id in edge.context_ids if entry_id != edge.confuser_id])
    raise ValueError(f"Unknown stable-edge condition: {condition}")


def stable_edge_ids_from_discovery(rows: list[dict[str, Any]], seeds: tuple[int, ...] = SEEDS) -> set[str]:
    by_edge: dict[str, dict[str, dict[int, bool]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        by_edge[str(row["edge_id"])][str(row["condition"])][int(row["seed"])] = bool(row.get("correct"))
    stable = set()
    for edge_id, condition_rows in by_edge.items():
        evidence = condition_rows.get("evidence_only", {})
        full = condition_rows.get("full_context", {})
        without = condition_rows.get("without_confuser", {})
        evidence_ok = all(evidence.get(seed) is True for seed in seeds)
        full_fails = all(full.get(seed) is False for seed in seeds)
        without_ok = all(without.get(seed) is True for seed in seeds)
        if evidence_ok and full_fails and without_ok:
            stable.add(edge_id)
    return stable


def select_stable_edges(edge_units: list[H2EdgeUnit], discovery_rows: list[dict[str, Any]]) -> list[H2EdgeUnit]:
    stable_ids = stable_edge_ids_from_discovery(discovery_rows)
    return [edge for edge in edge_units if edge.edge_id in stable_ids]


def _stable_revalidation_summary(edge_units: list[H2EdgeUnit], rows: list[dict[str, Any]]) -> dict[str, Any]:
    stable_ids = stable_edge_ids_from_discovery(rows)
    by_edge: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_edge[str(row["edge_id"])][str(row["condition"])].append(bool(row.get("correct")))
    condition_pass = Counter()
    for condition_rows in by_edge.values():
        if len(condition_rows.get("evidence_only", [])) == len(SEEDS) and all(condition_rows.get("evidence_only", [])):
            condition_pass["evidence_only_all_success"] += 1
        if len(condition_rows.get("full_context", [])) == len(SEEDS) and not any(condition_rows.get("full_context", [])):
            condition_pass["full_context_all_fail"] += 1
        if len(condition_rows.get("without_confuser", [])) == len(SEEDS) and all(condition_rows.get("without_confuser", [])):
            condition_pass["without_confuser_all_success"] += 1
    stable_edges = [edge for edge in edge_units if edge.edge_id in stable_ids]
    return {
        "candidate_edges": len(edge_units),
        "stable_edges": len(stable_edges),
        "candidate_to_stable_survival_rate": len(stable_edges) / len(edge_units) if edge_units else 0.0,
        "condition_pass_counts": dict(sorted(condition_pass.items())),
        "stable_band_counts": dict(sorted(Counter(edge.sim_band for edge in stable_edges if edge.sim_band).items())),
        "stable_direction_counts": dict(sorted(Counter(edge.direction for edge in stable_edges).items())),
    }


def revalidate_stable_edges(
    edge_units: list[H2EdgeUnit],
    entries: dict[str, dict[str, Any]],
    workers: int = 16,
) -> tuple[list[H2EdgeUnit], list[dict[str, Any]]]:
    jobs = [
        (edge, seed, condition)
        for edge in edge_units
        for seed in SEEDS
        for condition in STABLE_CONDITIONS
    ]

    def run(job: tuple[H2EdgeUnit, int, str]) -> dict[str, Any]:
        edge, seed, condition = job
        result = answer_and_judge(
            question=edge.question,
            gold=edge.gold,
            entries=_condition_context(edge, entries, condition),
            is_abstention=edge.is_abstention,
            seed=seed,
        )
        return {
            **edge.to_json(),
            "seed": seed,
            "condition": condition,
            "correct": bool(result.correct),
            "answer": result.answer,
            "cache_hits": result.cache_hits,
            "cache_misses": result.cache_misses,
        }

    rows = run_batch(jobs, run, max_workers=workers)
    return select_stable_edges(edge_units, rows), rows


def _query_haystack_lookup(dataset: str) -> dict[str, str]:
    if dataset == "suite":
        queries = _load_processed_queries(dataset)
    else:
        queries = load_audit(dataset)
    return {str(row["question_id"]): str(row.get("haystack_id", row["question_id"])) for row in queries}


def _pool_haystack_ids(pair: CandidatePair, qid_to_haystack: dict[str, str], entries: dict[str, dict[str, Any]]) -> list[str]:
    haystacks = {qid_to_haystack[qid] for qid in pair.question_ids if qid in qid_to_haystack}
    if haystacks:
        return sorted(haystacks)
    left_haystack = str(entries.get(pair.left_id, {}).get("question_id", ""))
    right_haystack = str(entries.get(pair.right_id, {}).get("question_id", ""))
    if left_haystack and left_haystack == right_haystack:
        return [left_haystack]
    return []


def _edge_pair_ids(edge: H2EdgeUnit) -> set[str]:
    return {_pair_id(edge.confuser_id, target_id)[0] for target_id in edge.target_ids}


def _selector_edge_rows(edge_units: list[H2EdgeUnit]) -> list[dict[str, Any]]:
    rows = []
    for edge in edge_units:
        rows.append(
            {
                "question_id": edge.question_id,
                "type": "single",
                "confuser_entry_id": edge.confuser_id,
                "target_entry_ids": list(edge.target_ids),
            }
        )
    return rows


def _suite_full_pool_rows(entries: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    evidence_map = _load_evidence_map("suite")
    entries_by_haystack: dict[str, list[str]] = defaultdict(list)
    for entry_id, entry in entries.items():
        haystack_id = str(entry.get("question_id", ""))
        if haystack_id:
            entries_by_haystack[haystack_id].append(entry_id)
    rows = []
    for query in _load_processed_queries("suite"):
        qid = str(query["question_id"])
        haystack_id = str(query.get("haystack_id", qid))
        c_ids = [entry_id for entry_id in entries_by_haystack.get(haystack_id, []) if entry_id in entries]
        evidence = [entry_id for entry_id in evidence_map.get(qid, []) if entry_id in entries]
        if not c_ids or not evidence:
            continue
        rows.append(
            {
                "question_id": qid,
                "C_entry_ids": c_ids,
                "evidence_entry_ids": evidence,
            }
        )
    return rows


def build_sim_full_pool(
    dataset: str,
    edge_units: list[H2EdgeUnit],
    entries: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[CandidatePair], dict[str, Any], dict[str, str]]:
    entries = entries if entries is not None else _load_entries_for_dataset(dataset)
    if dataset == "suite":
        pool, pool_summary = build_shared_pool(
            dataset,
            audit_rows=_suite_full_pool_rows(entries),
            edges=_selector_edge_rows(edge_units),
            entries=entries,
        )
    else:
        pool, pool_summary = build_shared_pool(dataset, entries=entries)
    qid_to_haystack = _query_haystack_lookup(dataset)
    edge_pair_ids = {pair_id for edge in edge_units for pair_id in _edge_pair_ids(edge)}
    pool_pair_ids = {pair.pair_id for pair in pool}
    missing = sorted(edge_pair_ids - pool_pair_ids)
    pool_summary = {
        **pool_summary,
        "full_pool_candidate_pairs": len(pool),
        "edge_pairs": len(edge_pair_ids),
        "missing_edge_pairs_from_full_pool": len(missing),
        "missing_edge_pair_examples": missing[:10],
    }
    return pool, pool_summary, qid_to_haystack


def select_sim_edges_per_haystack(
    edge_units: list[H2EdgeUnit],
    entries: dict[str, dict[str, Any]],
    full_pool: list[CandidatePair],
    qid_to_haystack: dict[str, str],
    cue_T: int = 40,
    b_store_delta: float = 0.02,
) -> tuple[set[str], dict[str, Any]]:
    token_totals = _store_token_totals_by_haystack(entries)
    per_pair_cap = max(1, cue_T * 2)
    pairs_by_haystack: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unassigned_pool_pairs = 0
    for pair in full_pool:
        haystack_ids = _pool_haystack_ids(pair, qid_to_haystack, entries)
        if not haystack_ids:
            unassigned_pool_pairs += 1
            continue
        for haystack_id in haystack_ids:
            pairs_by_haystack[haystack_id].append(
                {
                    "pair_id": pair.pair_id,
                    "score": float(pair.sim_cosine),
                    "left_id": pair.left_id,
                    "right_id": pair.right_id,
                }
            )

    edge_pair_ids_by_edge = {edge.edge_id: _edge_pair_ids(edge) for edge in edge_units}
    edge_pair_ids = {pair_id for pair_ids in edge_pair_ids_by_edge.values() for pair_id in pair_ids}
    full_pool_pair_ids = {pair.pair_id for pair in full_pool}
    missing_edge_pairs = sorted(edge_pair_ids - full_pool_pair_ids)

    selected_pairs: set[str] = set()
    haystack_summaries = []
    for haystack_id, rows in sorted(pairs_by_haystack.items()):
        total_tokens = token_totals.get(haystack_id, 0)
        budget_tokens = int(total_tokens * b_store_delta)
        pair_cap = budget_tokens // per_pair_cap
        ranked = sorted(rows, key=lambda row: (-float(row["score"]), str(row["pair_id"])))
        chosen = ranked[:pair_cap]
        for row in chosen:
            selected_pairs.add(str(row["pair_id"]))
        haystack_summaries.append(
            {
                "haystack_id": haystack_id,
                "full_pool_pairs": len(rows),
                "store_tokens": total_tokens,
                "budget_tokens": budget_tokens,
                "pair_cap": pair_cap,
                "selected_pairs": len(chosen),
            }
        )
    selected_edges = {
        edge_id
        for edge_id, pair_ids in edge_pair_ids_by_edge.items()
        if pair_ids.intersection(selected_pairs)
    }
    selected_edge_pairs = edge_pair_ids.intersection(selected_pairs)

    return selected_edges, {
        "definition": "full_co_retrieved_pool_item_item_cosine_with_independent_per_haystack_store_delta_budget",
        "b_store_delta": b_store_delta,
        "cue_T": cue_T,
        "per_pair_token_cap": per_pair_cap,
        "candidate_edge_units": len(edge_units),
        "full_pool_candidate_pairs": len(full_pool),
        "edge_pairs": len(edge_pair_ids),
        "missing_edge_pairs_from_full_pool": len(missing_edge_pairs),
        "missing_edge_pair_examples": missing_edge_pairs[:10],
        "unassigned_full_pool_pairs": unassigned_pool_pairs,
        "selected_pairs": len(selected_pairs),
        "selected_edge_pairs": len(selected_edge_pairs),
        "selected_edge_units": len(selected_edges),
        "selection_recall": len(selected_edges) / len(edge_units) if edge_units else 0.0,
        "haystacks": len(haystack_summaries),
        "haystack_summaries": haystack_summaries,
    }


def sim_selected_edge_ids(
    dataset: str,
    edge_units: list[H2EdgeUnit],
    entries: dict[str, dict[str, Any]] | None = None,
    cue_T: int = 40,
    b_store_delta: float | None = None,
) -> tuple[set[str], dict[str, Any]]:
    entries = entries if entries is not None else _load_entries_for_dataset(dataset)
    budget_delta = float(_budget_config()["B_store_delta"] if b_store_delta is None else b_store_delta)
    full_pool, pool_summary, qid_to_haystack = build_sim_full_pool(dataset, edge_units, entries=entries)
    if int(pool_summary.get("missing_edge_pairs_from_full_pool", 0)):
        examples = pool_summary.get("missing_edge_pair_examples", [])
        raise AssertionError(f"Edge pairs missing from full Sim pool for {dataset}: {examples}")
    selected, summary = select_sim_edges_per_haystack(
        edge_units,
        entries,
        full_pool=full_pool,
        qid_to_haystack=qid_to_haystack,
        cue_T=cue_T,
        b_store_delta=budget_delta,
    )
    summary["full_pool"] = pool_summary
    return selected, summary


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
    row["token_count"] = _entry_tokens(row) + count_tokens(addition, allow_fallback=True)
    return row


def _apply_cues(context: list[dict[str, Any]], cue_by_entry: dict[str, str]) -> list[dict[str, Any]]:
    output = []
    for entry in context:
        entry_id = str(entry.get("entry_id", ""))
        cue = cue_by_entry.get(entry_id)
        output.append(_append_cue(entry, cue) if cue else dict(entry))
    return output


def _build_pair_cues(edge: H2EdgeUnit, entries: dict[str, dict[str, Any]], method: str, T: int, seed: int) -> dict[str, str]:
    targets = [entries[target_id] for target_id in edge.target_ids if target_id in entries]
    confuser = entries[edge.confuser_id]
    if method == "ccg_ndd_directive":
        cue_target, cue_confuser = generate_directive_cues(
            text_i=_text_group(targets),
            text_j=str(confuser.get("text", "")),
            ts_i=_timestamp_group(targets),
            ts_j=str(confuser.get("timestamp", "")),
            T=T,
            seed=seed,
        )
    elif method == "ccg_ndd_descriptive":
        cues = generate_ndd_cues(
            text_i=_text_group(targets),
            text_j=str(confuser.get("text", "")),
            ts_i=_timestamp_group(targets),
            ts_j=str(confuser.get("timestamp", "")),
            T=T,
            seed=seed,
        )
        cue_target, cue_confuser = cues.cue_i, cues.cue_j
    else:
        raise ValueError(f"Unknown pair-cue method: {method}")
    cue_by_entry = {target_id: cue_target for target_id in edge.target_ids}
    cue_by_entry[edge.confuser_id] = cue_confuser
    return cue_by_entry


def _uniform_prompt(entry: dict[str, Any], T: int) -> str:
    template = (PROJECT_ROOT / "prompts" / "uniform_ctx.txt").read_text(encoding="utf-8")
    return template.replace("{T}", str(T)).replace("{ts}", str(entry.get("timestamp", ""))).replace("{text}", str(entry.get("text", "")))


def _uniform_cue(entry: dict[str, Any], T: int, seed: int) -> str:
    raw, _cache_hit, _usage = llm_client.chat_with_info(
        "reader_s",
        [{"role": "user", "content": _uniform_prompt(entry, T)}],
        seed=seed,
        max_tokens=max(96, T * 4),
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


def build_edit_maps(
    edge_units: list[H2EdgeUnit],
    entries: dict[str, dict[str, Any]],
    cue_T: int = 40,
    seed: int = 13,
) -> dict[str, dict[str, dict[str, str]]]:
    maps: dict[str, dict[str, dict[str, str]]] = {}
    for edge in edge_units:
        base_context = _ranked_context(entries, edge.context_ids)
        maps[edge.edge_id] = {
            "ccg_ndd_directive": _build_pair_cues(edge, entries, "ccg_ndd_directive", T=cue_T, seed=seed),
            "ccg_ndd_descriptive": _build_pair_cues(edge, entries, "ccg_ndd_descriptive", T=cue_T, seed=seed),
            "uniform_ctx": _build_uniform_cues(base_context, T=cue_T, seed=seed),
        }
    return maps


def _strategy_context(
    strategy: str,
    edge: H2EdgeUnit,
    base_context: list[dict[str, Any]],
    edit_maps: dict[str, dict[str, dict[str, str]]],
    sim_selected: set[str],
) -> list[dict[str, Any]]:
    if strategy == "no_edit":
        return [dict(entry) for entry in base_context]
    if strategy == "ccg_deletion":
        return [dict(entry) for entry in base_context if str(entry.get("entry_id")) != edge.confuser_id]
    if strategy == "ccg_ndd_directive":
        return _apply_cues(base_context, edit_maps[edge.edge_id]["ccg_ndd_directive"])
    if strategy == "ccg_ndd_descriptive":
        return _apply_cues(base_context, edit_maps[edge.edge_id]["ccg_ndd_descriptive"])
    if strategy == "uniform_ctx":
        return _apply_cues(base_context, edit_maps[edge.edge_id]["uniform_ctx"])
    if strategy == "sim_edit":
        return _apply_cues(base_context, edit_maps[edge.edge_id]["ccg_ndd_directive"]) if edge.edge_id in sim_selected else [dict(entry) for entry in base_context]
    raise ValueError(f"Unknown H2 strategy: {strategy}")


def evaluate_h2_methods(
    edge_units: list[H2EdgeUnit],
    entries: dict[str, dict[str, Any]],
    edit_maps: dict[str, dict[str, dict[str, str]]],
    sim_selected: set[str],
    workers: int = 16,
) -> list[dict[str, Any]]:
    jobs = [
        (edge, strategy, seed)
        for edge in edge_units
        for strategy in STRATEGIES
        for seed in SEEDS
    ]

    def run(job: tuple[H2EdgeUnit, str, int]) -> dict[str, Any]:
        edge, strategy, seed = job
        base_context = _ranked_context(entries, edge.context_ids)
        result = answer_and_judge(
            question=edge.question,
            gold=edge.gold,
            entries=_strategy_context(strategy, edge, base_context, edit_maps, sim_selected),
            is_abstention=edge.is_abstention,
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


def stable_method_flags(
    eval_rows: list[dict[str, Any]],
    field: str = "strategy",
    id_field: str = "edge_id",
) -> dict[str, dict[str, bool]]:
    by_method_edge: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for row in eval_rows:
        by_method_edge[str(row[field])][str(row[id_field])].append(bool(row.get("correct")))
    return {
        method: {edge_id: bool(values) and all(values) for edge_id, values in edge_rows.items()}
        for method, edge_rows in by_method_edge.items()
    }


def summarize_h2_repairs(edge_units: list[H2EdgeUnit], eval_rows: list[dict[str, Any]], sim_selected: set[str]) -> dict[str, Any]:
    flags = stable_method_flags(eval_rows)
    n = len(edge_units)
    strategies = {}
    for strategy in STRATEGIES:
        repaired = sum(1 for edge in edge_units if flags.get(strategy, {}).get(edge.edge_id, False))
        strategies[strategy] = {
            "n": n,
            "repaired": repaired,
            "repair_rate": wilson_ci(repaired, n),
        }
    directive = flags.get("ccg_ndd_directive", {})
    controls = ("no_edit", "ccg_ndd_descriptive", "ccg_deletion", "uniform_ctx", "sim_edit")
    mcnemar = {}
    p_values = {}
    for control in controls:
        test = mcnemar_exact(
            [bool(directive.get(edge.edge_id, False)) for edge in edge_units],
            [bool(flags.get(control, {}).get(edge.edge_id, False)) for edge in edge_units],
        )
        name = f"ccg_ndd_directive_vs_{control}"
        mcnemar[name] = test
        p_values[name] = float(test["p"])
    return {
        "edge_units": n,
        "band_counts": dict(sorted(Counter(edge.sim_band for edge in edge_units if edge.sim_band).items())),
        "direction_counts": dict(sorted(Counter(edge.direction for edge in edge_units).items())),
        "strategies": strategies,
        "mcnemar": mcnemar,
        "holm": holm_adjust(p_values),
        "edge_outcomes": [
            {
                **edge.to_json(),
                "repaired": {
                    strategy: bool(flags.get(strategy, {}).get(edge.edge_id, False))
                    for strategy in STRATEGIES
                },
                "sim_selected": edge.edge_id in sim_selected,
            }
            for edge in edge_units
        ],
    }


def _stable_original_success_qids(dataset: str, ledgers: dict[int, list[dict[str, Any]]]) -> set[str]:
    queries = _query_lookup(dataset)
    stable_sets = []
    for rows in ledgers.values():
        stable_sets.append(
            {
                str(row["question_id"])
                for row in rows
                if str(row.get("category")) == "no_failure"
                and not bool(queries.get(str(row["question_id"]), {}).get("is_abstention", False))
            }
        )
    return set.intersection(*stable_sets) if stable_sets else set()


def build_g1a_cases(dataset: str, edge_units: list[H2EdgeUnit], ledgers: dict[int, list[dict[str, Any]]]) -> list[G1Case]:
    queries = _query_lookup(dataset)
    seed13_rows = _ledger_by_qid(ledgers[13])
    stable_success = _stable_original_success_qids(dataset, ledgers)
    stable_by_haystack: dict[str, list[str]] = defaultdict(list)
    for qid in sorted(stable_success):
        query = queries.get(qid)
        row = seed13_rows.get(qid)
        if query is None or row is None:
            continue
        stable_by_haystack[str(query.get("haystack_id", qid))].append(qid)
    cases = []
    seen = set()
    for edge in edge_units:
        for qid in stable_by_haystack.get(edge.haystack_id, []):
            if qid == edge.question_id:
                continue
            query = queries[qid]
            row = seed13_rows[qid]
            case_id = f"{edge.edge_id}::{qid}"
            if case_id in seen:
                continue
            seen.add(case_id)
            cases.append(
                G1Case(
                    case_id=case_id,
                    dataset=dataset,
                    edge_id=edge.edge_id,
                    question_id=qid,
                    haystack_id=edge.haystack_id,
                    question=str(query.get("question", "")),
                    gold=str(query.get("gold", "")),
                    is_abstention=False,
                    context_ids=tuple(str(entry_id) for entry_id in row.get("C_entry_ids", [])),
                    confuser_id=edge.confuser_id,
                    source="stable_no_failure_same_haystack",
                )
            )
    return cases


def _case_context_with_strategy(
    case: G1Case,
    edge: H2EdgeUnit,
    entries: dict[str, dict[str, Any]],
    edit_maps: dict[str, dict[str, dict[str, str]]],
    strategy: str,
) -> list[dict[str, Any]]:
    base_context = _ranked_context(entries, case.context_ids)
    if strategy == "ccg_deletion":
        return [dict(entry) for entry in base_context if str(entry.get("entry_id")) != edge.confuser_id]
    if strategy == "ccg_ndd_directive":
        return _apply_cues(base_context, edit_maps[edge.edge_id]["ccg_ndd_directive"])
    if strategy == "ccg_ndd_descriptive":
        return _apply_cues(base_context, edit_maps[edge.edge_id]["ccg_ndd_descriptive"])
    if strategy == "uniform_ctx":
        return _apply_cues(base_context, edit_maps[edge.edge_id]["uniform_ctx"])
    if strategy == "no_edit":
        return [dict(entry) for entry in base_context]
    raise ValueError(f"Unknown G1 strategy: {strategy}")


def evaluate_g1a(
    cases: list[G1Case],
    edge_units: list[H2EdgeUnit],
    entries: dict[str, dict[str, Any]],
    edit_maps: dict[str, dict[str, dict[str, str]]],
    workers: int = 16,
) -> list[dict[str, Any]]:
    edge_by_id = {edge.edge_id: edge for edge in edge_units}
    jobs = [
        (case, strategy, seed)
        for case in cases
        for strategy in G1A_STRATEGIES
        for seed in SEEDS
    ]

    def run(job: tuple[G1Case, str, int]) -> dict[str, Any]:
        case, strategy, seed = job
        edge = edge_by_id[case.edge_id]
        result = answer_and_judge(
            question=case.question,
            gold=case.gold,
            entries=_case_context_with_strategy(case, edge, entries, edit_maps, strategy),
            is_abstention=case.is_abstention,
            seed=seed,
        )
        return {
            **case.to_json(),
            "strategy": strategy,
            "seed": seed,
            "correct": bool(result.correct),
            "answer": result.answer,
            "cache_hits": result.cache_hits,
            "cache_misses": result.cache_misses,
        }

    return run_batch(jobs, run, max_workers=workers)


def summarize_g1a(cases: list[G1Case], rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not cases:
        return {
            "status": "not_applicable_no_stable_correct_same_haystack_cases",
            "cases": 0,
            "strategies": {},
        }
    flags = stable_method_flags(rows, id_field="case_id")
    strategies = {}
    for strategy in G1A_STRATEGIES:
        stable_correct = sum(1 for case in cases if flags.get(strategy, {}).get(case.case_id, False))
        new_failures = len(cases) - stable_correct
        strategies[strategy] = {
            "original_success_cases": len(cases),
            "new_failures": new_failures,
            "new_failure_rate": wilson_ci(new_failures, len(cases)),
        }
    return {
        "status": "evaluated",
        "cases": len(cases),
        "source": "edge_edit_x_originally_stable_correct_same_haystack_query",
        "strategies": strategies,
    }


def _load_evidence_map(dataset: str) -> dict[str, list[str]]:
    path = processed_dir(dataset) / "evidence_map.json"
    return _read_json(path) if path.exists() else {}


def build_g1b_cases(dataset: str, edge_units: list[H2EdgeUnit], ledgers: dict[int, list[dict[str, Any]]] | None = None) -> list[G1Case]:
    queries = _query_lookup(dataset)
    evidence_map = _load_evidence_map(dataset)
    cases: list[G1Case] = []
    seen = set()
    if dataset == "suite":
        for edge in edge_units:
            qid = edge.counterpart_question_id
            query = queries.get(qid)
            if not qid or query is None:
                continue
            if edge.confuser_id not in {str(entry_id) for entry_id in evidence_map.get(qid, [])}:
                continue
            case_id = f"{edge.edge_id}::{qid}"
            if case_id in seen:
                continue
            seen.add(case_id)
            cases.append(
                G1Case(
                    case_id=case_id,
                    dataset=dataset,
                    edge_id=edge.edge_id,
                    question_id=qid,
                    haystack_id=edge.haystack_id,
                    question=str(query.get("question", "")),
                    gold=str(query.get("gold", "")),
                    is_abstention=bool(query.get("is_abstention", False)),
                    context_ids=edge.context_ids,
                    confuser_id=edge.confuser_id,
                    source="suite_A_counterpart_confuser_as_evidence",
                )
            )
        return cases

    if ledgers is None:
        ledgers = _load_ledgers(dataset)
    seed13_rows = _ledger_by_qid(ledgers[13])
    for edge in edge_units:
        for qid, evidence_ids in sorted(evidence_map.items()):
            if qid == edge.question_id or edge.confuser_id not in {str(entry_id) for entry_id in evidence_ids}:
                continue
            query = queries.get(qid)
            row = seed13_rows.get(qid)
            if query is None or row is None or str(query.get("haystack_id", qid)) != edge.haystack_id:
                continue
            case_id = f"{edge.edge_id}::{qid}"
            if case_id in seen:
                continue
            seen.add(case_id)
            cases.append(
                G1Case(
                    case_id=case_id,
                    dataset=dataset,
                    edge_id=edge.edge_id,
                    question_id=qid,
                    haystack_id=edge.haystack_id,
                    question=str(query.get("question", "")),
                    gold=str(query.get("gold", "")),
                    is_abstention=bool(query.get("is_abstention", False)),
                    context_ids=tuple(str(entry_id) for entry_id in row.get("C_entry_ids", [])),
                    confuser_id=edge.confuser_id,
                    source="natural_confuser_as_evidence_query",
                )
            )
    return cases


def evaluate_g1b(
    cases: list[G1Case],
    edge_units: list[H2EdgeUnit],
    entries: dict[str, dict[str, Any]],
    edit_maps: dict[str, dict[str, dict[str, str]]],
    workers: int = 16,
) -> list[dict[str, Any]]:
    edge_by_id = {edge.edge_id: edge for edge in edge_units}
    jobs = [
        (case, strategy, seed)
        for case in cases
        for strategy in G1B_STRATEGIES
        for seed in SEEDS
    ]

    def run(job: tuple[G1Case, str, int]) -> dict[str, Any]:
        case, strategy, seed = job
        edge = edge_by_id[case.edge_id]
        result = answer_and_judge(
            question=case.question,
            gold=case.gold,
            entries=_case_context_with_strategy(case, edge, entries, edit_maps, strategy),
            is_abstention=case.is_abstention,
            seed=seed,
        )
        return {
            **case.to_json(),
            "strategy": strategy,
            "seed": seed,
            "correct": bool(result.correct),
            "answer": result.answer,
            "cache_hits": result.cache_hits,
            "cache_misses": result.cache_misses,
        }

    return run_batch(jobs, run, max_workers=workers)


def summarize_g1b(cases: list[G1Case], rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not cases:
        return {
            "status": "not_applicable_no_confuser_as_evidence_cases",
            "cases": 0,
            "strategies": {},
        }
    flags = stable_method_flags(rows, id_field="case_id")
    baseline = flags.get("no_edit", {})
    baseline_cases = [case for case in cases if baseline.get(case.case_id, False)]
    strategies = {}
    for strategy in G1B_STRATEGIES:
        stable_correct = sum(1 for case in cases if flags.get(strategy, {}).get(case.case_id, False))
        strategies[strategy] = {
            "cases": len(cases),
            "stable_correct": stable_correct,
            "stable_correct_rate": wilson_ci(stable_correct, len(cases)),
        }
    deletion_success = sum(1 for case in baseline_cases if flags.get("ccg_deletion", {}).get(case.case_id, False))
    directive_success = sum(1 for case in baseline_cases if flags.get("ccg_ndd_directive", {}).get(case.case_id, False))
    deletion_harmed = len(baseline_cases) - deletion_success
    return {
        "status": "evaluated",
        "cases": len(cases),
        "baseline_success_cases": len(baseline_cases),
        "strategies": strategies,
        "deletion_harm_among_baseline_success": {
            "harmed": deletion_harmed,
            "harm_rate": wilson_ci(deletion_harmed, len(baseline_cases)),
        },
        "directive_preservation_among_baseline_success": {
            "preserved": directive_success,
            "preservation_rate": wilson_ci(directive_success, len(baseline_cases)),
        },
        "case_outcomes": [
            {
                **case.to_json(),
                "stable_correct": {
                    strategy: bool(flags.get(strategy, {}).get(case.case_id, False))
                    for strategy in G1B_STRATEGIES
                },
            }
            for case in cases
        ],
    }


def abstention_report(dataset: str, ledgers: dict[int, list[dict[str, Any]]] | None = None) -> dict[str, Any]:
    audit_queries = load_audit(dataset)
    abstention_qids = {str(query["question_id"]) for query in audit_queries if query.get("is_abstention")}
    if not abstention_qids:
        return {
            "status": "not_applicable_no_abstention_queries_in_audit_split",
            "audit_abstention_queries": 0,
        }
    if ledgers is None:
        return {
            "status": "not_run_plan_only",
            "audit_abstention_queries": len(abstention_qids),
        }
    stable_sets = []
    for rows in ledgers.values():
        stable_sets.append(
            {
                str(row["question_id"])
                for row in rows
                if str(row.get("question_id")) in abstention_qids and str(row.get("category")) == "no_failure"
            }
        )
    stable_correct = set.intersection(*stable_sets) if stable_sets else set()
    return {
        "status": "fixed_context_retrieval_unchanged_edit_harm_accounted_in_g1a_when_same_haystack",
        "audit_abstention_queries": len(abstention_qids),
        "stable_correct_abstention_queries": len(stable_correct),
        "recall_churn": "N/A_fixed_context_no_retrieval_rerun",
    }


def _update_sim_summary_for_stable(sim_summary: dict[str, Any], stable_edges: list[H2EdgeUnit], sim_selected: set[str]) -> dict[str, Any]:
    stable_selected = sum(1 for edge in stable_edges if edge.edge_id in sim_selected)
    return {
        **sim_summary,
        "stable_edge_units": len(stable_edges),
        "stable_selected_edge_units": stable_selected,
        "stable_selection_recall": stable_selected / len(stable_edges) if stable_edges else 0.0,
    }


def _load_entries_for_dataset(dataset: str) -> dict[str, dict[str, Any]]:
    return _suite_entries() if dataset == "suite" else load_entries(dataset)


def write_pooled_natural_report(output_dir: Path = RESULTS_DIR) -> dict[str, Any] | None:
    reports = []
    for dataset in NATURAL_DATASETS:
        path = output_dir / dataset / "report.json"
        if not path.exists():
            return None
        reports.append(_read_json(path))
    outcomes = [row for report in reports for row in report.get("h2", {}).get("edge_outcomes", [])]
    if not outcomes:
        pooled = {
            "datasets": list(NATURAL_DATASETS),
            "edge_units": 0,
            "status": "no_stable_edges_to_pool",
        }
        (output_dir / "report_pooled_natural.json").write_text(json.dumps(pooled, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        return pooled
    n = len(outcomes)
    strategies = {}
    for strategy in STRATEGIES:
        repaired = sum(1 for row in outcomes if (row.get("repaired") or {}).get(strategy, False))
        strategies[strategy] = {"n": n, "repaired": repaired, "repair_rate": wilson_ci(repaired, n)}
    p_values = {}
    mcnemar = {}
    for control in ("no_edit", "ccg_ndd_descriptive", "ccg_deletion", "uniform_ctx", "sim_edit"):
        left = [bool((row.get("repaired") or {}).get("ccg_ndd_directive", False)) for row in outcomes]
        right = [bool((row.get("repaired") or {}).get(control, False)) for row in outcomes]
        name = f"ccg_ndd_directive_vs_{control}"
        test = mcnemar_exact(left, right)
        mcnemar[name] = test
        p_values[name] = float(test["p"])
    sim_selected = sum(1 for row in outcomes if row.get("sim_selected"))
    pooled = {
        "datasets": list(NATURAL_DATASETS),
        "edge_units": n,
        "strategies": strategies,
        "mcnemar": mcnemar,
        "holm": holm_adjust(p_values),
        "sim_selection": {
            "stable_edge_units": n,
            "stable_selected_edge_units": sim_selected,
            "stable_selection_recall": sim_selected / n if n else 0.0,
        },
        "g1a_new_failures_sum": {
            strategy: sum(int(report.get("g1a", {}).get("strategies", {}).get(strategy, {}).get("new_failures", 0)) for report in reports)
            for strategy in G1A_STRATEGIES
        },
        "g1b_deletion_harmed_sum": sum(
            int(report.get("g1b", {}).get("deletion_harm_among_baseline_success", {}).get("harmed", 0))
            for report in reports
        ),
        "g1b_directive_preserved_sum": sum(
            int(report.get("g1b", {}).get("directive_preservation_among_baseline_success", {}).get("preserved", 0))
            for report in reports
        ),
    }
    (output_dir / "report_pooled_natural.json").write_text(json.dumps(pooled, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return pooled


def run_full_h2(
    dataset: str,
    workers: int = 16,
    plan_only: bool = False,
    output_dir: Path = RESULTS_DIR,
    cue_T: int = 40,
) -> dict[str, Any]:
    out_dir = output_dir / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = _load_entries_for_dataset(dataset)
    candidates, candidate_summary = load_candidate_edges(dataset)
    _write_jsonl(out_dir / "candidate_edges.jsonl", (edge.to_json() for edge in candidates))
    sim_selected_all, sim_summary = sim_selected_edge_ids(dataset, candidates, entries=entries, cue_T=cue_T)
    ledgers: dict[int, list[dict[str, Any]]] | None = None
    if dataset in NATURAL_DATASETS or dataset == "suite":
        try:
            ledgers = _load_ledgers(dataset)
        except FileNotFoundError:
            ledgers = None
    report: dict[str, Any] = {
        "dataset": dataset,
        "scope": "full_H2_per_edge_stable_revalidation_plus_G1_guard",
        "prompt_policy": {
            "main_ndd_operator": "prompts/ndd_directive.txt",
            "descriptive_ablation": "prompts/ndd_blind.txt",
            "cue_T": cue_T,
            "query_blind": True,
        },
        "candidate_summary": candidate_summary,
        "candidate_edges": len(candidates),
        "sim_selection": sim_summary,
        "abstention": abstention_report(dataset, ledgers),
        "recall_churn": "N/A_fixed_context_no_retrieval_rerun",
    }
    if ledgers is not None:
        report["g1a_plan_cases"] = len(build_g1a_cases(dataset, candidates, ledgers))
        report["g1b_plan_cases"] = len(build_g1b_cases(dataset, candidates, ledgers))
    if plan_only:
        report["status"] = "plan_only_no_reader_judge_revalidation_or_method_eval"
        report["stable_revalidation"] = {
            "status": "not_run_plan_only",
            "candidate_edges": len(candidates),
        }
        (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        return report

    stable_edges, discovery_rows = revalidate_stable_edges(candidates, entries, workers=workers)
    _write_jsonl(out_dir / "stable_revalidation.jsonl", discovery_rows)
    _write_jsonl(out_dir / "stable_edges.jsonl", (edge.to_json() for edge in stable_edges))
    sim_summary = _update_sim_summary_for_stable(sim_summary, stable_edges, sim_selected_all)
    report["sim_selection"] = sim_summary
    report["stable_revalidation"] = _stable_revalidation_summary(candidates, discovery_rows)
    if not stable_edges:
        report["status"] = "completed_no_stable_edges"
        report["h2"] = summarize_h2_repairs([], [], set())
        report["g1a"] = {"status": "not_run_no_stable_edges", "cases": 0}
        report["g1b"] = {"status": "not_run_no_stable_edges", "cases": 0}
        (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        if dataset in NATURAL_DATASETS:
            write_pooled_natural_report(output_dir)
        return report

    edit_maps = build_edit_maps(stable_edges, entries, cue_T=cue_T, seed=13)
    h2_rows = evaluate_h2_methods(stable_edges, entries, edit_maps, sim_selected_all, workers=workers)
    _write_jsonl(out_dir / "h2_eval.jsonl", h2_rows)
    report["h2"] = summarize_h2_repairs(stable_edges, h2_rows, sim_selected_all)

    if ledgers is None:
        report["g1a"] = {"status": "not_run_missing_audit_ledgers", "cases": 0}
        g1b_cases = build_g1b_cases(dataset, stable_edges)
    else:
        g1a_cases = build_g1a_cases(dataset, stable_edges, ledgers)
        g1a_rows = evaluate_g1a(g1a_cases, stable_edges, entries, edit_maps, workers=workers)
        _write_jsonl(out_dir / "g1a_eval.jsonl", g1a_rows)
        report["g1a"] = summarize_g1a(g1a_cases, g1a_rows)
        g1b_cases = build_g1b_cases(dataset, stable_edges, ledgers)

    g1b_rows = evaluate_g1b(g1b_cases, stable_edges, entries, edit_maps, workers=workers)
    _write_jsonl(out_dir / "g1b_eval.jsonl", g1b_rows)
    report["g1b"] = summarize_g1b(g1b_cases, g1b_rows)
    report["status"] = "completed"
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    if dataset in NATURAL_DATASETS:
        write_pooled_natural_report(output_dir)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["suite", "locomo", "longmemeval"], required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--plan-only", action="store_true", help="write candidate counts and per-haystack Sim plan without LLM calls")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--cue-T", type=int, default=40)
    args = parser.parse_args()
    report = run_full_h2(
        args.dataset,
        workers=args.workers,
        plan_only=args.plan_only,
        output_dir=args.output_dir,
        cue_T=args.cue_T,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
