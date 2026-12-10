from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from src.common.tokens import count_tokens
from src.eval.answer import answer_and_judge, run_batch
from src.eval.kill_criterion import holm_adjust, mcnemar_exact
from src.eval.ndd_strength_probe import generate_directive_cues
from src.eval.stats import wilson_ci
from src.eval.full_h2 import (
    H2EdgeUnit,
    _apply_cues,
    _build_uniform_cues,
    _ranked_context,
    _uniform_cue,
    sim_selected_edge_ids,
)
from src.repair.schema_ndd import generate_schema_cues
from src.suite.cluster_retrieval import (
    ClusterStoreRetriever,
    cosine_from_entries,
    pair_id,
    stable_hash_order,
    store_token_total,
)
from src.store.datasets import processed_dir


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAP_SUITE_PATH = PROJECT_ROOT / "data" / "suite" / "processed" / "trap_suite.jsonl"
CLUSTER_TRAP_SUITE_PATH = PROJECT_ROOT / "data" / "suite" / "processed" / "cluster_trap_suite.jsonl"
CLUSTER_TRAP_SUBSAMPLE_PATH = PROJECT_ROOT / "data" / "suite" / "processed" / "cluster_trap_suite_sub200.jsonl"
CLUSTER_STORE_PATH = PROJECT_ROOT / "data" / "suite" / "processed" / "cluster_store.jsonl"
RESULTS_DIR = PROJECT_ROOT / "results" / "net_utility" / "suite"
ROBUSTNESS_32B_PATH = PROJECT_ROOT / "results" / "robustness_32b.md"
SEEDS = (13, 42)
STRATEGIES = (
    "no_edit",
    "uniform_ctx",
    "sim_edit",
    "ccg_ndd_schema",
    "ccg_ndd_directive",
    "ccg_deletion",
)


@dataclass(frozen=True)
class TrapScenario:
    scenario_id: str
    schema_type: str
    q_T: dict[str, str]
    q_C: dict[str, str]
    target_id: str
    confuser_id: str
    filler_ids: tuple[str, ...]
    sim_band: str
    category: str = "A"
    source: str = "suite"
    cluster_id: str = ""
    marked_id: str = ""
    cluster_K: int = 0
    qT_context_ids: tuple[str, ...] = ()
    qC_context_ids: tuple[str, ...] = ()

    @property
    def context_ids(self) -> tuple[str, ...]:
        return self.qT_context_ids or (self.target_id, self.confuser_id, *self.filler_ids)

    def context_ids_for(self, direction: str) -> tuple[str, ...]:
        if direction == "q_C":
            return self.qC_context_ids or self.context_ids
        return self.qT_context_ids or self.context_ids

    def to_json(self) -> dict[str, Any]:
        row = asdict(self)
        row["filler_ids"] = list(self.filler_ids)
        row["qT_context_ids"] = list(self.qT_context_ids)
        row["qC_context_ids"] = list(self.qC_context_ids)
        return row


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


def _default_trap_suite_path(dataset: str, reader_role: str = "reader_s") -> Path:
    if dataset == "suite":
        return TRAP_SUITE_PATH
    if dataset == "cluster":
        if reader_role == "reader_l" and CLUSTER_TRAP_SUBSAMPLE_PATH.exists():
            return CLUSTER_TRAP_SUBSAMPLE_PATH
        return CLUSTER_TRAP_SUITE_PATH
    raise ValueError(f"Unsupported net utility dataset: {dataset}")


def _results_dir(dataset: str, reader_role: str = "reader_s") -> Path:
    if dataset == "suite":
        if reader_role != "reader_s":
            return PROJECT_ROOT / "results" / "net_utility" / f"suite_{reader_role}"
        return RESULTS_DIR
    if dataset == "cluster":
        if reader_role == "reader_l":
            return PROJECT_ROOT / "results" / "net_utility" / "cluster_32b"
        if reader_role != "reader_s":
            return PROJECT_ROOT / "results" / "net_utility" / f"cluster_{reader_role}"
        return PROJECT_ROOT / "results" / "net_utility" / "cluster"
    raise ValueError(f"Unsupported net utility dataset: {dataset}")


def load_store_entries(dataset: str = "suite") -> dict[str, dict[str, Any]]:
    if dataset == "cluster":
        with CLUSTER_STORE_PATH.open("r", encoding="utf-8") as fh:
            return {str(row["entry_id"]): row for row in (json.loads(line) for line in fh if line.strip())}
    with (processed_dir(dataset) / "store.jsonl").open("r", encoding="utf-8") as fh:
        return {str(row["entry_id"]): row for row in (json.loads(line) for line in fh if line.strip())}


def load_trap_suite(path: Path = TRAP_SUITE_PATH) -> list[TrapScenario]:
    rows = _read_jsonl(path)
    return [
        TrapScenario(
            scenario_id=str(row["scenario_id"]),
            category=str(row.get("category", "A")),
            schema_type=str(row["schema_type"]),
            q_T={str(k): str(v) for k, v in dict(row["q_T"]).items()},
            q_C={str(k): str(v) for k, v in dict(row["q_C"]).items()},
            target_id=str(row["target_id"]),
            confuser_id=str(row["confuser_id"]),
            filler_ids=tuple(str(value) for value in row.get("filler_ids", [])),
            sim_band=str(row.get("sim_band", "")),
            source=str(row.get("source", "suite")),
            cluster_id=str(row.get("cluster_id", "")),
            marked_id=str(row.get("marked_id", "")),
            cluster_K=int(row.get("cluster_K", 0) or 0),
            qT_context_ids=tuple(str(value) for value in row.get("qT_context_ids", [])),
            qC_context_ids=tuple(str(value) for value in row.get("qC_context_ids", [])),
        )
        for row in rows
    ]


def _text(entry: dict[str, Any]) -> str:
    return str(entry.get("text", ""))


def _timestamp(entry: dict[str, Any]) -> str:
    return str(entry.get("timestamp", ""))


def _entry_tokens(entry: dict[str, Any]) -> int:
    try:
        return int(entry.get("token_count", 0) or 0)
    except (TypeError, ValueError):
        return len(str(entry.get("text", "")).split())


def _budget_delta() -> float:
    path = PROJECT_ROOT / "configs" / "budget" / "default.yaml"
    if not path.exists():
        return 0.02
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        if key.strip() == "B_store_delta":
            return float(value.strip())
    return 0.02


def cluster_sim_selected_edge_ids(
    edge_units: list[H2EdgeUnit],
    entries: dict[str, dict[str, Any]],
    cue_T: int = 40,
    b_store_delta: float | None = None,
) -> tuple[set[str], dict[str, Any]]:
    budget_delta = _budget_delta() if b_store_delta is None else float(b_store_delta)
    entries_by_haystack: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries.values():
        haystack_id = str(entry.get("question_id", ""))
        if haystack_id:
            entries_by_haystack[haystack_id].append(entry)

    pair_rows_by_haystack: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for haystack_id, rows in entries_by_haystack.items():
        ordered = sorted(rows, key=lambda row: str(row.get("entry_id", "")))
        for left_idx, left in enumerate(ordered):
            for right in ordered[left_idx + 1 :]:
                left_id = str(left["entry_id"])
                right_id = str(right["entry_id"])
                pair_rows_by_haystack[haystack_id].append(
                    {
                        "pair_id": pair_id(left_id, right_id),
                        "left_id": left_id,
                        "right_id": right_id,
                        "score": cosine_from_entries(left, right),
                    }
                )

    selected_pairs: set[str] = set()
    haystack_summaries = []
    per_pair_cap = max(1, cue_T * 2)
    for haystack_id, rows in sorted(pair_rows_by_haystack.items()):
        total_tokens = sum(_entry_tokens(entry) for entry in entries_by_haystack.get(haystack_id, []))
        budget_tokens = int(total_tokens * budget_delta)
        pair_cap = budget_tokens // per_pair_cap
        ranked = sorted(rows, key=lambda row: (-float(row["score"]), str(row["pair_id"])))
        chosen = ranked[:pair_cap]
        selected_pairs.update(str(row["pair_id"]) for row in chosen)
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

    edge_pairs_by_edge = {
        edge.edge_id: {pair_id(edge.confuser_id, target_id) for target_id in edge.target_ids}
        for edge in edge_units
    }
    edge_pair_ids = {pair_id for pair_ids in edge_pairs_by_edge.values() for pair_id in pair_ids}
    selected_edges = {
        edge_id
        for edge_id, pair_ids in edge_pairs_by_edge.items()
        if pair_ids.intersection(selected_pairs)
    }
    return selected_edges, {
        "definition": "cluster_full_pool_bge_m3_item_item_cosine_with_independent_per_haystack_store_delta_budget",
        "embedding_status": "json_embedding_cosine",
        "embedding_dim": len(next(iter(entries.values())).get("embedding", [])) if entries else 0,
        "b_store_delta": budget_delta,
        "cue_T": cue_T,
        "per_pair_token_cap": per_pair_cap,
        "candidate_edge_units": len(edge_units),
        "edge_pairs": len(edge_pair_ids),
        "full_pool_candidate_pairs": sum(len(rows) for rows in pair_rows_by_haystack.values()),
        "selected_pairs": len(selected_pairs),
        "selected_edge_pairs": len(edge_pair_ids.intersection(selected_pairs)),
        "selected_edge_units": len(selected_edges),
        "selection_recall": len(selected_edges) / len(edge_units) if edge_units else 0.0,
        "haystacks": len(haystack_summaries),
        "haystack_summaries": haystack_summaries,
    }


def _make_h2_edges(scenarios: list[TrapScenario], dataset: str = "suite") -> list[H2EdgeUnit]:
    return [
        H2EdgeUnit(
            edge_id=f"trap::{scenario.scenario_id}",
            dataset=dataset,
            question_id=str(scenario.q_T["probe_id"]),
            haystack_id=scenario.cluster_id or scenario.scenario_id,
            question=str(scenario.q_T["question"]),
            gold=str(scenario.q_T["gold"]),
            is_abstention=False,
            category=scenario.category,
            sim_band=scenario.sim_band,
            confuser_id=scenario.confuser_id,
            target_ids=(scenario.target_id,),
            context_ids=scenario.context_ids_for("q_T"),
            confuser_type="designed_distractor",
            source_edge_type="trap_suite",
            direction="needs_target",
            counterpart_question_id=str(scenario.q_C["probe_id"]),
        )
        for scenario in scenarios
    ]


def _ensure_cluster_contexts(
    scenarios: list[TrapScenario],
    entries: dict[str, dict[str, Any]],
    top_k: int = 10,
) -> list[TrapScenario]:
    missing = [scenario for scenario in scenarios if scenario.source == "cluster" and (not scenario.qT_context_ids or not scenario.qC_context_ids)]
    if not missing:
        return scenarios
    retriever = ClusterStoreRetriever(entries)
    output = []
    for scenario in scenarios:
        if scenario.source != "cluster" or (scenario.qT_context_ids and scenario.qC_context_ids):
            output.append(scenario)
            continue
        q_t = retriever.retrieve(scenario.cluster_id, scenario.q_T["question"], top_k=top_k)
        q_c = retriever.retrieve(scenario.cluster_id, scenario.q_C["question"], top_k=top_k)
        output.append(
            TrapScenario(
                **{
                    **scenario.to_json(),
                    "filler_ids": tuple(scenario.filler_ids),
                    "qT_context_ids": tuple(q_t.entry_ids),
                    "qC_context_ids": tuple(q_c.entry_ids),
                }
            )
        )
    return output


def _cue_line(cue: str) -> str:
    return f"NDD cue: {cue.strip()}"


def _cluster_uniform_budget_maps(
    scenarios: list[TrapScenario],
    entries: dict[str, dict[str, Any]],
    cue_T: int,
    seed: int,
) -> tuple[dict[str, dict[str, str]], dict[str, Any]]:
    clusters = sorted({scenario.cluster_id for scenario in scenarios if scenario.source == "cluster" and scenario.cluster_id})
    entries_by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries.values():
        cluster_id = str(entry.get("question_id", ""))
        if cluster_id in clusters:
            entries_by_cluster[cluster_id].append(entry)
    budget_delta = _budget_delta()
    maps: dict[str, dict[str, str]] = {}
    summaries = []
    for cluster_id in clusters:
        cluster_entries = entries_by_cluster.get(cluster_id, [])
        total_tokens = store_token_total(cluster_entries)
        budget_tokens = int(total_tokens * budget_delta)
        used = 0
        cues: dict[str, str] = {}
        by_id = {str(entry["entry_id"]): entry for entry in cluster_entries}
        for entry_id in stable_hash_order(by_id, seed=seed):
            if budget_tokens <= 0:
                break
            cue = _uniform_cue(by_id[entry_id], T=cue_T, seed=seed)
            cost = count_tokens(_cue_line(cue), allow_fallback=True)
            if cues and used + cost > budget_tokens:
                break
            if cost > budget_tokens:
                continue
            cues[entry_id] = cue
            used += cost
        maps[cluster_id] = cues
        summaries.append(
            {
                "cluster_id": cluster_id,
                "store_entries": len(cluster_entries),
                "store_tokens": total_tokens,
                "budget_tokens": budget_tokens,
                "uniform_cued_entries": len(cues),
                "uniform_cue_tokens": used,
                "coverage": len(cues) / len(cluster_entries) if cluster_entries else 0.0,
            }
        )
    return maps, {
        "definition": "uniform_ctx_cues_sampled_by_stable_hash_under_per_cluster_B_store_delta_budget",
        "b_store_delta": budget_delta,
        "cue_T": cue_T,
        "clusters": len(summaries),
        "total_store_entries": sum(row["store_entries"] for row in summaries),
        "total_uniform_cued_entries": sum(row["uniform_cued_entries"] for row in summaries),
        "mean_coverage": (
            sum(row["coverage"] for row in summaries) / len(summaries)
            if summaries
            else 0.0
        ),
        "cluster_summaries": summaries,
    }


def build_edit_maps(
    scenarios: list[TrapScenario],
    entries: dict[str, dict[str, Any]],
    cue_T: int = 40,
    seed: int = 13,
    reader_role: str = "reader_s",
) -> tuple[dict[str, dict[str, dict[str, str]]], dict[str, Any]]:
    maps: dict[str, dict[str, dict[str, str]]] = {}
    cluster_uniform_maps, uniform_summary = _cluster_uniform_budget_maps(scenarios, entries, cue_T=cue_T, seed=seed)
    for scenario in scenarios:
        target = entries[scenario.target_id]
        confuser = entries[scenario.confuser_id]
        schema_target, schema_confuser = generate_schema_cues(
            _text(target),
            _text(confuser),
            _timestamp(target),
            _timestamp(confuser),
            scenario.schema_type,
            T=cue_T,
            seed=seed,
            model_role=reader_role,
        )
        directive_target, directive_confuser = generate_directive_cues(
            _text(target),
            _text(confuser),
            _timestamp(target),
            _timestamp(confuser),
            T=cue_T,
            seed=seed,
            model_role=reader_role,
        )
        base_context = _ranked_context(entries, scenario.context_ids_for("q_T"))
        uniform_map = (
            cluster_uniform_maps.get(scenario.cluster_id, {})
            if scenario.source == "cluster"
            else _build_uniform_cues(base_context, T=cue_T, seed=seed)
        )
        maps[scenario.scenario_id] = {
            "ccg_ndd_schema": {
                scenario.target_id: schema_target,
                scenario.confuser_id: schema_confuser,
            },
            "ccg_ndd_directive": {
                scenario.target_id: directive_target,
                scenario.confuser_id: directive_confuser,
            },
            "uniform_ctx": uniform_map,
        }
    return maps, uniform_summary


def _strategy_context(
    scenario: TrapScenario,
    entries: dict[str, dict[str, Any]],
    edit_maps: dict[str, dict[str, dict[str, str]]],
    sim_selected: set[str],
    strategy: str,
    direction: str,
) -> list[dict[str, Any]]:
    base_context = _ranked_context(entries, scenario.context_ids_for(direction))
    if strategy == "no_edit":
        return [dict(entry) for entry in base_context]
    if strategy == "ccg_deletion":
        return [dict(entry) for entry in base_context if str(entry.get("entry_id")) != scenario.confuser_id]
    if strategy == "ccg_ndd_schema":
        return _apply_cues(base_context, edit_maps[scenario.scenario_id]["ccg_ndd_schema"])
    if strategy == "ccg_ndd_directive":
        return _apply_cues(base_context, edit_maps[scenario.scenario_id]["ccg_ndd_directive"])
    if strategy == "uniform_ctx":
        return _apply_cues(base_context, edit_maps[scenario.scenario_id]["uniform_ctx"])
    if strategy == "sim_edit":
        return (
            _apply_cues(base_context, edit_maps[scenario.scenario_id]["ccg_ndd_schema"])
            if f"trap::{scenario.scenario_id}" in sim_selected
            else [dict(entry) for entry in base_context]
        )
    raise ValueError(f"Unknown net utility strategy: {strategy}")


def evaluate_net_utility(
    scenarios: list[TrapScenario],
    entries: dict[str, dict[str, Any]],
    edit_maps: dict[str, dict[str, dict[str, str]]],
    sim_selected: set[str],
    workers: int = 16,
    reader_role: str = "reader_s",
) -> list[dict[str, Any]]:
    jobs = [
        (scenario, strategy, direction, seed)
        for scenario in scenarios
        for strategy in STRATEGIES
        for direction in ("q_T", "q_C")
        for seed in SEEDS
    ]

    def run(job: tuple[TrapScenario, str, str, int]) -> dict[str, Any]:
        scenario, strategy, direction, seed = job
        query = scenario.q_T if direction == "q_T" else scenario.q_C
        result = answer_and_judge(
            question=query["question"],
            gold=query["gold"],
            entries=_strategy_context(scenario, entries, edit_maps, sim_selected, strategy, direction),
            is_abstention=False,
            seed=seed,
            reader_role=reader_role,
        )
        return {
            **scenario.to_json(),
            "reader_role": reader_role,
            "strategy": strategy,
            "direction": direction,
            "seed": seed,
            "question_id": query["probe_id"],
            "question": query["question"],
            "gold": query["gold"],
            "correct": bool(result.correct),
            "answer": result.answer,
            "cache_hits": result.cache_hits,
            "cache_misses": result.cache_misses,
            "sim_selected": f"trap::{scenario.scenario_id}" in sim_selected,
        }

    return run_batch(jobs, run, max_workers=workers)


def stable_direction_flags(rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, bool]]]:
    by_strategy_scene_direction: dict[str, dict[str, dict[str, list[bool]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        by_strategy_scene_direction[str(row["strategy"])][str(row["scenario_id"])][str(row["direction"])].append(bool(row.get("correct")))
    return {
        strategy: {
            scenario_id: {
                direction: bool(values) and all(values)
                for direction, values in direction_rows.items()
            }
            for scenario_id, direction_rows in scene_rows.items()
        }
        for strategy, scene_rows in by_strategy_scene_direction.items()
    }


def _nbg(target_success: int, confuser_success: int, total: int, lam: float) -> float:
    return (target_success + lam * confuser_success - lam * total) / total if total else 0.0


def _strategy_metrics(scenarios: list[TrapScenario], flags: dict[str, dict[str, dict[str, bool]]]) -> dict[str, Any]:
    output = {}
    total = len(scenarios)
    for strategy in STRATEGIES:
        scene_rows = flags.get(strategy, {})
        target_success = sum(1 for scenario in scenarios if scene_rows.get(scenario.scenario_id, {}).get("q_T", False))
        confuser_success = sum(1 for scenario in scenarios if scene_rows.get(scenario.scenario_id, {}).get("q_C", False))
        output[strategy] = {
            "n": total,
            "target_recovered": target_success,
            "target_recovery": wilson_ci(target_success, total),
            "confuser_preserved": confuser_success,
            "confuser_preservation": wilson_ci(confuser_success, total),
            "nbg_lambda0_5": _nbg(target_success, confuser_success, total, 0.5),
            "nbg_lambda1": _nbg(target_success, confuser_success, total, 1.0),
            "nbg_lambda2": _nbg(target_success, confuser_success, total, 2.0),
        }
    return output


def _better(left: dict[str, bool], right: dict[str, bool]) -> bool:
    left_t = bool(left.get("q_T", False))
    left_c = bool(left.get("q_C", False))
    right_t = bool(right.get("q_T", False))
    right_c = bool(right.get("q_C", False))
    return (left_t >= right_t and left_c >= right_c) and (left_t > right_t or left_c > right_c)


def paired_net_tests(scenarios: list[TrapScenario], flags: dict[str, dict[str, dict[str, bool]]]) -> tuple[dict[str, Any], dict[str, Any]]:
    schema = flags.get("ccg_ndd_schema", {})
    tests = {}
    p_values = {}
    for control in ("ccg_deletion", "uniform_ctx", "ccg_ndd_directive", "sim_edit", "no_edit"):
        control_rows = flags.get(control, {})
        schema_better = []
        control_better = []
        details = []
        for scenario in scenarios:
            left = schema.get(scenario.scenario_id, {})
            right = control_rows.get(scenario.scenario_id, {})
            left_better = _better(left, right)
            right_better = _better(right, left)
            schema_better.append(left_better)
            control_better.append(right_better)
            details.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "schema": {"q_T": bool(left.get("q_T", False)), "q_C": bool(left.get("q_C", False))},
                    control: {"q_T": bool(right.get("q_T", False)), "q_C": bool(right.get("q_C", False))},
                    "schema_better": left_better,
                    "control_better": right_better,
                }
            )
        test = mcnemar_exact(schema_better, control_better)
        name = f"ccg_ndd_schema_vs_{control}"
        tests[name] = {
            **test,
            "schema_net_better": sum(schema_better),
            "control_net_better": sum(control_better),
            "ties_or_tradeoffs": len(scenarios) - sum(schema_better) - sum(control_better),
            "scene_details": details,
        }
        p_values[name] = float(test["p"])
    return tests, holm_adjust(p_values)


def _net_score(direction_flags: dict[str, bool], lam: float = 1.0) -> float:
    return (1.0 if direction_flags.get("q_T") else 0.0) + lam * (1.0 if direction_flags.get("q_C") else 0.0)


def paired_net_score_tests(
    scenarios: list[TrapScenario],
    flags: dict[str, dict[str, dict[str, bool]]],
    lam: float = 1.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Primary gate test: paired comparison on per-scenario net score (q_T + lam*q_C).

    Captures the realistic trade-off win (schema fixes target AND keeps confuser -> net 2 beats
    deletion's net 1), which the Pareto-dominance McNemar discards as a tie. Exact sign test via
    mcnemar_exact + a Wilcoxon signed-rank supplement (scipy) for magnitude.
    """
    schema = flags.get("ccg_ndd_schema", {})
    tests: dict[str, Any] = {}
    p_values: dict[str, float] = {}
    for control in ("ccg_deletion", "uniform_ctx", "ccg_ndd_directive", "sim_edit", "no_edit"):
        control_rows = flags.get(control, {})
        schema_wins: list[bool] = []
        control_wins: list[bool] = []
        diffs: list[float] = []
        for scenario in scenarios:
            ns = _net_score(schema.get(scenario.scenario_id, {}), lam)
            nc = _net_score(control_rows.get(scenario.scenario_id, {}), lam)
            schema_wins.append(ns > nc)
            control_wins.append(nc > ns)
            diffs.append(ns - nc)
        sign_test = mcnemar_exact(schema_wins, control_wins)
        wilcoxon_p: float | None = None
        nonzero = [d for d in diffs if d != 0.0]
        if nonzero:
            try:
                from scipy.stats import wilcoxon

                wilcoxon_p = float(wilcoxon(diffs, zero_method="wilcox", alternative="two-sided").pvalue)
            except Exception:
                wilcoxon_p = None
        name = f"ccg_ndd_schema_vs_{control}"
        tests[name] = {
            **sign_test,
            "schema_net_score_wins": sum(schema_wins),
            "control_net_score_wins": sum(control_wins),
            "ties": len(scenarios) - sum(schema_wins) - sum(control_wins),
            "mean_net_score_diff": (sum(diffs) / len(diffs)) if diffs else 0.0,
            "wilcoxon_p": wilcoxon_p,
        }
        p_values[name] = float(sign_test["p"])
    return tests, holm_adjust(p_values)


def summarize_net_utility(
    scenarios: list[TrapScenario],
    rows: list[dict[str, Any]],
    sim_summary: dict[str, Any],
    dataset: str = "suite",
    reader_role: str = "reader_s",
) -> dict[str, Any]:
    flags = stable_direction_flags(rows)
    mcnemar, holm = paired_net_tests(scenarios, flags)
    net_sign, net_sign_holm = paired_net_score_tests(scenarios, flags, lam=1.0)
    return {
        "dataset": dataset,
        "reader_role": reader_role,
        "scenarios": len(scenarios),
        "strategies": _strategy_metrics(scenarios, flags),
        "net_score_sign_test": net_sign,
        "net_score_sign_holm": net_sign_holm,
        "mcnemar_net_better": mcnemar,
        "holm": holm,
        "sim_selection": sim_summary,
        "scene_outcomes": [
            {
                **scenario.to_json(),
                "stable_correct": {
                    strategy: {
                        "q_T": bool(flags.get(strategy, {}).get(scenario.scenario_id, {}).get("q_T", False)),
                        "q_C": bool(flags.get(strategy, {}).get(scenario.scenario_id, {}).get("q_C", False)),
                    }
                    for strategy in STRATEGIES
                },
            }
            for scenario in scenarios
        ],
    }


def _metric_estimate(metrics: dict[str, Any], strategy: str, field: str) -> float:
    value = metrics.get(strategy, {}).get(field, 0.0)
    if isinstance(value, dict):
        return float(value.get("estimate", 0.0))
    return float(value or 0.0)


def _load_report(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_robustness_32b_report(report_32b: dict[str, Any]) -> None:
    report_8b = _load_report(PROJECT_ROOT / "results" / "net_utility" / "cluster" / "report.json")
    filter_32b = _load_report(PROJECT_ROOT / "results" / "net_utility" / "cluster_32b" / "trap_suite_build_report.json")
    strategies = ("no_edit", "uniform_ctx", "sim_edit", "ccg_ndd_schema", "ccg_ndd_directive", "ccg_deletion")
    lines = [
        "# Qwen3-32B Reader Robustness",
        "",
        "## Scope",
        "",
        "This is a non-blocking robustness pass on a stratified cluster trap subsample. The main paper results remain the Qwen3-8B reader unless this pass is explicitly promoted after review.",
        "",
        "## Trap Filter",
        "",
    ]
    if filter_32b:
        summary = filter_32b.get("filter_summary", {})
        sub = (filter_32b.get("candidate_summary") or {}).get("subsample", {})
        lines.extend(
            [
                f"- Reader role: `{filter_32b.get('reader_role', 'reader_l')}`",
                f"- Candidate subsample: {sub.get('output_candidates', 0)} / {sub.get('input_candidates', 0)}",
                f"- 32B retained stable traps: {summary.get('retained_scenarios', 0)}",
                f"- Retained schema counts: `{summary.get('retained_schema_counts', {})}`",
                "",
            ]
        )
    else:
        lines.extend(["- 32B trap filter report not found.", ""])
    lines.extend(
        [
            "## Net Utility",
            "",
            "| Reader | Scenarios | Strategy | Target recovery | Confuser preservation | NBG lambda=1 |",
            "| --- | ---: | --- | ---: | ---: | ---: |",
        ]
    )
    for label, report in (("8B", report_8b), ("32B", report_32b)):
        if not report:
            continue
        metrics = report.get("strategies", {})
        for strategy in strategies:
            if strategy not in metrics:
                continue
            lines.append(
                f"| {label} | {report.get('scenarios', 0)} | {strategy} | "
                f"{_metric_estimate(metrics, strategy, 'target_recovery'):.3f} | "
                f"{_metric_estimate(metrics, strategy, 'confuser_preservation'):.3f} | "
                f"{_metric_estimate(metrics, strategy, 'nbg_lambda1'):.3f} |"
            )
    sign = report_32b.get("net_score_sign_test", {})
    lines.extend(["", "## 32B Paired Net-Score Tests", ""])
    for name, row in sorted(sign.items()):
        lines.append(
            f"- `{name}`: p={float(row.get('p', 1.0)):.4g}, "
            f"schema_wins={row.get('schema_net_score_wins')}, "
            f"control_wins={row.get('control_net_score_wins')}, ties={row.get('ties')}"
        )
    ROBUSTNESS_32B_PATH.parent.mkdir(parents=True, exist_ok=True)
    ROBUSTNESS_32B_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_net_utility(
    dataset: str = "suite",
    workers: int = 16,
    trap_suite_path: Path | None = None,
    cue_T: int = 40,
    reader_role: str = "reader_s",
    plan_only: bool = False,
) -> dict[str, Any]:
    if dataset not in {"suite", "cluster"}:
        raise ValueError("Net utility supports dataset='suite' or dataset='cluster'")
    trap_path = trap_suite_path or _default_trap_suite_path(dataset, reader_role=reader_role)
    scenarios = load_trap_suite(trap_path)
    result_dir = _results_dir(dataset, reader_role=reader_role)
    result_dir.mkdir(parents=True, exist_ok=True)
    if plan_only:
        report = {
            "dataset": dataset,
            "reader_role": reader_role,
            "status": "plan_only_no_reader_judge",
            "trap_suite_path": str(trap_path),
            "scenarios": len(scenarios),
            "sim_selection": {"status": "skipped_plan_only"},
        }
        (result_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        return report
    entries = load_store_entries(dataset)
    if dataset == "cluster":
        scenarios = _ensure_cluster_contexts(scenarios, entries)
    edge_units = _make_h2_edges(scenarios, dataset=dataset)
    if dataset == "cluster":
        sim_selected, sim_summary = cluster_sim_selected_edge_ids(edge_units, entries=entries, cue_T=cue_T)
    else:
        sim_selected, sim_summary = sim_selected_edge_ids("suite", edge_units, entries=entries, cue_T=cue_T)
    edit_maps, uniform_summary = build_edit_maps(scenarios, entries, cue_T=cue_T, seed=13, reader_role=reader_role)
    rows = evaluate_net_utility(
        scenarios,
        entries,
        edit_maps,
        sim_selected,
        workers=workers,
        reader_role=reader_role,
    )
    _write_jsonl(result_dir / "net_utility_eval.jsonl", rows)
    report = summarize_net_utility(scenarios, rows, sim_summary, dataset=dataset, reader_role=reader_role)
    report["status"] = "completed"
    report["trap_suite_path"] = str(trap_path)
    report["uniform_budget"] = uniform_summary
    (result_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    if dataset == "cluster" and reader_role == "reader_l":
        write_robustness_32b_report(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["suite", "cluster"], default="suite")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--trap-suite", type=Path, default=None)
    parser.add_argument("--cue-T", type=int, default=40)
    parser.add_argument("--reader-role", default="reader_s", choices=["reader_s", "reader_l"])
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    report = run_net_utility(
        dataset=args.dataset,
        workers=args.workers,
        trap_suite_path=args.trap_suite,
        cue_T=args.cue_T,
        reader_role=args.reader_role,
        plan_only=args.plan_only,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
