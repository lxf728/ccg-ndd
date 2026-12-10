from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from src.eval.answer import answer_and_judge, run_batch
from src.repair.schema_ndd import SCHEMA_BY_CATEGORY
from src.suite.cluster_retrieval import ClusterStoreRetriever
from src.suite.cluster_suite import load_cluster_entries, load_cluster_suite


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUITE_PATH = PROJECT_ROOT / "data" / "suite" / "processed" / "suite.jsonl"
STORE_PATH = PROJECT_ROOT / "data" / "suite" / "processed" / "store.jsonl"
TRAP_SUITE_PATH = PROJECT_ROOT / "data" / "suite" / "processed" / "trap_suite.jsonl"
CLUSTER_TRAP_SUITE_PATH = PROJECT_ROOT / "data" / "suite" / "processed" / "cluster_trap_suite.jsonl"
CLUSTER_TRAP_SUBSAMPLE_PATH = PROJECT_ROOT / "data" / "suite" / "processed" / "cluster_trap_suite_sub200.jsonl"
RESULTS_DIR = PROJECT_ROOT / "results" / "net_utility" / "suite"
SEEDS = (13, 42)
FILTER_CONDITIONS = (
    "qT_target_only",
    "qT_full_context",
    "qT_without_confuser",
    "qC_full_context",
    "qC_without_confuser",
)
CLUSTER_RETRIEVAL_TOP_K = 10


@dataclass(frozen=True)
class TrapCandidate:
    scenario_id: str
    category: str
    schema_type: str
    q_T: dict[str, str]
    q_C: dict[str, str]
    target_id: str
    confuser_id: str
    filler_ids: tuple[str, ...]
    sim_band: str
    source: str = "suite"
    cluster_id: str = ""
    marked_id: str = ""
    cluster_K: int = 0

    @property
    def candidate_id(self) -> str:
        return self.scenario_id

    @property
    def context_ids(self) -> tuple[str, ...]:
        return (self.target_id, self.confuser_id, *self.filler_ids)

    @property
    def without_confuser_ids(self) -> tuple[str, ...]:
        return (self.target_id, *self.filler_ids)

    def to_json(self) -> dict[str, Any]:
        row = asdict(self)
        row["filler_ids"] = list(self.filler_ids)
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


def load_suite_records(path: Path = SUITE_PATH) -> list[dict[str, Any]]:
    return _read_jsonl(path)


def load_store_entries(path: Path = STORE_PATH) -> dict[str, dict[str, Any]]:
    return {str(row["entry_id"]): row for row in _read_jsonl(path)}


def _results_dir(source: str, reader_role: str = "reader_s") -> Path:
    if source == "cluster" and reader_role == "reader_l":
        return PROJECT_ROOT / "results" / "net_utility" / "cluster_32b"
    if reader_role != "reader_s":
        return PROJECT_ROOT / "results" / "net_utility" / f"{source}_{reader_role}"
    return PROJECT_ROOT / "results" / "net_utility" / source


def _source_to_entry(entries: dict[str, dict[str, Any]]) -> dict[str, str]:
    mapping = {}
    for entry_id, entry in entries.items():
        for source_id in entry.get("source_ids", []) or []:
            mapping[str(source_id)] = entry_id
    return mapping


def _probe_payload(probe: dict[str, Any]) -> dict[str, str]:
    return {
        "probe_id": str(probe["probe_id"]),
        "question": str(probe.get("question", "")),
        "gold": str(probe.get("gold", "")),
    }


def build_trap_candidates(
    category: str = "A",
    scenarios: list[dict[str, Any]] | None = None,
    entries: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[TrapCandidate], dict[str, Any]]:
    scenarios = scenarios if scenarios is not None else load_suite_records()
    entries = entries if entries is not None else load_store_entries()
    source_map = _source_to_entry(entries)
    candidates: list[TrapCandidate] = []
    skipped: Counter[str] = Counter()
    for scenario in scenarios:
        if str(scenario.get("category")) != category:
            continue
        scenario_id = str(scenario["scenario_id"])
        probes = {str(probe.get("probe_type")): probe for probe in scenario.get("probes", []) or []}
        q_t = probes.get("needs_target")
        q_c = probes.get("needs_distractor")
        if q_t is None or q_c is None:
            skipped["missing_needed_probe"] += 1
            continue
        target_id = source_map.get(f"{scenario_id}::target")
        confuser_id = source_map.get(f"{scenario_id}::distractor")
        filler_ids = [
            source_map[str(filler["filler_id"])]
            for filler in scenario.get("filler_sessions", []) or []
            if str(filler.get("filler_id")) in source_map
        ]
        if not target_id or not confuser_id:
            skipped["missing_target_or_confuser_entry"] += 1
            continue
        if len(filler_ids) < 8:
            skipped["missing_fillers"] += 1
            continue
        candidates.append(
            TrapCandidate(
                scenario_id=scenario_id,
                category=category,
                schema_type=SCHEMA_BY_CATEGORY[category],
                q_T=_probe_payload(q_t),
                q_C=_probe_payload(q_c),
                target_id=target_id,
                confuser_id=confuser_id,
                filler_ids=tuple(filler_ids[:8]),
                sim_band=str(scenario.get("sim_band", "")),
            )
        )
    return candidates, {
        "category": category,
        "source_scenarios": sum(1 for scenario in scenarios if str(scenario.get("category")) == category),
        "candidate_scenarios": len(candidates),
        "candidate_band_counts": dict(sorted(Counter(row.sim_band for row in candidates).items())),
        "skipped": dict(sorted(skipped.items())),
    }


def _cluster_filler_ids(cluster: dict[str, Any]) -> tuple[str, ...]:
    return tuple(str(row["entry_id"]) for row in cluster.get("fillers", []) or [] if row.get("entry_id"))


def build_cluster_trap_candidates(
    category: str = "all",
    clusters: list[dict[str, Any]] | None = None,
    entries: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[TrapCandidate], dict[str, Any]]:
    clusters = clusters if clusters is not None else load_cluster_suite()
    entries = entries if entries is not None else load_cluster_entries()
    categories = sorted(SCHEMA_BY_CATEGORY) if category == "all" else [category]
    candidates: list[TrapCandidate] = []
    skipped: Counter[str] = Counter()
    for cluster in clusters:
        schema_family = str(cluster.get("schema_family") or cluster.get("category") or "")
        if schema_family not in categories:
            continue
        cluster_id = str(cluster["cluster_id"])
        hub = cluster.get("hub") or {}
        q_c = hub.get("q_C")
        confuser_id = str(hub.get("entry_id", ""))
        filler_ids = _cluster_filler_ids(cluster)
        if not q_c or not confuser_id or confuser_id not in entries:
            skipped["missing_hub_or_qC"] += 1
            continue
        if len(filler_ids) < 1:
            skipped["missing_fillers"] += 1
            continue
        for marked in cluster.get("marked", []) or []:
            q_t = marked.get("q_T")
            target_id = str(marked.get("entry_id", ""))
            marked_id = str(marked.get("marked_id", ""))
            if not q_t or not target_id or target_id not in entries:
                skipped["missing_marked_or_qT"] += 1
                continue
            slot = int(marked.get("slot", len(candidates)))
            candidates.append(
                TrapCandidate(
                    scenario_id=f"{cluster_id}::marked_{slot:02d}",
                    category=schema_family,
                    schema_type=str(cluster.get("schema_type") or SCHEMA_BY_CATEGORY.get(schema_family, "")),
                    q_T=_probe_payload(q_t),
                    q_C=_probe_payload(q_c),
                    target_id=target_id,
                    confuser_id=confuser_id,
                    filler_ids=filler_ids,
                    sim_band=str(cluster.get("sim_band", "cluster")),
                    source="cluster",
                    cluster_id=cluster_id,
                    marked_id=marked_id,
                    cluster_K=int(cluster.get("K", 0) or 0),
                )
            )
    return candidates, {
        "source": "cluster_suite",
        "category": category,
        "source_clusters": sum(
            1
            for cluster in clusters
            if str(cluster.get("schema_family") or cluster.get("category") or "") in categories
        ),
        "candidate_scenarios": len(candidates),
        "candidate_schema_counts": dict(sorted(Counter(row.category for row in candidates).items())),
        "candidate_cluster_count": len({row.cluster_id for row in candidates if row.cluster_id}),
        "skipped": dict(sorted(skipped.items())),
    }


def _ranked_context(entries: dict[str, dict[str, Any]], entry_ids: Iterable[str]) -> list[dict[str, Any]]:
    rows = []
    for rank, entry_id in enumerate(entry_ids, 1):
        if entry_id not in entries:
            continue
        row = dict(entries[entry_id])
        row["retrieval_score"] = 1.0 / rank
        rows.append(row)
    return rows


def _stable_sample_key(seed: int, candidate: TrapCandidate) -> str:
    return hashlib.sha256(f"{seed}:{candidate.scenario_id}".encode("utf-8")).hexdigest()


def _balanced_targets(labels: list[str], capacities: dict[str, int], total: int) -> dict[str, int]:
    if total <= 0 or not labels:
        return {}
    base = total // len(labels)
    remainder = total % len(labels)
    targets = {
        label: min(capacities[label], base + (1 if idx < remainder else 0))
        for idx, label in enumerate(labels)
    }
    while sum(targets.values()) < min(total, sum(capacities.values())):
        changed = False
        for label in labels:
            if targets[label] < capacities[label]:
                targets[label] += 1
                changed = True
                if sum(targets.values()) >= min(total, sum(capacities.values())):
                    break
        if not changed:
            break
    return targets


def _balanced_take(
    rows: list[TrapCandidate],
    total: int,
    seed: int,
    key_fn,
) -> list[TrapCandidate]:
    if total >= len(rows):
        return sorted(rows, key=lambda candidate: _stable_sample_key(seed, candidate))
    grouped: dict[str, list[TrapCandidate]] = defaultdict(list)
    for row in rows:
        grouped[str(key_fn(row))].append(row)
    labels = sorted(grouped)
    capacities = {label: len(grouped[label]) for label in labels}
    targets = _balanced_targets(labels, capacities, total)
    selected: list[TrapCandidate] = []
    selected_ids: set[str] = set()
    for label in labels:
        ordered = sorted(grouped[label], key=lambda candidate: _stable_sample_key(seed, candidate))
        chosen = ordered[: targets.get(label, 0)]
        selected.extend(chosen)
        selected_ids.update(candidate.scenario_id for candidate in chosen)
    if len(selected) < total:
        leftovers = [
            row
            for row in sorted(rows, key=lambda candidate: _stable_sample_key(seed, candidate))
            if row.scenario_id not in selected_ids
        ]
        selected.extend(leftovers[: total - len(selected)])
    return sorted(selected, key=lambda candidate: _stable_sample_key(seed, candidate))


def subsample_trap_candidates(
    candidates: list[TrapCandidate],
    subsample: int | None,
    seed: int = 13,
) -> tuple[list[TrapCandidate], dict[str, Any]]:
    if not subsample or subsample >= len(candidates):
        return candidates, {
            "enabled": False,
            "requested": subsample,
            "input_candidates": len(candidates),
            "output_candidates": len(candidates),
        }
    by_category: dict[str, list[TrapCandidate]] = defaultdict(list)
    for candidate in candidates:
        by_category[candidate.category].append(candidate)
    labels = sorted(by_category)
    targets = _balanced_targets(labels, {label: len(by_category[label]) for label in labels}, subsample)
    selected: list[TrapCandidate] = []
    selected_ids: set[str] = set()
    for label in labels:
        rows = _balanced_take(by_category[label], targets.get(label, 0), seed=seed, key_fn=lambda row: row.sim_band)
        selected.extend(rows)
        selected_ids.update(row.scenario_id for row in rows)
    if len(selected) < subsample:
        leftovers = [
            row
            for row in sorted(candidates, key=lambda candidate: _stable_sample_key(seed, candidate))
            if row.scenario_id not in selected_ids
        ]
        selected.extend(leftovers[: subsample - len(selected)])
    selected = sorted(selected[:subsample], key=lambda candidate: _stable_sample_key(seed, candidate))
    return selected, {
        "enabled": True,
        "requested": subsample,
        "seed": seed,
        "input_candidates": len(candidates),
        "output_candidates": len(selected),
        "category_counts": dict(sorted(Counter(candidate.category for candidate in selected).items())),
        "category_band_counts": {
            f"{category}:{band}": count
            for (category, band), count in sorted(Counter((candidate.category, candidate.sim_band) for candidate in selected).items())
        },
    }


def build_cluster_retrieval_contexts(
    candidates: list[TrapCandidate],
    entries: dict[str, dict[str, Any]],
    top_k: int = CLUSTER_RETRIEVAL_TOP_K,
) -> tuple[list[TrapCandidate], dict[str, dict[str, tuple[str, ...]]], dict[str, Any]]:
    retriever = ClusterStoreRetriever(entries)
    retained_candidates: list[TrapCandidate] = []
    contexts: dict[str, dict[str, tuple[str, ...]]] = {}
    skipped: Counter[str] = Counter()
    examples: dict[str, list[str]] = defaultdict(list)
    for candidate in candidates:
        if not candidate.cluster_id:
            skipped["missing_cluster_id"] += 1
            continue
        q_t = retriever.retrieve(candidate.cluster_id, candidate.q_T["question"], top_k=top_k)
        q_c = retriever.retrieve(candidate.cluster_id, candidate.q_C["question"], top_k=top_k)
        q_t_ids = q_t.entry_ids
        q_c_ids = q_c.entry_ids
        if candidate.target_id not in q_t_ids:
            skipped["qT_topk_missing_target"] += 1
            if len(examples["qT_topk_missing_target"]) < 5:
                examples["qT_topk_missing_target"].append(candidate.scenario_id)
            continue
        if candidate.confuser_id not in q_t_ids:
            skipped["qT_topk_missing_hub"] += 1
            if len(examples["qT_topk_missing_hub"]) < 5:
                examples["qT_topk_missing_hub"].append(candidate.scenario_id)
            continue
        if candidate.confuser_id not in q_c_ids:
            skipped["qC_topk_missing_hub"] += 1
            if len(examples["qC_topk_missing_hub"]) < 5:
                examples["qC_topk_missing_hub"].append(candidate.scenario_id)
            continue
        contexts[candidate.scenario_id] = {"q_T": q_t_ids, "q_C": q_c_ids}
        retained_candidates.append(candidate)
    return retained_candidates, contexts, {
        "retrieval_top_k": top_k,
        "input_candidates": len(candidates),
        "retrieval_ready_candidates": len(retained_candidates),
        "skipped": dict(sorted(skipped.items())),
        "skip_examples": dict(sorted(examples.items())),
    }


def _condition_context(
    candidate: TrapCandidate,
    entries: dict[str, dict[str, Any]],
    condition: str,
    retrieved_contexts: dict[str, dict[str, tuple[str, ...]]] | None = None,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    retrieved = (retrieved_contexts or {}).get(candidate.scenario_id)
    if condition == "qT_target_only":
        return candidate.q_T, _ranked_context(entries, [candidate.target_id])
    if condition == "qT_full_context":
        if retrieved:
            return candidate.q_T, _ranked_context(entries, retrieved["q_T"])
        return candidate.q_T, _ranked_context(entries, candidate.context_ids)
    if condition == "qT_without_confuser":
        if retrieved:
            return candidate.q_T, _ranked_context(entries, [entry_id for entry_id in retrieved["q_T"] if entry_id != candidate.confuser_id])
        return candidate.q_T, _ranked_context(entries, candidate.without_confuser_ids)
    if condition == "qC_full_context":
        if retrieved:
            return candidate.q_C, _ranked_context(entries, retrieved["q_C"])
        return candidate.q_C, _ranked_context(entries, candidate.context_ids)
    if condition == "qC_without_confuser":
        if retrieved:
            return candidate.q_C, _ranked_context(entries, [entry_id for entry_id in retrieved["q_C"] if entry_id != candidate.confuser_id])
        return candidate.q_C, _ranked_context(entries, candidate.without_confuser_ids)
    raise ValueError(f"Unknown trap filter condition: {condition}")


def _condition_all(rows: dict[str, dict[int, bool]], condition: str, expected: bool, seeds: tuple[int, ...]) -> bool:
    values = rows.get(condition, {})
    return all(values.get(seed) is expected for seed in seeds)


def retained_trap_ids_from_filter_rows(rows: list[dict[str, Any]], seeds: tuple[int, ...] = SEEDS) -> set[str]:
    by_candidate: dict[str, dict[str, dict[int, bool]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        by_candidate[str(row["scenario_id"])][str(row["condition"])][int(row["seed"])] = bool(row.get("correct"))
    retained = set()
    for scenario_id, condition_rows in by_candidate.items():
        if (
            _condition_all(condition_rows, "qT_target_only", True, seeds)
            and _condition_all(condition_rows, "qT_full_context", False, seeds)
            and _condition_all(condition_rows, "qT_without_confuser", True, seeds)
            and _condition_all(condition_rows, "qC_full_context", True, seeds)
            # R1: confuser must be non-disposable -- deleting it must break q_C (both seeds),
            # otherwise deletion is "free" on this scenario and dilutes NDD's net advantage.
            and _condition_all(condition_rows, "qC_without_confuser", False, seeds)
        ):
            retained.add(scenario_id)
    return retained


def trap_filter_summary(
    candidates: list[TrapCandidate],
    rows: list[dict[str, Any]],
    low_power_threshold: int = 60,
    seeds: tuple[int, ...] = SEEDS,
) -> dict[str, Any]:
    retained_ids = retained_trap_ids_from_filter_rows(rows, seeds=seeds)
    by_candidate: dict[str, dict[str, dict[int, bool]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        by_candidate[str(row["scenario_id"])][str(row["condition"])][int(row["seed"])] = bool(row.get("correct"))
    pass_counts = Counter()
    deletion_ok = Counter()
    for candidate in candidates:
        condition_rows = by_candidate.get(candidate.scenario_id, {})
        for condition in FILTER_CONDITIONS:
            if _condition_all(condition_rows, condition, True, seeds):
                pass_counts[f"{condition}_all_success"] += 1
        if _condition_all(condition_rows, "qC_without_confuser", True, seeds):
            deletion_ok["qC_after_deletion_all_success"] += 1
        elif all(seed in condition_rows.get("qC_without_confuser", {}) for seed in seeds):
            deletion_ok["qC_after_deletion_has_failure"] += 1
    retained = [candidate for candidate in candidates if candidate.scenario_id in retained_ids]
    return {
        "candidate_scenarios": len(candidates),
        "retained_scenarios": len(retained),
        "status": "OK" if len(retained) >= low_power_threshold else "LOW_POWER",
        "low_power_threshold": low_power_threshold,
        "retained_band_counts": dict(sorted(Counter(candidate.sim_band for candidate in retained).items())),
        "retained_schema_counts": dict(sorted(Counter(candidate.category for candidate in retained).items())),
        "retained_cluster_count": len({candidate.cluster_id for candidate in retained if candidate.cluster_id}),
        "retained_per_cluster": dict(
            sorted(Counter(candidate.cluster_id for candidate in retained if candidate.cluster_id).items())
        ),
        "condition_pass_counts": dict(sorted(pass_counts.items())),
        "deletion_self_check_counts": dict(sorted(deletion_ok.items())),
    }


def _retained_rows(
    candidates: list[TrapCandidate],
    rows: list[dict[str, Any]],
    retrieved_contexts: dict[str, dict[str, tuple[str, ...]]] | None = None,
) -> list[dict[str, Any]]:
    retained_ids = retained_trap_ids_from_filter_rows(rows)
    by_candidate: dict[str, dict[str, dict[int, bool]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        by_candidate[str(row["scenario_id"])][str(row["condition"])][int(row["seed"])] = bool(row.get("correct"))
    output = []
    for candidate in candidates:
        if candidate.scenario_id not in retained_ids:
            continue
        condition_rows = by_candidate[candidate.scenario_id]
        qC_baseline_ok = _condition_all(condition_rows, "qC_full_context", True, SEEDS)
        qC_after_deletion_ok = _condition_all(condition_rows, "qC_without_confuser", True, SEEDS)
        row = {
            **candidate.to_json(),
            "qC_baseline_ok": qC_baseline_ok,
            "qC_after_deletion_ok": qC_after_deletion_ok,
            "filter_seed_results": {
                condition: {str(seed): bool(condition_rows.get(condition, {}).get(seed, False)) for seed in SEEDS}
                for condition in FILTER_CONDITIONS
            },
        }
        retrieved = (retrieved_contexts or {}).get(candidate.scenario_id)
        if retrieved:
            row["qT_context_ids"] = list(retrieved["q_T"])
            row["qC_context_ids"] = list(retrieved["q_C"])
            row["retrieval_top_k"] = CLUSTER_RETRIEVAL_TOP_K
        output.append(row)
    return output


def evaluate_trap_filter(
    candidates: list[TrapCandidate],
    entries: dict[str, dict[str, Any]],
    workers: int = 16,
    retrieved_contexts: dict[str, dict[str, tuple[str, ...]]] | None = None,
    reader_role: str = "reader_s",
) -> list[dict[str, Any]]:
    jobs = [
        (candidate, seed, condition)
        for candidate in candidates
        for seed in SEEDS
        for condition in FILTER_CONDITIONS
    ]

    def run(job: tuple[TrapCandidate, int, str]) -> dict[str, Any]:
        candidate, seed, condition = job
        query, context = _condition_context(candidate, entries, condition, retrieved_contexts=retrieved_contexts)
        result = answer_and_judge(
            question=query["question"],
            gold=query["gold"],
            entries=context,
            is_abstention=False,
            seed=seed,
            reader_role=reader_role,
        )
        return {
            **candidate.to_json(),
            "reader_role": reader_role,
            "seed": seed,
            "condition": condition,
            "context_ids": [str(entry.get("entry_id")) for entry in context],
            "correct": bool(result.correct),
            "answer": result.answer,
            "cache_hits": result.cache_hits,
            "cache_misses": result.cache_misses,
        }

    return run_batch(jobs, run, max_workers=workers)


def build_trap_suite(
    category: str | None = None,
    source: str = "suite",
    workers: int = 16,
    output_path: Path | None = None,
    reader_role: str = "reader_s",
    subsample: int | None = None,
    plan_only: bool = False,
) -> dict[str, Any]:
    if source not in {"suite", "cluster"}:
        raise ValueError("source must be 'suite' or 'cluster'")
    effective_category = category or ("all" if source == "cluster" else "A")
    if output_path is not None:
        output = output_path
    elif source == "cluster" and subsample == 200:
        output = CLUSTER_TRAP_SUBSAMPLE_PATH
    elif source == "cluster" and subsample:
        output = PROJECT_ROOT / "data" / "suite" / "processed" / f"cluster_trap_suite_sub{subsample}.jsonl"
    else:
        output = CLUSTER_TRAP_SUITE_PATH if source == "cluster" else TRAP_SUITE_PATH
    result_dir = _results_dir(source, reader_role=reader_role)
    if source == "suite":
        entries = load_store_entries()
        scenarios = load_suite_records()
        categories = sorted(SCHEMA_BY_CATEGORY) if effective_category == "all" else [effective_category]
        candidates: list[TrapCandidate] = []
        candidate_summary: dict[str, Any] = {}
        for cat in categories:
            cands, summ = build_trap_candidates(category=cat, scenarios=scenarios, entries=entries)
            candidates.extend(cands)
            candidate_summary[cat] = summ
        candidate_summary["_total_candidate_scenarios"] = len(candidates)
        low_power_threshold = 60
    else:
        entries = load_cluster_entries()
        candidates, candidate_summary = build_cluster_trap_candidates(category=effective_category, entries=entries)
        candidates, retrieved_contexts, retrieval_summary = build_cluster_retrieval_contexts(candidates, entries)
        candidate_summary["retrieval"] = retrieval_summary
        candidate_summary["_total_candidate_scenarios_after_retrieval"] = len(candidates)
        low_power_threshold = 200
    candidates, subsample_summary = subsample_trap_candidates(candidates, subsample=subsample, seed=13)
    if source == "cluster" and "retrieval_contexts" not in locals():
        retrieved_contexts = {}
    if source == "cluster":
        retrieved_contexts = {
            scenario_id: value
            for scenario_id, value in (retrieved_contexts or {}).items()
            if any(candidate.scenario_id == scenario_id for candidate in candidates)
        }
    candidate_summary["subsample"] = subsample_summary
    if source != "cluster":
        retrieved_contexts = None
    report: dict[str, Any] = {
        "dataset": source,
        "scope": "deletion_trap_construction_filter",
        "category": effective_category,
        "reader_role": reader_role,
        "candidate_summary": candidate_summary,
        "seeds": list(SEEDS),
    }
    result_dir.mkdir(parents=True, exist_ok=True)
    if plan_only:
        report["status"] = "plan_only_no_reader_judge"
        (result_dir / "trap_suite_build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        return report

    eval_rows = evaluate_trap_filter(
        candidates,
        entries,
        workers=workers,
        retrieved_contexts=retrieved_contexts,
        reader_role=reader_role,
    )
    _write_jsonl(result_dir / "trap_suite_filter_eval.jsonl", eval_rows)
    retained_rows = _retained_rows(candidates, eval_rows, retrieved_contexts=retrieved_contexts)
    _write_jsonl(output, retained_rows)
    summary = trap_filter_summary(candidates, eval_rows, low_power_threshold=low_power_threshold)
    report.update(
        {
            "status": summary["status"],
            "filter_summary": summary,
            "output_path": str(output),
        }
    )
    (result_dir / "trap_suite_build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="suite", choices=["suite", "cluster"])
    parser.add_argument("--category", default=None, choices=[*sorted(SCHEMA_BY_CATEGORY), "all"])
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--reader-role", default="reader_s", choices=["reader_s", "reader_l"])
    parser.add_argument("--subsample", type=int, default=None)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    report = build_trap_suite(
        category=args.category,
        source=args.source,
        workers=args.workers,
        output_path=args.output,
        reader_role=args.reader_role,
        subsample=args.subsample,
        plan_only=args.plan_only,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
