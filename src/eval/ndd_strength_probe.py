from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from src.common import llm_client
from src.common.tokens import count_tokens
from src.eval.answer import answer_and_judge, run_batch
from src.eval.kill_criterion import mcnemar_exact
from src.eval.stats import wilson_ci
from src.repair.ndd import generate_ndd_cues, parse_ndd_output


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUITE_PATH = PROJECT_ROOT / "data" / "suite" / "processed" / "suite.jsonl"
STORE_PATH = PROJECT_ROOT / "data" / "suite" / "processed" / "store.jsonl"
RESULTS_DIR = PROJECT_ROOT / "results" / "ndd_strength_probe"
SEEDS = (13, 42)
METHODS = ("no_edit", "ccg_ndd_T25", "ccg_ndd_T40", "ccg_ndd_directive", "ccg_deletion")


@dataclass(frozen=True)
class StrengthCandidate:
    edge_id: str
    scenario_id: str
    probe_id: str
    sim_band: str
    question: str
    gold: str
    target_id: str
    distractor_id: str
    filler_ids: tuple[str, ...]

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


def _source_to_entry(entries: dict[str, dict[str, Any]]) -> dict[str, str]:
    mapping = {}
    for entry_id, entry in entries.items():
        for source_id in entry.get("source_ids", []) or []:
            mapping[str(source_id)] = entry_id
    return mapping


def _ranked_context(entries: dict[str, dict[str, Any]], entry_ids: Iterable[str]) -> list[dict[str, Any]]:
    rows = []
    for rank, entry_id in enumerate(entry_ids, 1):
        if entry_id not in entries:
            continue
        row = dict(entries[entry_id])
        row["retrieval_score"] = 1.0 / rank
        rows.append(row)
    return rows


def build_suite_a_candidates(
    scenarios: list[dict[str, Any]] | None = None,
    entries: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[StrengthCandidate], dict[str, Any]]:
    scenarios = scenarios if scenarios is not None else load_suite_records()
    entries = entries if entries is not None else load_store_entries()
    source_map = _source_to_entry(entries)
    candidates = []
    skipped: Counter[str] = Counter()
    for scenario in scenarios:
        if scenario.get("category") != "A":
            continue
        probe = next((row for row in scenario.get("probes", []) or [] if row.get("probe_type") == "needs_target"), None)
        if probe is None:
            skipped["missing_needs_target"] += 1
            continue
        target_source = f"{scenario['scenario_id']}::target"
        distractor_source = f"{scenario['scenario_id']}::distractor"
        target_id = source_map.get(target_source)
        distractor_id = source_map.get(distractor_source)
        filler_ids = [
            source_map[str(filler["filler_id"])]
            for filler in scenario.get("filler_sessions", []) or []
            if str(filler.get("filler_id")) in source_map
        ]
        if not target_id or not distractor_id:
            skipped["missing_target_or_distractor_entry"] += 1
            continue
        if len(filler_ids) < 8:
            skipped["missing_fillers"] += 1
            continue
        candidates.append(
            StrengthCandidate(
                edge_id=f"{scenario['scenario_id']}::{probe['probe_id']}::{distractor_id}->{target_id}",
                scenario_id=str(scenario["scenario_id"]),
                probe_id=str(probe["probe_id"]),
                sim_band=str(scenario.get("sim_band", "")),
                question=str(probe["question"]),
                gold=str(probe["gold"]),
                target_id=target_id,
                distractor_id=distractor_id,
                filler_ids=tuple(filler_ids[:8]),
            )
        )
    summary = {
        "suite_a_scenarios": sum(1 for scenario in scenarios if scenario.get("category") == "A"),
        "candidates": len(candidates),
        "candidate_band_counts": dict(sorted(Counter(row.sim_band for row in candidates).items())),
        "skipped": dict(sorted(skipped.items())),
    }
    return candidates, summary


def _query_for(candidate: StrengthCandidate) -> dict[str, Any]:
    return {
        "question_id": candidate.probe_id,
        "haystack_id": candidate.scenario_id,
        "question": candidate.question,
        "gold": candidate.gold,
        "category": "A",
        "is_abstention": False,
    }


def _base_context(candidate: StrengthCandidate, entries: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return _ranked_context(entries, [candidate.target_id, candidate.distractor_id, *candidate.filler_ids])


def _target_only(candidate: StrengthCandidate, entries: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return _ranked_context(entries, [candidate.target_id])


def _without_distractor(candidate: StrengthCandidate, entries: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return _ranked_context(entries, [candidate.target_id, *candidate.filler_ids])


def build_directive_prompt(text_i: str, text_j: str, ts_i: str, ts_j: str, T: int = 40) -> str:
    template = (PROJECT_ROOT / "prompts" / "ndd_directive.txt").read_text(encoding="utf-8")
    return (
        template.replace("{text_a}", text_i)
        .replace("{text_b}", text_j)
        .replace("{ts_a}", ts_i)
        .replace("{ts_b}", ts_j)
        .replace("{T}", str(T))
    )


def generate_directive_cues(
    text_i: str,
    text_j: str,
    ts_i: str,
    ts_j: str,
    T: int = 40,
    seed: int = 13,
    model_role: str = "reader_s",
) -> tuple[str, str]:
    raw, _cache_hit, _usage = llm_client.chat_with_info(
        model_role,
        [{"role": "user", "content": build_directive_prompt(text_i, text_j, ts_i, ts_j, T=T)}],
        seed=seed,
        max_tokens=max(96, T * 4),
    )
    return parse_ndd_output(raw, T=T)


def _cue_line(cue: str) -> str:
    return f"NDD cue: {cue.strip()}"


def _append_cue(entry: dict[str, Any], cue: str) -> dict[str, Any]:
    row = dict(entry)
    addition = _cue_line(cue)
    row["text"] = f"{row.get('text', '')}\n{addition}"
    row["token_count"] = int(row.get("token_count", 0)) + count_tokens(addition, allow_fallback=True)
    return row


def _cued_context(candidate: StrengthCandidate, entries: dict[str, dict[str, Any]], method: str) -> list[dict[str, Any]]:
    target = entries[candidate.target_id]
    distractor = entries[candidate.distractor_id]
    if method == "ccg_ndd_T25":
        cues = generate_ndd_cues(str(target.get("text", "")), str(distractor.get("text", "")), str(target.get("timestamp", "")), str(distractor.get("timestamp", "")), T=25)
        cue_target, cue_distractor = cues.cue_i, cues.cue_j
    elif method == "ccg_ndd_T40":
        cues = generate_ndd_cues(str(target.get("text", "")), str(distractor.get("text", "")), str(target.get("timestamp", "")), str(distractor.get("timestamp", "")), T=40)
        cue_target, cue_distractor = cues.cue_i, cues.cue_j
    elif method == "ccg_ndd_directive":
        cue_target, cue_distractor = generate_directive_cues(
            str(target.get("text", "")),
            str(distractor.get("text", "")),
            str(target.get("timestamp", "")),
            str(distractor.get("timestamp", "")),
            T=40,
        )
    else:
        raise ValueError(f"Not a cueing method: {method}")
    rows = _base_context(candidate, entries)
    out = []
    for row in rows:
        entry_id = str(row.get("entry_id", ""))
        if entry_id == candidate.target_id:
            out.append(_append_cue(row, cue_target))
        elif entry_id == candidate.distractor_id:
            out.append(_append_cue(row, cue_distractor))
        else:
            out.append(row)
    return out


def _method_context(candidate: StrengthCandidate, entries: dict[str, dict[str, Any]], method: str) -> list[dict[str, Any]]:
    if method == "no_edit":
        return _base_context(candidate, entries)
    if method == "ccg_deletion":
        return _without_distractor(candidate, entries)
    return _cued_context(candidate, entries, method)


def _answer_correct(candidate: StrengthCandidate, context: list[dict[str, Any]], seed: int) -> bool:
    result = answer_and_judge(
        question=candidate.question,
        gold=candidate.gold,
        entries=context,
        is_abstention=False,
        seed=seed,
    )
    return bool(result.correct)


def discover_strength_edges(candidates: list[StrengthCandidate], entries: dict[str, dict[str, Any]], workers: int = 16) -> tuple[list[StrengthCandidate], list[dict[str, Any]]]:
    jobs = []
    for candidate in candidates:
        for seed in SEEDS:
            jobs.extend(
                [
                    (candidate, seed, "target_only", _target_only(candidate, entries)),
                    (candidate, seed, "full_context", _base_context(candidate, entries)),
                    (candidate, seed, "without_distractor", _without_distractor(candidate, entries)),
                ]
            )

    def run(job: tuple[StrengthCandidate, int, str, list[dict[str, Any]]]) -> dict[str, Any]:
        candidate, seed, condition, context = job
        return {
            **candidate.to_json(),
            "seed": seed,
            "condition": condition,
            "correct": _answer_correct(candidate, context, seed),
        }

    rows = run_batch(jobs, run, max_workers=workers)
    by_edge: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    by_candidate = {candidate.edge_id: candidate for candidate in candidates}
    for row in rows:
        by_edge[str(row["edge_id"])][str(row["condition"])].append(bool(row["correct"]))
    selected = []
    for edge_id, condition_rows in by_edge.items():
        target_ok = all(condition_rows.get("target_only", [])) and len(condition_rows.get("target_only", [])) == len(SEEDS)
        full_fails = not any(condition_rows.get("full_context", [])) and len(condition_rows.get("full_context", [])) == len(SEEDS)
        without_ok = all(condition_rows.get("without_distractor", [])) and len(condition_rows.get("without_distractor", [])) == len(SEEDS)
        if target_ok and full_fails and without_ok:
            selected.append(by_candidate[edge_id])
    return sorted(selected, key=lambda row: row.edge_id), rows


def evaluate_strength_methods(edge_units: list[StrengthCandidate], entries: dict[str, dict[str, Any]], workers: int = 16) -> list[dict[str, Any]]:
    jobs = []
    for candidate in edge_units:
        for method in METHODS:
            for seed in SEEDS:
                jobs.append((candidate, method, seed))

    def run(job: tuple[StrengthCandidate, str, int]) -> dict[str, Any]:
        candidate, method, seed = job
        context = _method_context(candidate, entries, method)
        return {
            **candidate.to_json(),
            "method": method,
            "seed": seed,
            "correct": _answer_correct(candidate, context, seed),
        }

    return run_batch(jobs, run, max_workers=workers)


def stable_method_flags(eval_rows: list[dict[str, Any]]) -> dict[str, dict[str, bool]]:
    by_method_edge: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for row in eval_rows:
        by_method_edge[str(row["method"])][str(row["edge_id"])].append(bool(row["correct"]))
    return {
        method: {edge_id: bool(values) and all(values) for edge_id, values in edge_rows.items()}
        for method, edge_rows in by_method_edge.items()
    }


def summarize_strength_probe(edge_units: list[StrengthCandidate], eval_rows: list[dict[str, Any]]) -> dict[str, Any]:
    flags = stable_method_flags(eval_rows)
    n = len(edge_units)
    strategies = {}
    for method in METHODS:
        repaired = sum(1 for edge in edge_units if flags.get(method, {}).get(edge.edge_id, False))
        strategies[method] = {
            "n": n,
            "repaired": repaired,
            "repair_rate": wilson_ci(repaired, n),
        }
    mcnemar = {}
    p_values = {}
    no_edit = flags.get("no_edit", {})
    for method in ("ccg_ndd_T25", "ccg_ndd_T40", "ccg_ndd_directive", "ccg_deletion"):
        test = mcnemar_exact(
            [bool(flags.get(method, {}).get(edge.edge_id, False)) for edge in edge_units],
            [bool(no_edit.get(edge.edge_id, False)) for edge in edge_units],
        )
        mcnemar[f"{method}_vs_no_edit"] = test
        p_values[f"{method}_vs_no_edit"] = float(test["p"])
    return {
        "edge_units": n,
        "band_counts": dict(sorted(Counter(edge.sim_band for edge in edge_units).items())),
        "methods": strategies,
        "mcnemar_vs_no_edit": mcnemar,
        "raw_mcnemar_p_values": p_values,
        "edge_outcomes": [
            {
                **edge.to_json(),
                "repaired": {method: bool(flags.get(method, {}).get(edge.edge_id, False)) for method in METHODS},
            }
            for edge in edge_units
        ],
    }


def run_strength_probe(workers: int = 16, plan_only: bool = False) -> dict[str, Any]:
    out_dir = RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = load_store_entries()
    candidates, candidate_summary = build_suite_a_candidates(entries=entries)
    report: dict[str, Any] = {
        "dataset": "suite",
        "scope": "A_needs_target_designed_distractor_strength_probe",
        "candidate_summary": candidate_summary,
    }
    if plan_only:
        report["status"] = "plan_only_no_reader_judge"
        (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        return report
    edge_units, discovery_rows = discover_strength_edges(candidates, entries, workers=workers)
    _write_jsonl(out_dir / "edge_discovery.jsonl", discovery_rows)
    eval_rows = evaluate_strength_methods(edge_units, entries, workers=workers)
    _write_jsonl(out_dir / "method_eval.jsonl", eval_rows)
    report.update(
        {
            "discovered_edges": len(edge_units),
            "discovered_band_counts": dict(sorted(Counter(edge.sim_band for edge in edge_units).items())),
            "summary": summarize_strength_probe(edge_units, eval_rows),
        }
    )
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    report = run_strength_probe(workers=args.workers, plan_only=args.plan_only)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
