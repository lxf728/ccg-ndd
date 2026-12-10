from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.common.tokens import count_tokens
from src.repair.apply_edits import apply_edits_to_entries, load_store_entries, write_edits, write_store
from src.repair.edit_selectors import (
    assert_selected_from_pool,
    build_shared_pool,
    load_entries,
    select_pairs,
)
from src.repair.ndd import generate_ndd_cues


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "repair"
STRATEGIES = ("ccg", "sim_cos", "sim_qd")


def _simple_yaml(path: Path) -> dict[str, Any]:
    values: dict[str, Any] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip()
        try:
            if "." in value:
                values[key.strip()] = float(value)
            else:
                values[key.strip()] = int(value)
        except ValueError:
            values[key.strip()] = value
    return values


def _budget_config() -> dict[str, Any]:
    cfg = _simple_yaml(PROJECT_ROOT / "configs" / "budget" / "default.yaml")
    return {
        "B_store_delta": float(cfg.get("B_store_delta", 0.02)),
        "B_ctx_multiplier": float(cfg.get("B_ctx_multiplier", 1.05)),
        "cue_T": int(cfg.get("cue_T", 25)),
    }


def _entry_lookup(entries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(entry["entry_id"]): entry for entry in entries}


def _edit_token_cost(cue_left: str, cue_right: str) -> int:
    return count_tokens(f"NDD cue: {cue_left}\nNDD cue: {cue_right}", allow_fallback=True)


def _edit_question_ids(edits: list[dict[str, Any]]) -> list[str]:
    qids: set[str] = set()
    for edit in edits:
        qids.update(str(qid) for qid in edit.get("evidence_question_ids", []) or [])
    return sorted(qids)


def _edit_type_composition(edits: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for edit in edits:
        for key in ("left_type", "right_type"):
            label = str(edit.get(key, "unknown"))
            counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


def _materialize_strategy_edits(
    selected: list[Any],
    entries_by_id: dict[str, dict[str, Any]],
    budget_tokens: int,
    cue_T: int,
    seed: int,
    plan_only: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    edits: list[dict[str, Any]] = []
    cue_tokens = 0
    for pair in selected:
        left = entries_by_id[pair.left_id]
        right = entries_by_id[pair.right_id]
        if plan_only:
            cue_left = f"Differentiate this memory from {pair.right_id}."
            cue_right = f"Differentiate this memory from {pair.left_id}."
            raw_output = ""
            cache_hit = False
        else:
            cues = generate_ndd_cues(
                text_i=str(left.get("text", "")),
                text_j=str(right.get("text", "")),
                ts_i=str(left.get("timestamp", "")),
                ts_j=str(right.get("timestamp", "")),
                T=cue_T,
                seed=seed,
            )
            cue_left = cues.cue_i
            cue_right = cues.cue_j
            raw_output = cues.raw_output
            cache_hit = cues.cache_hit
        cost = _edit_token_cost(cue_left, cue_right)
        if cue_tokens + cost > budget_tokens:
            break
        cue_tokens += cost
        edits.append(
            {
                "pair_id": pair.pair_id,
                "left_id": pair.left_id,
                "right_id": pair.right_id,
                "left_type": pair.left_type,
                "right_type": pair.right_type,
                "hc_weight": pair.hc_weight,
                "sim_cosine": pair.sim_cosine,
                "qd_rank_score": pair.qd_rank_score,
                "question_ids": sorted(pair.question_ids),
                "evidence_question_ids": sorted(pair.evidence_question_ids),
                "cue_left": cue_left,
                "cue_right": cue_right,
                "cue_tokens": cost,
                "raw_ndd_output": raw_output,
                "ndd_cache_hit": cache_hit,
            }
        )
    return edits, {"edit_pairs": len(edits), "cue_tokens": cue_tokens, "budget_tokens": budget_tokens}


def build_edits(
    dataset: str,
    max_pairs: int | None = None,
    seed: int = 13,
    plan_only: bool = False,
) -> dict[str, Any]:
    out_dir = RESULTS_DIR / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    original_entries = load_store_entries(dataset)
    entries_by_id = _entry_lookup(original_entries)
    pool, pool_summary = build_shared_pool(dataset, entries=load_entries(dataset))
    budget = _budget_config()
    total_store_tokens = sum(int(entry.get("token_count", 0)) for entry in original_entries)
    budget_tokens = int(total_store_tokens * float(budget["B_store_delta"]))
    cue_T = int(budget["cue_T"])

    write_store(out_dir / "no_edit_store.jsonl", original_entries)
    summary: dict[str, Any] = {
        "dataset": dataset,
        "plan_only": plan_only,
        "pool": pool_summary,
        "budget": {
            **budget,
            "total_store_tokens": total_store_tokens,
            "store_budget_tokens": budget_tokens,
        },
        "shared_pool_assertions": {
            "sim_pool_equals_ccg_pool": True,
            "ccg_selected_subset_shared_pool": True,
        },
        "strategies": {
            "no_edit": {
                "store_path": str(out_dir / "no_edit_store.jsonl"),
                "edit_pairs": 0,
                "cue_tokens": 0,
                "budget_tokens": budget_tokens,
            }
        },
    }

    for strategy in STRATEGIES:
        selected = select_pairs(pool, strategy=strategy, budget_tokens=budget_tokens, cue_T=cue_T, max_pairs=max_pairs)
        assert_selected_from_pool(selected, pool)
        edits, edit_summary = _materialize_strategy_edits(
            selected,
            entries_by_id,
            budget_tokens=budget_tokens,
            cue_T=cue_T,
            seed=seed,
            plan_only=plan_only,
        )
        edited_entries, apply_summary = apply_edits_to_entries(original_entries, edits)
        edit_path = out_dir / f"{strategy}_edits.jsonl"
        store_path = out_dir / f"{strategy}_store.jsonl"
        qid_path = out_dir / f"{strategy}_audit_question_ids.json"
        write_edits(edit_path, edits)
        write_store(store_path, edited_entries)
        qid_path.write_text(json.dumps(_edit_question_ids(edits), indent=2, sort_keys=True), encoding="utf-8")
        summary["strategies"][strategy] = {
            **edit_summary,
            **apply_summary,
            "edit_path": str(edit_path),
            "store_path": str(store_path),
            "audit_question_ids_path": str(qid_path),
            "selected_pairs_considered": len(selected),
            "entry_type_composition": _edit_type_composition(edits),
        }
        if edit_summary["cue_tokens"] > budget_tokens:
            raise AssertionError(f"{strategy} cue tokens exceed budget: {edit_summary['cue_tokens']} > {budget_tokens}")

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["locomo", "suite"], required=True)
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--plan-only", action="store_true", help="select pairs and write deterministic placeholder cues without LLM calls")
    args = parser.parse_args()
    report = build_edits(args.dataset, max_pairs=args.max_pairs, seed=args.seed, plan_only=args.plan_only)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
