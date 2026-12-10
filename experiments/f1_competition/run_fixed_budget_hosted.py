#!/usr/bin/env python3
"""Fixed-budget control, version 2: replacement reader + competitor-type arm.

Reruns the frozen 384-block fixed-budget manifest with the versioned
replacement reader (gemini-2.5-flash) over the original five semantic-count
conditions and one additional condition:

  noncompeting_8  All eight candidate slots hold *real* records drawn from a
                  different evaluation set's frozen context cache, matched to
                  the slot's whitespace-token budget and truncated to it, with
                  a lexical certification that the donor shares no contentful
                  token with the question or gold answer.  Slot count, per-slot
                  token budget, evidence positions, timestamps, prompts, and
                  permutations are identical to the competing condition.

The contrast competing_8 vs noncompeting_8 isolates the competitor-specific
increment beyond an equal budget of unrelated real text.  Rendering for the
five original conditions is verified token-exactly against the stored
flash-lite run (context_text_sha256 in results/experiments/fixed_budget_controls)
before any model call.

Donor selection is deterministic: donors are ordered by (dataset, entry_id);
the pick for a slot starts at CRC32(trial_block_id | slot entry_id) modulo the
pool size and advances until the certification passes.  No model output enters
donor choice.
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
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_prep import freeze_evidence_chain as freeze
from experiments import hosted_core as core
from experiments.f1_competition import run_fixed_budget_controls as base

VERSION = "fixed-budget-flash-v2"
DEFAULT_OUT = ROOT / "results/experiments/fixed_budget_flash_v2"
BASELINE_PER_BLOCK = ROOT / "results/experiments/fixed_budget_controls/per_block.jsonl"
CONDITIONS = ("0", "1", "2", "4", "8", "noncompeting_8")
STOPWORDS = {
    "the", "and", "that", "with", "this", "have", "from", "they", "their", "them",
    "what", "which", "when", "where", "your", "yours", "about", "into", "been",
    "were", "will", "would", "could", "should", "than", "then", "there", "here",
    "does", "just", "like", "some", "more", "most", "much", "many", "very",
}


def content_tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-zA-Z]{4,}", text.lower())
        if token not in STOPWORDS
    }


def load_donor_pools() -> dict[str, list[dict[str, Any]]]:
    """For each dataset, records from the *other* two datasets' frozen caches."""
    per_dataset: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for spec in freeze.DATASET_SPECS:
        for cached in freeze.read_jsonl(spec["context"]):
            for row in cached.get("entries", []):
                per_dataset[spec["dataset"]][core.entry_id(row)] = row
    pools: dict[str, list[dict[str, Any]]] = {}
    names = list(per_dataset)
    for dataset in names:
        donors = []
        for other in names:
            if other == dataset:
                continue
            for eid in sorted(per_dataset[other]):
                row = per_dataset[other][eid]
                donors.append({"donor_dataset": other, "entry_id": eid, "text": str(row.get("text", ""))})
        pools[dataset] = donors
    return pools


def pick_donor(
    pools: dict[str, list[dict[str, Any]]],
    block: dict[str, Any],
    descriptor: dict[str, Any],
    question: str,
    gold: str,
) -> dict[str, Any]:
    words = max(1, int(descriptor["word_count"]))
    pool = pools[block["dataset"]]
    banned = content_tokens(question) | content_tokens(gold)
    start = zlib.crc32(f"{block['trial_block_id']}|{descriptor['entry_id']}".encode("utf-8")) % len(pool)
    for offset in range(len(pool)):
        donor = pool[(start + offset) % len(pool)]
        tokens = str(donor["text"]).split()
        if len(tokens) < words:
            continue
        truncated = " ".join(tokens[:words])
        if content_tokens(truncated) & banned:
            continue
        return {
            "text": truncated,
            "donor_dataset": donor["donor_dataset"],
            "donor_entry_id": donor["entry_id"],
            "donor_offset": offset,
        }
    raise RuntimeError(f"no certified donor for {block['trial_block_id']} slot {descriptor['entry_id']}")


def build_noncompeting(
    block: dict[str, Any],
    records: dict[tuple[str, str], dict[str, Any]],
    pools: dict[str, list[dict[str, Any]]],
    question: str,
    gold: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    entries = []
    donor_log = []
    for descriptor in block["slot_plan"]:
        row = base.exact_record(records, block["dataset"], descriptor)
        if descriptor["slot_type"] == "candidate":
            donor = pick_donor(pools, block, descriptor, question, gold)
            row["text"] = donor["text"]
            row["noncompeting_donor"] = True
            donor_log.append({"slot_entry_id": descriptor["entry_id"], **{k: v for k, v in donor.items() if k != "text"}})
        entries.append(row)
    return entries, donor_log


def build_entries(
    name: str,
    block: dict[str, Any],
    records: dict[tuple[str, str], dict[str, Any]],
    pools: dict[str, list[dict[str, Any]]],
    question: str,
    gold: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    if name == "noncompeting_8":
        return build_noncompeting(block, records, pools, question, gold)
    return base.build_condition(block, int(name), records), None


def verify_rendering(blocks, queries, records, pools) -> dict[str, Any]:
    """Check the five original conditions hash-match the stored flash-lite run."""
    stored: dict[tuple[str, str], str] = {}
    for row in freeze.read_jsonl(BASELINE_PER_BLOCK):
        for cond, value in row["conditions"].items():
            if value.get("context_text_sha256"):
                stored[(row["trial_block_id"], cond)] = value["context_text_sha256"]
    checked = matched = 0
    mismatches = []
    donor_words_ok = 0
    donor_words = 0
    for block in blocks:
        query = queries[(block["dataset"], block["qid"])]
        for cond in CONDITIONS:
            entries, _ = build_entries(cond, block, records, pools, str(query["question"]), str(query["gold"]))
            digest = core.sha256_text(base.context_text(entries))
            if cond == "noncompeting_8":
                for descriptor, row in zip(block["slot_plan"], entries):
                    if descriptor["slot_type"] == "candidate":
                        donor_words += 1
                        if len(str(row["text"]).split()) == int(descriptor["word_count"]):
                            donor_words_ok += 1
                continue
            key = (block["trial_block_id"], cond)
            if key in stored:
                checked += 1
                if stored[key] == digest:
                    matched += 1
                else:
                    mismatches.append(key)
    return {
        "hash_checked": checked,
        "hash_matched": matched,
        "mismatches": mismatches[:10],
        "noncompeting_slots": donor_words,
        "noncompeting_word_budget_exact": donor_words_ok,
    }


def protocol_hash(args: argparse.Namespace) -> str:
    return core.sha256_text(
        core.canonical_json(
            {
                "version": VERSION,
                "manifest_sha256": core.sha256_text(base.MANIFEST.read_text(encoding="utf-8")),
                "conditions": CONDITIONS,
                "reader": args.reader_model,
                "judge": args.judge_model,
                "reader_system": core.READER_SYS,
                "reader_user": core.READER_USR,
                "judge_prompt": core.JUDGE_PROMPT,
                "passes": 2,
                "neutral_token": "x",
                "donor_rule": "cross-dataset frozen-cache donor, CRC32-stable start, exact word budget, lexical certification vs question+gold",
            }
        )
    )


def execute_block(block, queries, records, pools, client, args, state_dir, proto_hash):
    query = queries[(block["dataset"], block["qid"])]
    question = str(query["question"])
    gold = str(query["gold"])
    path = state_dir / f"{core.sha256_text(block['trial_block_id'])}.json"
    state = core.load_case_state(path)
    if state is None:
        state = {
            "trial_block_id": block["trial_block_id"],
            "case_id": block["case_id"],
            "dataset": block["dataset"],
            "qid": block["qid"],
            "permutation": block["permutation"],
            "protocol_version": VERSION,
            "protocol_hash": proto_hash,
            "question": question,
            "gold": gold,
            "conditions": {},
            "status": "pending",
        }
        core.atomic_write_json(path, state)
    elif state.get("protocol_hash") != proto_hash:
        raise RuntimeError(f"resume protocol mismatch: {block['trial_block_id']}")
    for name in CONDITIONS:
        if state["conditions"].get(name, {}).get("status") == "ok":
            continue
        entries, donor_log = build_entries(name, block, records, pools, question, gold)
        passes = [base.run_pass(question, gold, entries, p, client, args) for p in (1, 2)]
        ok = all(row["status"] == "ok" for row in passes)
        state["conditions"][name] = {
            "condition": name,
            "status": "ok" if ok else "error",
            "stable_correct": all(bool(row["correct"]) for row in passes) if ok else None,
            "passes": passes,
            "context_ids": [core.entry_id(row) for row in entries],
            "context_text_sha256": core.sha256_text(base.context_text(entries)),
            "slot_word_counts": [len(str(row.get("text", "")).split()) for row in entries],
        }
        if donor_log is not None:
            state["conditions"][name]["donors"] = donor_log
        state["status"] = (
            "complete"
            if all(state["conditions"].get(c, {}).get("status") == "ok" for c in CONDITIONS)
            else "partial"
        )
        core.atomic_write_json(path, state)
    return state


def summarize(rows, args, proto_hash):
    by_cond: dict[str, list[bool]] = defaultdict(list)
    pass_rows = []
    for row in rows:
        for name, condition in row["conditions"].items():
            if condition.get("status") != "ok":
                continue
            by_cond[name].append(bool(condition["stable_correct"]))
            for value in condition["passes"]:
                pass_rows.append(
                    {
                        "case_id": row["case_id"],
                        "dataset": row["dataset"],
                        "permutation": row["permutation"],
                        "condition": name,
                        "semantic_count": None if name == "noncompeting_8" else int(name),
                        "correct": int(bool(value["correct"])),
                    }
                )
    rates = {
        name: {"n": len(values), "correct": sum(values), "rate": sum(values) / len(values)}
        for name, values in sorted(by_cond.items())
    }

    def paired(left: str, right: str):
        pairs = []
        for row in rows:
            a = row["conditions"].get(left, {})
            b = row["conditions"].get(right, {})
            if a.get("status") == "ok" and b.get("status") == "ok":
                pairs.append((bool(a["stable_correct"]), bool(b["stable_correct"])))
        return base.exact_mcnemar(pairs)

    curve_tests = {f"0_vs_{count}": paired("0", str(count)) for count in (1, 2, 4, 8)}
    curve_tests = base.add_holm_adjustment(curve_tests)
    competitor_tests = {
        "0_vs_competing_8": paired("0", "8"),
        "0_vs_noncompeting_8": paired("0", "noncompeting_8"),
        "noncompeting_8_vs_competing_8": paired("noncompeting_8", "8"),
    }
    competitor_tests = base.add_holm_adjustment(competitor_tests)

    # Cluster bootstrap for the competitor-specific increment (rate difference).
    import random

    cases = sorted({row["case_id"] for row in rows})
    per_case: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for row in rows:
        a = row["conditions"].get("noncompeting_8", {})
        b = row["conditions"].get("8", {})
        if a.get("status") == "ok" and b.get("status") == "ok":
            per_case[row["case_id"]].append((bool(a["stable_correct"]), bool(b["stable_correct"])))
    rng = random.Random(13)
    deltas = []
    for _ in range(10000):
        sample = [per_case[case] for case in (rng.choice(cases) for _ in cases) if case in per_case]
        flat = [pair for case_pairs in sample for pair in case_pairs]
        if not flat:
            continue
        deltas.append(sum(a for a, _ in flat) / len(flat) - sum(b for _, b in flat) / len(flat))
    deltas.sort()
    increment_ci = (
        [deltas[int(0.025 * len(deltas))], deltas[int(0.975 * len(deltas)) - 1]] if deltas else None
    )

    model: dict[str, Any]
    try:
        import pandas as pd
        import statsmodels.api as sm
        import statsmodels.formula.api as smf

        frame = pd.DataFrame([row for row in pass_rows if row["condition"] in ("8", "noncompeting_8")])
        frame["competing"] = (frame["condition"] == "8").astype(int)
        fit = smf.gee(
            "correct ~ competing + C(permutation) + C(dataset)",
            groups="case_id",
            data=frame,
            family=sm.families.Binomial(),
            cov_struct=sm.cov_struct.Exchangeable(),
        ).fit()
        model = {
            "formula": "correct ~ competing + C(permutation) + C(dataset) [8-record conditions only]",
            "n_observations": int(fit.nobs),
            "competing_coef": float(fit.params["competing"]),
            "competing_se": float(fit.bse["competing"]),
            "competing_p": float(fit.pvalues["competing"]),
            "competing_ci": [float(v) for v in fit.conf_int().loc["competing"]],
        }
    except Exception as exc:
        model = {"error": f"{type(exc).__name__}: {exc}"}

    curve_gee: dict[str, Any]
    try:
        import pandas as pd
        import statsmodels.api as sm
        import statsmodels.formula.api as smf

        frame = pd.DataFrame([row for row in pass_rows if row["semantic_count"] is not None])

        def fit_curve(formula: str):
            return smf.gee(
                formula,
                groups="case_id",
                data=frame,
                family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable(),
            ).fit()

        formula = "correct ~ semantic_count + C(permutation) + C(dataset) + semantic_count:C(dataset)"
        fit = fit_curve(formula)
        if not math.isfinite(float(fit.params["semantic_count"])) or not math.isfinite(
            float(fit.bse["semantic_count"])
        ):
            # near-ceiling readers separate under the interacted model; refit
            # without the interaction and say so (matches the released reports)
            fit = fit_curve("correct ~ semantic_count + C(permutation) + C(dataset)")
            formula = (
                "correct ~ semantic_count + C(permutation) + C(dataset) "
                "[no interaction: interacted fit separates at near-ceiling cells]"
            )
        curve_gee = {
            "formula": formula,
            "n_observations": int(fit.nobs),
            "semantic_count_coef": float(fit.params["semantic_count"]),
            "semantic_count_se": float(fit.bse["semantic_count"]),
            "semantic_count_p": float(fit.pvalues["semantic_count"]),
            "semantic_count_ci": [float(v) for v in fit.conf_int().loc["semantic_count"]],
        }
    except Exception as exc:
        curve_gee = {"error": f"{type(exc).__name__}: {exc}"}

    return {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "models": {"reader": args.reader_model, "judge": args.judge_model},
        "n_blocks": len(rows),
        "n_complete": sum(row.get("status") == "complete" for row in rows),
        "stable_rates": rates,
        "curve_paired_against_zero": curve_tests,
        "competitor_type_tests": competitor_tests,
        "competitor_increment_noncompeting_minus_competing": {
            "point": (rates.get("noncompeting_8", {}).get("rate", float("nan")) - rates.get("8", {}).get("rate", float("nan"))),
            "cluster_bootstrap_95": increment_ci,
        },
        "gee_competing_vs_noncompeting_pass_level": model,
        "gee_curve_pass_level": curve_gee,
        "api_key_persisted": False,
    }


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--verify-render", action="store_true", help="offline: verify condition rendering + donors, no API calls")
    value.add_argument("--summarize-only", action="store_true")
    value.add_argument("--out", type=Path, default=DEFAULT_OUT)
    value.add_argument("--workers", type=int, default=16)
    value.add_argument("--seed", type=int, default=13)
    value.add_argument("--reader-model", default="gemini-2.5-flash")
    value.add_argument("--judge-model", default="gpt-5-nano")
    value.add_argument("--judge-attempts", type=int, default=2)
    value.add_argument("--network-retries", type=int, default=6)
    value.add_argument("--timeout", type=int, default=150)
    value.add_argument("--base-url", default=core.DEFAULT_BASE_URL)
    value.add_argument("--proxy", default=os.environ.get("https_proxy") or "")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    blocks = base.load_blocks()
    queries = base.load_queries()
    records = base.load_records()
    pools = load_donor_pools()
    proto_hash = protocol_hash(args)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.verify_render:
        report = verify_rendering(blocks, queries, records, pools)
        core.atomic_write_json(args.out / "render_verification.json", report)
        print(json.dumps(report, indent=2))
        return 0 if report["hash_checked"] == report["hash_matched"] and not report["mismatches"] else 1
    state_dir = args.out / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        rows = [core.load_case_state(state_dir / f"{core.sha256_text(row['trial_block_id'])}.json") for row in blocks]
        materialized = [row for row in rows if row is not None]
        core.atomic_write_text(
            args.out / "per_block.jsonl",
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in materialized),
        )
        report = summarize(materialized, args, proto_hash)
        core.atomic_write_json(args.out / "report.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["n_complete"] == len(blocks) else 1
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required")
    client = core.ChatClient(args)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(execute_block, row, queries, records, pools, client, args, state_dir, proto_hash)
            for row in blocks
        ]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            future.result()
            if index % 20 == 0 or index == len(futures):
                core.log(f"fixed-budget-flash-v2 progress {index}/{len(futures)}")
    rows = [core.load_case_state(state_dir / f"{core.sha256_text(row['trial_block_id'])}.json") for row in blocks]
    materialized = [row for row in rows if row is not None]
    core.atomic_write_text(
        args.out / "per_block.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in materialized),
    )
    report = summarize(materialized, args, proto_hash)
    core.atomic_write_json(args.out / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["n_complete"] == len(blocks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
