#!/usr/bin/env python3
"""Retrieval-breadth contrast with the versioned replacement reader.

Runs the stable-confusion audit at multiple retrieval breadths on the frozen
prospective contexts (876 failure-unselected test-split queries, one frozen
top-50 ranked list per query), with the same reader (gemini-2.5-flash), judge
(gpt-5-nano), prompts, and two-pass stability rule as the prevalence
calibration, prospective intervention test, and preservation extension.  This
places the breadth association, the prevalence estimate, and the intervention
comparison on one reader and one frozen cohort.

Per (query, K) and pass:
  retrieval gate   deterministic: every benchmark evidence record inside the
                   top-K prefix of the frozen ranked list (no calls otherwise)
  capability       evidence-only read+judge must be correct
  full context     top-K read+judge; if wrong, a composition-recovery
                   confirmation (evidence-only rerender, a fresh draw of the
                   same rendered context) must be correct for the pass to
                   count as confusion -- the multi-source path of the original
                   audit with the singleton search omitted
Final over two passes: capability_failure if either isolation pass fails;
confusion only if both passes are confused; else no_failure.

The original flash-lite audit on the audit splits is unchanged and reported
as the discovery audit; this run is the primary-reader trend.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core

VERSION = "flash-ktrend-v1"
CONTEXTS = ROOT / "results/experiments/prospective_contexts/contexts.jsonl"
DEFAULT_OUT = ROOT / "results/experiments/flash_ktrend"
DEFAULT_K = (5, 50)


def load_contexts() -> tuple[list[dict[str, Any]], str]:
    digest = core.sha256_text(CONTEXTS.read_text(encoding="utf-8"))
    rows = core.read_jsonl(CONTEXTS)
    if len(rows) != 876:
        raise RuntimeError(f"expected 876 frozen contexts, got {len(rows)}")
    return rows, digest


def protocol_hash(args: argparse.Namespace, contexts_sha256: str) -> str:
    return core.sha256_text(
        core.canonical_json(
            {
                "version": VERSION,
                "contexts_sha256": contexts_sha256,
                "k_values": sorted(args.k_values),
                "reader": args.reader_model,
                "judge": args.judge_model,
                "reader_system": core.READER_SYS,
                "reader_user": core.READER_USR,
                "judge_prompt": core.JUDGE_PROMPT,
                "passes": 2,
                "confusion_confirmation": "evidence-only rerender must recover within the failing pass",
            }
        )
    )


def one_pass(
    row: dict[str, Any],
    top: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    pass_index: int,
    client: core.ChatClient,
    args: argparse.Namespace,
) -> dict[str, Any]:
    question = str(row["question"])
    gold = str(row["gold"])
    iso = core.run_reader_judge_pass(question, gold, evidence, client, args, pass_index)
    if iso.get("status") != "ok":
        return {"label": "error", "stage": "iso", "iso": iso}
    if not iso["correct"]:
        return {"label": "capability_failure", "iso": iso}
    full = core.run_reader_judge_pass(question, gold, top, client, args, pass_index)
    if full.get("status") != "ok":
        return {"label": "error", "stage": "full", "iso": iso, "full": full}
    if full["correct"]:
        return {"label": "no_failure", "iso": iso, "full": full}
    recovery = core.run_reader_judge_pass(question, gold, evidence, client, args, pass_index)
    if recovery.get("status") != "ok":
        return {"label": "error", "stage": "recovery", "iso": iso, "full": full, "recovery": recovery}
    if recovery["correct"]:
        return {"label": "confusion", "iso": iso, "full": full, "recovery": recovery}
    return {"label": "other_failure", "iso": iso, "full": full, "recovery": recovery}


def combine(a: str, b: str) -> str:
    if a == "error" or b == "error":
        return "error"
    if a == "capability_failure" or b == "capability_failure":
        return "capability_failure"
    if a == "confusion" and b == "confusion":
        return "confusion"
    return "no_failure"


def execute_row(row, client, args, state_dir, proto_hash):
    qid = str(row["qid"])
    case_key = f"{row['dataset']}|{qid}"
    path = state_dir / f"{core.sha256_text(case_key)}.json"
    state = core.load_case_state(path)
    if state is None:
        state = {
            "case_id": case_key,
            "dataset": row["dataset"],
            "qid": qid,
            "category": str(row.get("category", "")),
            "protocol_version": VERSION,
            "protocol_hash": proto_hash,
            "cells": {},
            "status": "pending",
        }
        core.atomic_write_json(path, state)
    elif state.get("protocol_hash") != proto_hash:
        raise RuntimeError(f"resume protocol mismatch: {case_key}")
    context = row["context"]
    context_ids = [core.entry_id(entry) for entry in context]
    evidence_ids = [str(value) for value in row["evidence_ids"]]
    for k in sorted(args.k_values):
        name = str(k)
        if state["cells"].get(name, {}).get("status") == "ok":
            continue
        top = context[:k]
        top_ids = set(context_ids[:k])
        cell: dict[str, Any] = {"K": k, "status": "ok"}
        if not evidence_ids or not set(evidence_ids) <= top_ids:
            cell["final"] = "retrieval_failure"
        else:
            evidence = [entry for entry in top if core.entry_id(entry) in set(evidence_ids)]
            passes = [one_pass(row, top, evidence, index, client, args) for index in (1, 2)]
            labels = [item["label"] for item in passes]
            final = combine(*labels)
            cell.update(
                {
                    "final": final,
                    "pass_labels": labels,
                    "passes": passes,
                    "n_evidence": len(evidence),
                    "evidence_positions_displayed": [
                        index
                        for index, entry in enumerate(core.display_entries(top), 1)
                        if core.entry_id(entry) in set(evidence_ids)
                    ],
                }
            )
            if final == "error":
                cell["status"] = "error"
        state["cells"][name] = cell
        state["status"] = (
            "complete"
            if all(state["cells"].get(str(k2), {}).get("status") == "ok" for k2 in sorted(args.k_values))
            else "partial"
        )
        core.atomic_write_json(path, state)
    return state


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    z = 1.959963984540054
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [center - half, center + half]


def exact_mcnemar(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    n10 = sum(a and not b for a, b in pairs)
    n01 = sum((not a) and b for a, b in pairs)
    n = n10 + n01
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(n10, n01) + 1)) / (2**n))
    return {"n_pairs": len(pairs), "n10": n10, "n01": n01, "p_exact": p}


def summarize(rows, args, proto_hash, contexts_sha256):
    k_values = sorted(args.k_values)
    datasets = sorted({row["dataset"] for row in rows})
    per_dataset: dict[str, Any] = {}
    for dataset in datasets + ["all"]:
        subset = [row for row in rows if dataset == "all" or row["dataset"] == dataset]
        cells = {}
        for k in k_values:
            finals = [row["cells"].get(str(k), {}).get("final") for row in subset]
            capable = [final for final in finals if final in ("confusion", "no_failure", "other_failure")]
            confused = sum(final == "confusion" for final in capable)
            cells[str(k)] = {
                "rows": len(subset),
                "retrieval_failure": sum(final == "retrieval_failure" for final in finals),
                "capability_failure": sum(final == "capability_failure" for final in finals),
                "other_failure": sum(final == "other_failure" for final in capable),
                "capability_ok": len(capable),
                "confused": confused,
                "rate": confused / len(capable) if capable else None,
                "wilson95": wilson(confused, len(capable)) if capable else None,
            }
        pairs = []
        for row in subset:
            lo = row["cells"].get(str(k_values[0]), {})
            hi = row["cells"].get(str(k_values[-1]), {})
            if lo.get("final") in ("confusion", "no_failure", "other_failure") and hi.get("final") in (
                "confusion",
                "no_failure",
                "other_failure",
            ):
                pairs.append((lo["final"] == "confusion", hi["final"] == "confusion"))
        contrast = exact_mcnemar([(b, a) for a, b in pairs])  # n10 = confused at high-K only
        per_dataset[dataset] = {"cells": cells, f"paired_K{k_values[0]}_vs_K{k_values[-1]}": contrast}

    gee: dict[str, Any]
    try:
        import numpy as np
        import pandas as pd
        import statsmodels.api as sm
        import statsmodels.formula.api as smf

        records = []
        for row in rows:
            for k in k_values:
                cell = row["cells"].get(str(k), {})
                if cell.get("final") in ("confusion", "no_failure", "other_failure"):
                    records.append(
                        {
                            "case_id": row["case_id"],
                            "dataset": row["dataset"],
                            "confused": int(cell["final"] == "confusion"),
                            "logk": (math.log(k) - math.log(k_values[0])) / (math.log(k_values[-1]) - math.log(k_values[0])),
                        }
                    )
        frame = pd.DataFrame(records)
        fit = smf.gee(
            "confused ~ logk + C(dataset)",
            groups="case_id",
            data=frame,
            family=sm.families.Binomial(),
            cov_struct=sm.cov_struct.Exchangeable(),
        ).fit()
        ci = fit.conf_int().loc["logk"]
        gee = {
            "formula": "confused ~ logk + C(dataset), logk scaled so OR compares highest vs lowest K",
            "n_observations": int(fit.nobs),
            "n_queries": int(frame["case_id"].nunique()),
            "or_highK_vs_lowK": float(np.exp(fit.params["logk"])),
            "or_ci": [float(np.exp(ci[0])), float(np.exp(ci[1]))],
            "p": float(fit.pvalues["logk"]),
        }
    except Exception as exc:
        gee = {"error": f"{type(exc).__name__}: {exc}"}

    return {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "contexts_sha256": contexts_sha256,
        "models": {"reader": args.reader_model, "judge": args.judge_model},
        "k_values": k_values,
        "n_rows": len(rows),
        "n_complete": sum(row.get("status") == "complete" for row in rows),
        "per_dataset": per_dataset,
        "gee_pooled": gee,
        "api_key_persisted": False,
    }


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--dry-run", action="store_true")
    value.add_argument("--summarize-only", action="store_true")
    value.add_argument("--out", type=Path, default=DEFAULT_OUT)
    value.add_argument("--workers", type=int, default=12)
    value.add_argument("--k-values", type=int, nargs="+", default=list(DEFAULT_K))
    value.add_argument("--reader-model", default="gemini-2.5-flash")
    value.add_argument("--judge-model", default="gpt-5-nano")
    value.add_argument("--judge-attempts", type=int, default=2)
    value.add_argument("--network-retries", type=int, default=6)
    value.add_argument("--timeout", type=int, default=150)
    value.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", ""))
    value.add_argument("--proxy", default=os.environ.get("https_proxy") or "")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    rows, contexts_sha256 = load_contexts()
    proto_hash = protocol_hash(args, contexts_sha256)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        plan = defaultdict(lambda: defaultdict(int))
        for row in rows:
            context_ids = [core.entry_id(entry) for entry in row["context"]]
            evidence = [str(v) for v in row["evidence_ids"]]
            for k in sorted(args.k_values):
                gate = bool(evidence) and set(evidence) <= set(context_ids[:k])
                plan[row["dataset"]][f"K{k}_{'callable' if gate else 'retrieval_failure'}"] += 1
        print(json.dumps({ds: dict(v) for ds, v in plan.items()}, indent=2, sort_keys=True))
        return 0
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required")
    state_dir = args.out / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        materialized = []
        for row in rows:
            case_key = f"{row['dataset']}|{row['qid']}"
            state = core.load_case_state(state_dir / f"{core.sha256_text(case_key)}.json")
            if state is not None:
                materialized.append(state)
    else:
        client = core.ChatClient(args)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(execute_row, row, client, args, state_dir, proto_hash) for row in rows
            ]
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                future.result()
                if index % 40 == 0 or index == len(futures):
                    core.log(f"flash-ktrend progress {index}/{len(futures)}")
        materialized = []
        for row in rows:
            case_key = f"{row['dataset']}|{row['qid']}"
            state = core.load_case_state(state_dir / f"{core.sha256_text(case_key)}.json")
            if state is not None:
                materialized.append(state)
    core.atomic_write_text(
        args.out / "per_row.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in materialized),
    )
    report = summarize(materialized, args, proto_hash, contexts_sha256)
    core.atomic_write_json(args.out / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["n_complete"] == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
