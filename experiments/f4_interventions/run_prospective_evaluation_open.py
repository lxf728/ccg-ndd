#!/usr/bin/env python3
"""Second-reader-family prospective evaluation: Qwen3-8B over the frozen 876 contexts.

Protocol identical to run_prospective_evaluation.py -- the same frozen,
failure-unselected 876-query cohort, hashed contexts, pre-registered arms
(no_edit / selection / enrich / CAS), the same live selector model, the same
prompts, and a two-pass stability rule -- with the reader family swapped to
the open-weight stack:

  reader  Qwen/Qwen3-8B        (local vLLM, per-call CRC32-seeded sampling)
  judge   Ministral-8B-Instruct-2410 (local vLLM, greedy)
  selector gpt-4.1-mini        (hosted, as in every prospective run)

Enrichment rewrites are strictly frozen artifacts from the completed hosted
runs (base map + collision-corrected map + the hosted prospective additions);
this script generates no rewrite.  Every selector call is persisted.

Usage: OPENAI_API_KEY=... python3 experiments/f4_interventions/run_prospective_evaluation_open.py \
    --out results/experiments/prospective_evaluation_qwen_v1
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core
from experiments import local_two_pass as local
from experiments.f4_interventions import run_prospective_evaluation as pe

VERSION = "prospective-evaluation-open-v1"
ARMS = pe.ARMS
HOSTED_OWN_ADDITIONS = (
    ROOT / "results/experiments/prospective_evaluation/enrich_additions.jsonl",
    ROOT / "results/experiments/prospective_evaluation_gemini25flash_v1/enrich_additions.jsonl",
)


def protocol_hash(args: argparse.Namespace, context_hash: str) -> str:
    return core.sha256_text(
        core.canonical_json(
            {
                "version": VERSION,
                "contexts_sha256": context_hash,
                "reader": args.reader_model,
                "judge": args.judge_model,
                "selector": args.selector_model,
                "reader_system": core.READER_SYS,
                "reader_user": core.READER_USR,
                "judge_prompt": core.JUDGE_PROMPT,
                "selector_system": core.SELECTOR_SYS,
                "selector_template": core.SELECTOR_TEMPLATE,
                "passes": 2,
                "seed_convention": "crc32(version|case_id|arm, pass_index); reader T=0.7 top-p 0.8; judge greedy",
            }
        )
    )


def run_arm_local(
    case: dict[str, Any], entries: list[dict[str, Any]], arm: str,
    client: local.LocalClient, args: argparse.Namespace,
) -> dict[str, Any]:
    passes = []
    for pass_index in (1, 2):
        seed_key = f"{VERSION}|{case['case_id']}|{arm}"
        passes.append(
            local.reader_judge_pass(
                str(case["question"]), str(case["gold"]), entries, client, pass_index, seed_key,
                judge_attempts=args.judge_attempts,
            )
        )
    if any(value.get("status") == "too_long" for value in passes):
        return {"arm": arm, "status": "too_long", "correct": None, "passes": passes}
    ok = all(value.get("status") == "ok" for value in passes)
    return {
        "arm": arm,
        "status": "ok" if ok else "error",
        "correct": all(bool(value.get("correct")) for value in passes) if ok else None,
        "passes": passes,
    }


class SelectorReplay:
    """Replays persisted selector outputs from a prior completed run.

    Reviewers without a hosted key can re-run the selection-bearing arms by
    reconstructing each frozen selection from the prior run's persisted
    ``selected_ids`` (exact whenever the frozen contexts and enrichment
    artifacts are identical, which the upstream hashes enforce).  No hosted
    call is made; fallback-to-full cases replay their fallback.
    """

    def __init__(self, cases_dir: Path):
        if (cases_dir / "state/cases").is_dir():
            cases_dir = cases_dir / "state/cases"
        self.cases_dir = cases_dir

    def replay(
        self, case_id: str, arm: str, entries: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        prior = core.load_case_state(pe.state_path(self.cases_dir, case_id))
        if prior is None:
            raise RuntimeError(f"selector replay: no prior state for {case_id}")
        sel = ((prior.get("arms") or {}).get(arm) or {}).get("selector")
        if not sel:
            raise RuntimeError(f"selector replay: no selector record for {case_id}/{arm}")
        if sel.get("fallback_full"):
            return list(entries), {**sel, "replayed": True}
        displayed = core.display_entries(entries)
        wanted = set(sel.get("selected_ids") or [])
        chosen = [row for row in displayed if core.entry_id(row) in wanted]
        if len(chosen) != len(wanted):
            raise RuntimeError(
                f"selector replay: {case_id}/{arm} reconstructs {len(chosen)}/{len(wanted)} selected ids"
            )
        return chosen, {**sel, "replayed": True}


def execute_case(
    case: dict[str, Any], enrichment: dict[str, str], reader_client: local.LocalClient,
    selector_client: core.ChatClient, args: argparse.Namespace, state_dir: Path, proto_hash: str,
) -> dict[str, Any]:
    raw = case["context"]
    enriched = core.enrich_context(case["dataset"], raw, enrichment)
    path = pe.state_path(state_dir, case["case_id"])
    order = core.stable_arm_order(case["case_id"], ARMS, args.seed)
    state = core.load_case_state(path)
    if state is None:
        state = pe.initial_state(case, proto_hash, order)
        state["enriched_context_hash"] = core.context_hash(enriched)
        core.atomic_write_json(path, state)
    else:
        for field, expected in {
            "protocol_hash": proto_hash,
            "context_hash": case["context_hash"],
        }.items():
            if state.get(field) != expected:
                raise RuntimeError(f"resume mismatch for {case['case_id']} field {field}")
    for arm in order:
        if state["arms"].get(arm, {}).get("status") in ("ok", "too_long"):
            continue
        try:
            selector = None
            if arm == "no_edit":
                entries = raw
            elif arm == "selection":
                if isinstance(selector_client, SelectorReplay):
                    entries, selector = selector_client.replay(case["case_id"], arm, raw)
                else:
                    entries, selector = core.run_selector(case["question"], raw, selector_client, args)
            elif arm == "enrich":
                entries = enriched
            elif arm == "cas":
                if isinstance(selector_client, SelectorReplay):
                    entries, selector = selector_client.replay(case["case_id"], arm, enriched)
                else:
                    entries, selector = core.run_selector(case["question"], enriched, selector_client, args)
            else:
                raise RuntimeError(f"unknown arm {arm}")
            result = run_arm_local(case, entries, arm, reader_client, args)
            if selector is not None:
                result["selector"] = selector
            state["arms"][arm] = result
        except Exception as exc:
            state["arms"][arm] = {
                "arm": arm, "status": "error", "correct": None,
                "error": f"{type(exc).__name__}: {str(exc)[:1000]}",
            }
        state["status"] = (
            "complete"
            if all(state["arms"].get(name, {}).get("status") == "ok" for name in ARMS)
            else "partial"
        )
        core.atomic_write_json(path, state)
    return state


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--dry-run", action="store_true")
    value.add_argument("--summarize-only", action="store_true")
    value.add_argument("--out", type=Path, required=True)
    value.add_argument("--workers", type=int, default=24)
    value.add_argument("--seed", type=int, default=13)
    value.add_argument("--reader-model", default=local.READER_MODEL)
    value.add_argument("--judge-model", default=local.JUDGE_MODEL)
    value.add_argument("--selector-model", default=core.DEFAULT_SELECTOR)
    value.add_argument("--selector-replay", type=Path, default=None,
                       help="prior run dir (or its state/cases) whose persisted selector outputs are replayed; no hosted calls")
    value.add_argument("--generator-model", default="frozen-artifacts-only")
    value.add_argument("--selector-attempts", type=int, default=3)
    value.add_argument("--judge-attempts", type=int, default=2)
    value.add_argument("--network-retries", type=int, default=6)
    value.add_argument("--timeout", type=int, default=180)
    value.add_argument("--base-url", default=core.DEFAULT_BASE_URL)
    value.add_argument("--proxy", default=os.environ.get("https_proxy") or "")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.selector_replay:
        args.selector_model = f"frozen-replay:{args.selector_model}"
    cases, context_report = pe.contexts()
    records = pe.collect_records(cases)
    try:
        base, _ = core.load_base_enrichment()
        provenance = core.reconstruct_base_enrichment_provenance()
        corrected, _ = core.load_additional_enrichment(pe.CORRECTED_REWRITES)
        additional: dict[str, str] = dict(corrected)
        for path in HOSTED_OWN_ADDITIONS:
            own, _ = core.load_additional_enrichment(path)
            additional.update(own)
        enrichment, resolution = core.resolve_variant_enrichment(records, base, additional, provenance)
    except FileNotFoundError as exc:
        # The artifact ships frozen contexts and per-case state but not the
        # base benchmark stores that enrichment-provenance reconstruction
        # walks.  Report regeneration never touches the enrichment map, so
        # frozen scoring stays available without the base data; any mode
        # that would actually USE the map still fails loudly below.
        if not args.summarize_only:
            raise
        enrichment = None  # type: ignore[assignment]
        resolution = {"remaining_missing": 0, "skipped": f"base store absent: {exc}"}
    proto_hash = protocol_hash(args, context_report["contexts_sha256"])
    audit = {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "contexts_sha256": context_report["contexts_sha256"],
        "models": {
            "reader": args.reader_model, "judge": args.judge_model,
            "selector": args.selector_model, "generator": args.generator_model,
        },
        "cases": len(cases),
        "exact_record_variants": len(records),
        "variant_resolution": {k: v for k, v in resolution.items() if not k.endswith("_keys")},
        "planned_case_calls_without_retries": len(cases) * 18,
        "mode": "dry-run" if args.dry_run else "summarize-only" if args.summarize_only else "run",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    core.atomic_write_json(args.out / "input_audit.json", audit)
    if resolution["remaining_missing"]:
        raise RuntimeError(
            f"{resolution['remaining_missing']} exact variants missing from frozen rewrite artifacts"
        )
    if args.dry_run:
        print(json.dumps(core.compact_long_string_lists(audit), ensure_ascii=False, indent=2))
        return 0
    case_state = args.out / "state/cases"
    case_state.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        reader_client = local.LocalClient(timeout=900, retries=4)
        if args.selector_replay:
            selector_client: Any = SelectorReplay(args.selector_replay)
        else:
            if not os.environ.get("OPENAI_API_KEY"):
                raise RuntimeError("OPENAI_API_KEY is required for the hosted selector (or pass --selector-replay)")
            selector_client = core.ChatClient(args)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(
                    execute_case, case, enrichment, reader_client, selector_client, args, case_state, proto_hash
                )
                for case in cases
            ]
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                future.result()
                if index % 25 == 0 or index == len(futures):
                    core.log(f"prospective [open] progress {index}/{len(futures)}")
    states = [core.load_case_state(pe.state_path(case_state, case["case_id"])) for case in cases]
    rows = [row for row in states if row is not None]
    core.atomic_write_text(
        args.out / "per_case.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
    )
    report = pe.summarize(rows, args, proto_hash)
    report["protocol_version"] = VERSION
    report["reader_backend"] = "local-vllm-seeded-two-pass"
    fallback: dict[str, dict[str, int]] = {}
    for arm in ("selection", "cas"):
        cells = [row["arms"][arm].get("selector") for row in rows if row.get("arms", {}).get(arm, {}).get("selector")]
        fallback[arm] = {
            "fallback_full": sum(1 for sel in cells if sel.get("fallback_full")),
            "of": len(cells),
            "replayed": sum(1 for sel in cells if sel.get("replayed")),
        }
    report["selector_fallback_full"] = fallback
    too_long = sum(
        1 for row in rows for arm in row.get("arms", {}).values() if arm.get("status") == "too_long"
    )
    report["too_long_arm_cells"] = too_long
    core.atomic_write_json(args.out / "report.json", report)
    print(json.dumps(core.compact_long_string_lists(report), ensure_ascii=False, indent=1))
    return 0 if report["n_complete"] == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
