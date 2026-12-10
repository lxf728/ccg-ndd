#!/usr/bin/env python3
"""Read-time mitigation arms, paired protocol, on the seeded open chain.

Same experiment as run_readtime_arms_unified.py (which provides the hosted
variant of this protocol), carried by the
re-runnable open chain under the open-suite convention of
run_suite_similarity_contrast_open.py: Qwen3-8B reader (thinking off),
Ministral-8B judge, greedy single-pass decoding on seeded vLLM servers.

Arms (unchanged; frozen inputs shared with the hosted script):
  no_edit_rt   frozen unified permutation, raw store       (control)
  enrich_rt    frozen enriched store, same permutation     (store-edit ref.)
  mmr          BGE-M3 MMR re-ranking, all records kept     (reorder only)
  rerank_top4  BGE-M3 relevance top-4                      (curation)
  con          Chain-of-Note reading, same records/order   (prompting)

Declared target-side family (exact McNemar, Holm over 6):
  {mmr, rerank_top4, con} x {vs no_edit_rt, vs enrich_rt}.

Because the shared GPUs cannot hold both models at once this session, the
run is two-phase: --phase reader stores every reader answer, --phase judge
scores them, --phase summarize writes the report.  Each phase is
resume-safe per case.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core
from experiments.f4_interventions import run_readtime_arms_unified as H

VERSION = "readtime-arms-open-v1"
DEFAULT_OUT = ROOT / "results/experiments/readtime_arms_open"
# Chain selection follows the established CCG_LOCAL_* environment convention:
# the defaults reproduce the original Qwen3-8B
# reader + Ministral-8B judge chain byte-identically (models enter the
# protocol hash, so states from different chains can never be mixed).
READER_MODEL = os.environ.get("CCG_LOCAL_READER_MODEL", "Qwen/Qwen3-8B")
JUDGE_MODEL = os.environ.get("CCG_LOCAL_JUDGE_MODEL", "mistralai/Ministral-8B-Instruct-2410")
READER_URL = os.environ.get("CCG_LOCAL_READER_URL", "http://127.0.0.1:8001/v1/chat/completions")
JUDGE_URL = os.environ.get("CCG_LOCAL_JUDGE_URL", "http://127.0.0.1:8002/v1/chat/completions")
READER_CHAT_TEMPLATE_KWARGS: dict[str, Any] = json.loads(
    os.environ.get(
        "CCG_LOCAL_READER_CHAT_TEMPLATE_KWARGS",
        '{"enable_thinking": false}' if "Qwen" in READER_MODEL else "{}",
    )
)
JUDGE_CHAT_TEMPLATE_KWARGS: dict[str, Any] = json.loads(
    os.environ.get(
        "CCG_LOCAL_JUDGE_CHAT_TEMPLATE_KWARGS",
        '{"enable_thinking": false}' if "Qwen" in JUDGE_MODEL else "{}",
    )
)
READER_MAX_TOKENS = 768  # uniform across arms so no arm gets a different budget
JUDGE_MAX_TOKENS = 8


class LocalClient:
    """Route chat calls to the local vLLM servers; no proxy, no API key."""

    def __init__(self, timeout: int = 300, retries: int = 3):
        self.timeout = timeout
        self.retries = retries
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def chat(self, messages, model, **_ignored) -> dict[str, Any]:
        if model == READER_MODEL:
            url = READER_URL
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": 0,
                "max_tokens": READER_MAX_TOKENS,
            }
            if READER_CHAT_TEMPLATE_KWARGS:
                payload["chat_template_kwargs"] = READER_CHAT_TEMPLATE_KWARGS
        elif model == JUDGE_MODEL:
            url = JUDGE_URL
            payload = {"model": model, "messages": messages, "temperature": 0, "max_tokens": JUDGE_MAX_TOKENS}
            if JUDGE_CHAT_TEMPLATE_KWARGS:
                payload["chat_template_kwargs"] = JUDGE_CHAT_TEMPLATE_KWARGS
        else:
            raise RuntimeError(f"unexpected model {model}")
        errors: list[str] = []
        for attempt in range(1, self.retries + 1):
            try:
                request = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with self.opener.open(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                content = body["choices"][0]["message"]["content"] or ""
                return {
                    "content": content,
                    "model": model,
                    "served_model": body.get("model"),
                    "usage": body.get("usage") or {},
                    "network_attempts": attempt,
                    "network_errors": errors,
                }
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {str(exc)[:300]}")
                time.sleep(min(2 * attempt, 10))
        raise core.ChatCallError(f"{model} failed after {self.retries}: {errors[-1]}")


def protocol_hash(manifest_hash: str, orders_hash: str) -> str:
    return core.sha256_text(
        core.canonical_json(
            {
                "version": VERSION,
                "unified_manifest_sha256": manifest_hash,
                "readtime_orders_sha256": orders_hash,
                "arms": H.ARMS,
                "declared_contrasts": H.DECLARED_CONTRASTS,
                "reader": READER_MODEL,
                "judge": JUDGE_MODEL,
                "reader_system": core.READER_SYS,
                "reader_user": core.READER_USR,
                "con_reader_system": H.CON_READER_SYS,
                "judge_prompt": core.JUDGE_PROMPT,
                "mmr_lambda": H.MMR_LAMBDA,
                "rerank_topk": H.TOPK,
                # chat-template kwargs are a pure function of the (reader, judge)
                # model names above under this script's defaults, so the models
                # already pin them in this hash; adding them explicitly would
                # break byte-identical re-summarization of the shipped run.
                "decoding": "greedy single-pass, seeded vLLM servers (seed 13), thinking disabled",
                "reader_max_tokens": READER_MAX_TOKENS,
                "judge_max_tokens": JUDGE_MAX_TOKENS,
            }
        )
    )


def state_path(state_dir: Path, cid: str) -> Path:
    return state_dir / f"{core.sha256_text(cid)}.json"


def load_or_init_state(path: Path, case: dict[str, Any], proto_hash: str) -> dict[str, Any]:
    state = core.load_case_state(path)
    if state is None:
        state = {
            "cluster_id": case["cluster_id"],
            "group": case["group"],
            "protocol_version": VERSION,
            "protocol_hash": proto_hash,
            "order_hash": case["order_hash"],
            "cells": {arm: {kind: {} for kind in ("q_T", "q_C")} for arm in H.ARMS},
        }
        core.atomic_write_json(path, state)
    elif state.get("protocol_hash") != proto_hash or state.get("order_hash") != case["order_hash"]:
        raise RuntimeError(f"resume mismatch for {case['cluster_id']}")
    return state


def reader_phase_case(
    case: dict[str, Any], order_row: dict[str, Any], client: LocalClient,
    state_dir: Path, proto_hash: str,
) -> None:
    path = state_path(state_dir, case["cluster_id"])
    state = load_or_init_state(path, case, proto_hash)
    changed = False
    for arm in H.ARMS:
        for kind in ("q_T", "q_C"):
            cell = state["cells"][arm][kind]
            if cell.get("reader_status") == "ok":
                continue
            question = case[kind]["question"]
            entries = H.arm_entries(arm, kind, case, order_row)
            system = H.CON_READER_SYS if arm == "con" else core.READER_SYS
            user = core.READER_USR.replace("{context}", core.format_context(entries)).replace(
                "{question}", question
            )
            try:
                reader = client.chat(
                    [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    READER_MODEL,
                )
                if arm == "con":
                    answer, extract_status = H.extract_con_answer(reader["content"])
                    cell["con_extract_status"] = extract_status
                    cell["reader_full_output"] = reader["content"]
                else:
                    answer = reader["content"].strip()
                cell.update(
                    {
                        "reader_status": "ok",
                        "reader_answer": answer,
                        "reader_call": {key: value for key, value in reader.items() if key != "content"},
                        "context_ids": [core.entry_id(item) for item in entries],
                        "displayed_context_hash": core.displayed_context_hash(entries),
                        "n_context": len(entries),
                    }
                )
            except Exception as exc:
                cell["reader_status"] = "error"
                cell["reader_error"] = f"{type(exc).__name__}: {str(exc)[:400]}"
            changed = True
            core.atomic_write_json(path, state)
    if changed:
        core.atomic_write_json(path, state)


def judge_phase_case(case: dict[str, Any], client: LocalClient, state_dir: Path, proto_hash: str) -> None:
    path = state_path(state_dir, case["cluster_id"])
    state = load_or_init_state(path, case, proto_hash)
    for arm in H.ARMS:
        for kind in ("q_T", "q_C"):
            cell = state["cells"][arm][kind]
            if cell.get("reader_status") != "ok" or cell.get("judge_status") == "ok":
                continue
            prompt = (
                core.JUDGE_PROMPT.replace("{question}", case[kind]["question"])
                .replace("{gold}", case[kind]["gold"])
                .replace("{answer}", cell["reader_answer"])
            )
            try:
                judge = client.chat([{"role": "user", "content": prompt}], JUDGE_MODEL)
                correct = core.parse_judge(judge["content"])
                cell.update(
                    {
                        "judge_status": "ok",
                        "correct": bool(correct),
                        "judge_raw": judge["content"],
                        "judge_call": {key: value for key, value in judge.items() if key != "content"},
                    }
                )
            except Exception as exc:
                cell["judge_status"] = "error"
                cell["judge_error"] = f"{type(exc).__name__}: {str(exc)[:400]}"
            core.atomic_write_json(path, state)


def paired_test(rows: list[dict[str, Any]], left: str, right: str, kind: str) -> dict[str, Any]:
    pairs = []
    for row in rows:
        a = row["cells"][left][kind]
        b = row["cells"][right][kind]
        if a.get("judge_status") == "ok" and b.get("judge_status") == "ok":
            pairs.append((bool(a["correct"]), bool(b["correct"])))
    return {"left": left, "right": right, "kind": kind, **H.exact_mcnemar(pairs)}


def summarize(rows: list[dict[str, Any]], proto_hash: str, manifest_hash: str, orders_hash: str) -> dict[str, Any]:
    def cell_ok(row, arm, kind):
        return row["cells"][arm][kind].get("judge_status") == "ok"

    complete = [
        row for row in rows
        if all(cell_ok(row, arm, kind) for arm in H.ARMS for kind in ("q_T", "q_C"))
    ]
    arms: dict[str, Any] = {}
    for arm in H.ARMS:
        target = [bool(row["cells"][arm]["q_T"]["correct"]) for row in complete]
        probe = [bool(row["cells"][arm]["q_C"]["correct"]) for row in complete]
        baseline = [bool(row["cells"]["no_edit_rt"]["q_T"]["correct"]) for row in complete]
        arms[arm] = {
            "n": len(target),
            "target_correct": sum(target),
            "target_accuracy": sum(target) / len(target) if target else None,
            "probe_correct": sum(probe),
            "probe_accuracy": sum(probe) / len(probe) if probe else None,
            "baseline_wrong_to_correct": sum(not before and after for before, after in zip(baseline, target)),
            "baseline_correct_to_wrong": sum(before and not after for before, after in zip(baseline, target)),
        }
    comparisons = H.add_holm([paired_test(complete, left, right, "q_T") for left, right in H.DECLARED_CONTRASTS])
    probe_comparisons = [paired_test(complete, arm, "no_edit_rt", "q_C") for arm in ("mmr", "rerank_top4", "con")]
    con_extract_fallbacks = sum(
        1
        for row in complete
        for kind in ("q_T", "q_C")
        if row["cells"]["con"][kind].get("con_extract_status") == "fallback_full_output"
    )
    return {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "unified_manifest_sha256": manifest_hash,
        "readtime_orders_sha256": orders_hash,
        "models": {"reader": READER_MODEL, "judge": JUDGE_MODEL},
        "decoding": "greedy single-pass, seeded vLLM servers (seed 13), thinking disabled",
        "post_hoc_extension": (
            "post hoc relative to the pre-registered store-edit protocol; contrasts declared in "
            "run_readtime_arms_unified.DECLARED_CONTRASTS before any call of either chain"
        ),
        "hosted_chain_note": "hosted chain (gpt-4o-mini + gpt-5-nano) runs via run_readtime_arms_unified.py",
        "mmr_lambda": H.MMR_LAMBDA,
        "rerank_topk": H.TOPK,
        "n": len(rows),
        "n_complete": len(complete),
        "arms": arms,
        "paired_target_comparisons": comparisons,
        "probe_vs_no_edit_rt": probe_comparisons,
        "con_extract_fallback_cells": con_extract_fallbacks,
        "api_key_persisted": False,
    }


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--phase", choices=("reader", "judge", "summarize"), required=True)
    value.add_argument("--out", type=Path, default=DEFAULT_OUT)
    value.add_argument("--workers", type=int, default=16)
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest, manifest_hash = H.load_manifest()
    orders, orders_hash = H.materialize_orders(H.DEFAULT_OUT, manifest)
    proto_hash = protocol_hash(manifest_hash, orders_hash)
    audit = {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "unified_manifest_sha256": manifest_hash,
        "readtime_orders_sha256": orders_hash,
        "n": len(manifest),
        "arms": list(H.ARMS),
        "declared_contrasts": [list(item) for item in H.DECLARED_CONTRASTS],
        "models": {"reader": READER_MODEL, "judge": JUDGE_MODEL},
        "phases": "reader -> judge -> summarize (two-phase because the shared GPUs cannot hold both models)",
    }
    audit_path = args.out / "input_audit.json"
    if not audit_path.exists():
        core.atomic_write_json(audit_path, audit)
    state_dir = args.out / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    if args.phase in ("reader", "judge"):
        client = LocalClient()
        worker = (
            (lambda case: reader_phase_case(case, orders[case["cluster_id"]], client, state_dir, proto_hash))
            if args.phase == "reader"
            else (lambda case: judge_phase_case(case, client, state_dir, proto_hash))
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(worker, case) for case in manifest]
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                future.result()
                if index % 25 == 0 or index == len(futures):
                    core.log(f"readtime open {args.phase} {index}/{len(futures)}")
    rows = [core.load_case_state(state_path(state_dir, case["cluster_id"])) for case in manifest]
    materialized = [row for row in rows if row is not None]
    if args.phase == "summarize":
        core.atomic_write_text(
            args.out / "per_case.jsonl",
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in materialized),
        )
        report = summarize(materialized, proto_hash, manifest_hash, orders_hash)
        core.atomic_write_json(args.out / "report.json", report)
        print(json.dumps({k: report[k] for k in ("n_complete", "arms", "paired_target_comparisons", "probe_vs_no_edit_rt")}, indent=2))
        return 0 if report["n_complete"] == len(manifest) else 1
    done = sum(
        1
        for row in materialized
        for arm in H.ARMS
        for kind in ("q_T", "q_C")
        if row["cells"][arm][kind].get(f"{'reader' if args.phase == 'reader' else 'judge'}_status") == "ok"
    )
    print(f"{args.phase} phase cells ok: {done}/{len(manifest) * len(H.ARMS) * 2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
