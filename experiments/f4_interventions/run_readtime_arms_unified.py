#!/usr/bin/env python3
"""Read-time mitigation arms under the unified random-order paired protocol.

The extension: evaluate read-time reranking/curation
mitigations under the SAME paired, matched-budget protocol the store edits
used (300 frozen traps, one CRC32-derived permutation each, gpt-4o-mini
reader, gpt-5-nano judge, two-pass rule, exact McNemar + Holm inside one
declared family).  The store is never edited; each arm changes only how the
frozen context is ordered, trimmed, or read at query time:

  no_edit_rt   frozen permutation, unchanged           (concurrent control)
  enrich_rt    frozen enriched store, unchanged        (concurrent store-edit
               reference, so read-time-vs-store-edit contrasts are same-day)
  mmr          MMR re-ranking of the same records (BGE-M3 dense encoder, the
               deployed retriever's own embedding family; lambda=0.5); all
               records kept -> identical content and budget, order changes
  rerank_top4  query-relevance re-ranking, keep top 4 (the legacy descriptive
               baseline's k), relevance display order; curation trims budget
  con          Chain-of-Note reading: same records, same order; the reader
               first writes one brief note per record, then a final
               'Answer:' line, which is what the judge scores

Declared target-side family (exact McNemar, Holm over 6):
  mmr/rerank_top4/con vs no_edit_rt and vs enrich_rt.
Because the run is months after the original suite, no cross-run pair enters
a test: both reference arms are re-run concurrently, and the drift of each
against its stored counterpart is reported separately.

This extension is post hoc relative to the pre-registered store-edit
protocol and is labeled as such in the paper.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core

UNIFIED_DIR = ROOT / "results/experiments/unified_random_order_suite_gpt5nano"
DEFAULT_OUT = ROOT / "results/experiments/readtime_arms_unified"
VERSION = "readtime-arms-unified-v1"
ARMS = ("no_edit_rt", "enrich_rt", "mmr", "rerank_top4", "con")
MMR_LAMBDA = 0.5
TOPK = 4
# Every call states an explicit output cap of 512 tokens per call for either
# model; reader answers are one to two sentences, CoN notes plus answer stay
# under ~450 tokens on this suite, and the judge emits one word after <=64
# reasoning tokens, so 512 does not bind in practice (a fallback counter
# records any CoN truncation).
MAX_TOKENS_BY_ROLE = {"reader": 512, "judge": 512}


class BudgetedChatClient(core.ChatClient):
    """core.ChatClient plus explicit max_tokens and patient 429 backoff."""

    def __init__(self, args: argparse.Namespace, role_of_model: dict[str, str]):
        super().__init__(args)
        self.role_of_model = role_of_model

    def chat(self, messages, model, *, json_mode: bool = False):
        import time as _time
        import urllib.error as _uerror
        import urllib.request as _urequest

        payload: dict[str, Any] = {"model": model, "messages": messages, "temperature": 0}
        role = self.role_of_model.get(model)
        if role in MAX_TOKENS_BY_ROLE:
            payload["max_tokens"] = MAX_TOKENS_BY_ROLE[role]
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        errors: list[str] = []
        called_at = core.utc_now()
        for attempt in range(1, self.network_retries + 1):
            try:
                request = _urequest.Request(
                    self.base_url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                             "User-Agent": "ccg-ndd-experiments/1.0"},
                )
                with self.opener.open(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                content = body["choices"][0]["message"]["content"] or ""
                if content.strip().lower().startswith("<html"):
                    raise RuntimeError("unexpected non-JSON response")
                return {
                    "content": content,
                    "model": model,
                    "served_model": body.get("model"),
                    "usage": body.get("usage") or {},
                    "called_at_utc": called_at,
                    "network_attempts": attempt,
                    "network_errors": errors,
                }
            except _uerror.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")[:500]
                errors.append(f"HTTP {exc.code}: {body}")
                if exc.code == 400 and "temperature" in body and "temperature" in payload:
                    payload.pop("temperature", None)
                    continue
                if exc.code == 400 and "response_format" in body and "response_format" in payload:
                    payload.pop("response_format", None)
                    continue
                if exc.code == 429 and attempt < self.network_retries:
                    _time.sleep(45)
                    continue
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {str(exc)[:500]}")
            if attempt < self.network_retries:
                _time.sleep(min(2 * attempt, 12))
        raise core.ChatCallError(
            f"{model} failed after {self.network_retries} attempts: {errors[-1] if errors else 'unknown'}"
        )

CON_READER_SYS = (
    "You are a memory retrieval assistant. Answer questions based only on the provided "
    "conversation logs. First write one brief reading note per record, numbered like the "
    "records, stating what the record says and whether it helps answer the question. "
    "After the notes, output one final line starting with 'Answer:' followed by the "
    "concise direct answer."
)

DECLARED_CONTRASTS = (
    ("mmr", "no_edit_rt"),
    ("rerank_top4", "no_edit_rt"),
    ("con", "no_edit_rt"),
    ("mmr", "enrich_rt"),
    ("rerank_top4", "enrich_rt"),
    ("con", "enrich_rt"),
)


def load_manifest() -> tuple[list[dict[str, Any]], str]:
    path = UNIFIED_DIR / "frozen_manifest.jsonl"
    text = path.read_text(encoding="utf-8")
    manifest_hash = core.sha256_text(text)
    audit = json.loads((UNIFIED_DIR / "input_audit.json").read_text(encoding="utf-8"))
    if audit["manifest_sha256"] != manifest_hash:
        raise RuntimeError("frozen unified manifest hash mismatch against its input audit")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if len(rows) != 300:
        raise RuntimeError(f"expected 300 manifest rows, got {len(rows)}")
    return rows, manifest_hash


def embed_texts(texts: list[str]) -> "Any":
    import numpy as np

    from src.retrieve.dense import Embedder

    embedder = Embedder()
    vectors = embedder.encode(texts).astype("float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return vectors / norms


def mmr_order(query_vec, doc_vecs, lam: float) -> list[int]:
    import numpy as np

    n = doc_vecs.shape[0]
    rel = doc_vecs @ query_vec
    chosen: list[int] = []
    remaining = list(range(n))
    while remaining:
        if not chosen:
            scores = [rel[i] for i in remaining]
        else:
            chosen_mat = doc_vecs[chosen]
            scores = [
                lam * rel[i] - (1.0 - lam) * float(np.max(chosen_mat @ doc_vecs[i]))
                for i in remaining
            ]
        best = remaining[int(np.argmax(np.asarray(scores)))]
        chosen.append(best)
        remaining.remove(best)
    return chosen


def relevance_order(query_vec, doc_vecs) -> list[int]:
    import numpy as np

    rel = doc_vecs @ query_vec
    return list(np.argsort(-rel, kind="stable"))


def materialize_orders(out: Path, manifest: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], str]:
    """Compute (or reload) the frozen per-question MMR / top-k orders."""
    path = out / "readtime_orders.jsonl"
    if not path.exists():
        texts: list[str] = []
        spans: list[tuple[str, int, int]] = []
        for case in manifest:
            cid = case["cluster_id"]
            start = len(texts)
            texts.extend(str(row.get("text", "")) for row in case["raw_context"])
            texts.append(case["q_T"]["question"])
            texts.append(case["q_C"]["question"])
            spans.append((cid, start, len(case["raw_context"])))
        vectors = embed_texts(texts)
        rows = []
        for (cid, start, n_docs), case in zip(spans, manifest):
            doc_vecs = vectors[start : start + n_docs]
            row: dict[str, Any] = {"cluster_id": cid, "n_records": n_docs}
            for kind, offset in (("q_T", 0), ("q_C", 1)):
                query_vec = vectors[start + n_docs + offset]
                mmr_idx = mmr_order(query_vec, doc_vecs, MMR_LAMBDA)
                rel_idx = relevance_order(query_vec, doc_vecs)
                ids = [core.entry_id(entry) for entry in case["raw_context"]]
                row[kind] = {
                    "mmr_order_ids": [ids[i] for i in mmr_idx],
                    "rerank_top4_ids": [ids[i] for i in rel_idx[:TOPK]],
                    "relevance_order_ids": [ids[i] for i in rel_idx],
                }
            rows.append(row)
        core.atomic_write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    text = path.read_text(encoding="utf-8")
    orders = {row["cluster_id"]: row for row in map(json.loads, text.splitlines()) if row}
    if len(orders) != len(manifest):
        raise RuntimeError("readtime orders incomplete")
    return orders, core.sha256_text(text)


def protocol_hash(args: argparse.Namespace, manifest_hash: str, orders_hash: str) -> str:
    return core.sha256_text(
        core.canonical_json(
            {
                "version": VERSION,
                "unified_manifest_sha256": manifest_hash,
                "readtime_orders_sha256": orders_hash,
                "arms": ARMS,
                "declared_contrasts": DECLARED_CONTRASTS,
                "reader": args.reader_model,
                "judge": args.judge_model,
                "reader_system": core.READER_SYS,
                "reader_user": core.READER_USR,
                "con_reader_system": CON_READER_SYS,
                "judge_prompt": core.JUDGE_PROMPT,
                "mmr_lambda": MMR_LAMBDA,
                "rerank_topk": TOPK,
                "embedding_backend": "BAAI/bge-m3 (local, fp32, unit-normalized)",
                "max_tokens_by_role": MAX_TOKENS_BY_ROLE,
                "passes": 2,
            }
        )
    )


def extract_con_answer(content: str) -> tuple[str, str]:
    parts = re.split(r"(?im)^\s*answer\s*:", content)
    if len(parts) >= 2:
        answer = parts[-1].strip()
        if answer:
            return answer, "ok"
    return content.strip(), "fallback_full_output"


def run_con_pass(
    question: str, gold: str, entries: list[dict[str, Any]],
    client: core.ChatClient, args: argparse.Namespace, pass_index: int,
) -> dict[str, Any]:
    result: dict[str, Any] = {"pass": pass_index, "status": "error", "correct": None}
    try:
        user = core.READER_USR.replace("{context}", core.format_context(entries)).replace("{question}", question)
        reader = client.chat(
            [{"role": "system", "content": CON_READER_SYS}, {"role": "user", "content": user}],
            args.reader_model,
        )
        answer, extract_status = extract_con_answer(reader["content"])
        result["reader_answer"] = answer
        result["reader_full_output"] = reader["content"]
        result["con_extract_status"] = extract_status
        result["reader_call"] = {key: value for key, value in reader.items() if key != "content"}
    except Exception as exc:
        result["error"] = f"reader {type(exc).__name__}: {str(exc)[:500]}"
        return result
    judge_prompt = (
        core.JUDGE_PROMPT.replace("{question}", question)
        .replace("{gold}", gold)
        .replace("{answer}", result["reader_answer"])
    )
    judge_attempts: list[dict[str, Any]] = []
    for semantic_attempt in range(1, args.judge_attempts + 1):
        try:
            judge = client.chat([{"role": "user", "content": judge_prompt}], args.judge_model)
            try:
                correct = core.parse_judge(judge["content"])
            except ValueError as exc:
                judge_attempts.append(
                    {**judge, "semantic_attempt": semantic_attempt, "parse_status": "invalid", "parse_error": str(exc)}
                )
                continue
            judge_attempts.append(
                {**judge, "semantic_attempt": semantic_attempt, "parse_status": "ok", "parsed_correct": correct}
            )
            result.update(
                {"status": "ok", "correct": correct, "judge_raw": judge["content"], "judge_attempts": judge_attempts}
            )
            return result
        except Exception as exc:
            judge_attempts.append(
                {"semantic_attempt": semantic_attempt, "parse_status": "api_error",
                 "error": f"{type(exc).__name__}: {str(exc)[:500]}"}
            )
    result["judge_attempts"] = judge_attempts
    result["error"] = "judge failed strict parsing/API after all semantic attempts"
    return result


def run_con_arm(
    question: str, gold: str, entries: list[dict[str, Any]],
    client: core.ChatClient, args: argparse.Namespace,
) -> dict[str, Any]:
    passes = [run_con_pass(question, gold, entries, client, args, index) for index in (1, 2)]
    ok = all(item.get("status") == "ok" for item in passes)
    return {
        "status": "ok" if ok else "error",
        "correct": all(bool(item["correct"]) for item in passes) if ok else None,
        "passes": passes,
        "context_ids": [core.entry_id(item) for item in entries],
        "display_context_ids": [core.entry_id(item) for item in core.display_entries(entries)],
        "context_hash": core.context_hash(entries),
        "displayed_context_hash": core.displayed_context_hash(entries),
        "n_context": len(entries),
        "errors": [str(item.get("error")) for item in passes if item.get("status") != "ok"],
    }


def state_path(state_dir: Path, cid: str) -> Path:
    return state_dir / f"{core.sha256_text(cid)}.json"


def arm_entries(
    arm: str, kind: str, case: dict[str, Any], order_row: dict[str, Any]
) -> list[dict[str, Any]]:
    raw = case["raw_context"]
    by_id = {core.entry_id(row): row for row in raw}
    if arm == "no_edit_rt" or arm == "con":
        return raw
    if arm == "enrich_rt":
        return case["enriched_context"]
    if arm == "mmr":
        return [by_id[value] for value in order_row[kind]["mmr_order_ids"]]
    if arm == "rerank_top4":
        return [by_id[value] for value in order_row[kind]["rerank_top4_ids"]]
    raise RuntimeError(arm)


def execute_case(
    case: dict[str, Any], order_row: dict[str, Any], client: core.ChatClient,
    args: argparse.Namespace, state_dir: Path, proto_hash: str,
) -> dict[str, Any]:
    cid = case["cluster_id"]
    path = state_path(state_dir, cid)
    state = core.load_case_state(path)
    if state is None:
        state = {
            "cluster_id": cid,
            "group": case["group"],
            "protocol_version": VERSION,
            "protocol_hash": proto_hash,
            "order": case["order"],
            "order_hash": case["order_hash"],
            "arms": {},
            "status": "pending",
        }
        core.atomic_write_json(path, state)
    elif state.get("protocol_hash") != proto_hash or state.get("order_hash") != case["order_hash"]:
        raise RuntimeError(f"resume mismatch for {cid}")
    for arm in core.stable_arm_order(cid, ARMS, args.seed):
        arm_state = state["arms"].setdefault(arm, {})
        for kind in ("q_T", "q_C"):
            if arm_state.get(kind, {}).get("status") == "ok":
                continue
            question = case[kind]["question"]
            gold = case[kind]["gold"]
            entries = arm_entries(arm, kind, case, order_row)
            if arm == "con":
                arm_state[kind] = run_con_arm(question, gold, entries, client, args)
            else:
                arm_state[kind] = core.run_reader_judge_arm(question, gold, entries, client, args)
            core.atomic_write_json(path, state)
    state["status"] = (
        "complete"
        if all(state["arms"].get(arm, {}).get(kind, {}).get("status") == "ok" for arm in ARMS for kind in ("q_T", "q_C"))
        else "partial"
    )
    core.atomic_write_json(path, state)
    return state


def exact_mcnemar(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    n10 = sum(a and not b for a, b in pairs)
    n01 = sum((not a) and b for a, b in pairs)
    n = n10 + n01
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, value) for value in range(min(n10, n01) + 1)) / (2**n))
    return {"n": len(pairs), "n10": n10, "n01": n01, "p_exact": p}


def paired_test(rows: list[dict[str, Any]], left: str, right: str, kind: str) -> dict[str, Any]:
    pairs = []
    for row in rows:
        a = row["arms"][left][kind]
        b = row["arms"][right][kind]
        if a.get("status") == "ok" and b.get("status") == "ok":
            pairs.append((bool(a["correct"]), bool(b["correct"])))
    return {"left": left, "right": right, "kind": kind, **exact_mcnemar(pairs)}


def add_holm(tests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    order = sorted(range(len(tests)), key=lambda index: float(tests[index]["p_exact"]))
    running = 0.0
    adjusted = [1.0] * len(tests)
    for rank, index in enumerate(order):
        candidate = min(1.0, (len(tests) - rank) * float(tests[index]["p_exact"]))
        running = max(running, candidate)
        adjusted[index] = running
    return [{**test, "p_holm": adjusted[index], "holm_family_size": len(tests)} for index, test in enumerate(tests)]


def drift_check(rows: list[dict[str, Any]], stored: dict[str, dict[str, Any]], new_arm: str, old_arm: str) -> dict[str, Any]:
    out: dict[str, Any] = {"new_arm": new_arm, "stored_arm": old_arm}
    for kind in ("q_T", "q_C"):
        pairs = []
        for row in rows:
            old_row = stored.get(row["cluster_id"])
            if old_row is None:
                continue
            a = row["arms"][new_arm][kind]
            b = old_row["arms"][old_arm][kind]
            if a.get("status") == "ok" and b.get("status") == "ok":
                pairs.append((bool(a["correct"]), bool(b["correct"])))
        agree = sum(a == b for a, b in pairs)
        out[kind] = {
            "n": len(pairs),
            "agreement": agree / len(pairs) if pairs else None,
            "new_rate": sum(a for a, _ in pairs) / len(pairs) if pairs else None,
            "stored_rate": sum(b for _, b in pairs) / len(pairs) if pairs else None,
            "mcnemar": exact_mcnemar(pairs),
        }
    return out


def summarize(
    rows: list[dict[str, Any]], args: argparse.Namespace, proto_hash: str,
    manifest_hash: str, orders_hash: str,
) -> dict[str, Any]:
    complete = [row for row in rows if row.get("status") == "complete"]
    arms: dict[str, Any] = {}
    for arm in ARMS:
        target = [bool(row["arms"][arm]["q_T"]["correct"]) for row in complete]
        probe = [bool(row["arms"][arm]["q_C"]["correct"]) for row in complete]
        baseline = [bool(row["arms"]["no_edit_rt"]["q_T"]["correct"]) for row in complete]
        arms[arm] = {
            "n": len(target),
            "target_correct": sum(target),
            "target_accuracy": sum(target) / len(target) if target else None,
            "probe_correct": sum(probe),
            "probe_accuracy": sum(probe) / len(probe) if probe else None,
            "baseline_wrong_to_correct": sum(not before and after for before, after in zip(baseline, target)),
            "baseline_correct_to_wrong": sum(before and not after for before, after in zip(baseline, target)),
        }
    comparisons = add_holm([paired_test(complete, left, right, "q_T") for left, right in DECLARED_CONTRASTS])
    probe_comparisons = [paired_test(complete, arm, "no_edit_rt", "q_C") for arm in ("mmr", "rerank_top4", "con")]
    stored_rows = {
        row["cluster_id"]: row
        for row in map(json.loads, (UNIFIED_DIR / "per_case.jsonl").read_text(encoding="utf-8").splitlines())
        if row
    }
    con_extract_fallbacks = sum(
        1
        for row in complete
        for kind in ("q_T", "q_C")
        for item in row["arms"]["con"][kind].get("passes", [])
        if item.get("con_extract_status") == "fallback_full_output"
    )
    return {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "unified_manifest_sha256": manifest_hash,
        "readtime_orders_sha256": orders_hash,
        "models": {"reader": args.reader_model, "judge": args.judge_model},
        "post_hoc_extension": (
            "post hoc relative to the pre-registered store-edit protocol; declared before any new call "
            "in this script's DECLARED_CONTRASTS constant"
        ),
        "mmr_lambda": MMR_LAMBDA,
        "rerank_topk": TOPK,
        "n": len(rows),
        "n_complete": len(complete),
        "arms": arms,
        "paired_target_comparisons": comparisons,
        "probe_vs_no_edit_rt": probe_comparisons,
        "drift_vs_stored_run": [
            drift_check(complete, stored_rows, "no_edit_rt", "no_edit"),
            drift_check(complete, stored_rows, "enrich_rt", "enrich"),
        ],
        "stored_selection_reference": {
            "note": "stored QAS selection arm of the unified run (read-time LLM curation), for context only",
            "target_accuracy": 0.45,
            "probe_accuracy": 1.0,
        },
        "con_extract_fallback_passes": con_extract_fallbacks,
        "api_key_persisted": False,
    }


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--freeze-only", action="store_true")
    value.add_argument("--summarize-only", action="store_true")
    value.add_argument("--out", type=Path, default=DEFAULT_OUT)
    value.add_argument("--workers", type=int, default=12)
    value.add_argument("--seed", type=int, default=13)
    value.add_argument("--reader-model", default="gpt-4o-mini")
    value.add_argument("--judge-model", default="gpt-5-nano")
    value.add_argument("--judge-attempts", type=int, default=2)
    value.add_argument("--network-retries", type=int, default=4)
    value.add_argument("--timeout", type=int, default=120)
    value.add_argument("--base-url", default=core.DEFAULT_BASE_URL)
    value.add_argument("--proxy", default=os.environ.get("https_proxy") or "")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest, manifest_hash = load_manifest()
    orders, orders_hash = materialize_orders(args.out, manifest)
    proto_hash = protocol_hash(args, manifest_hash, orders_hash)
    audit = {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "unified_manifest_sha256": manifest_hash,
        "readtime_orders_sha256": orders_hash,
        "n": len(manifest),
        "arms": list(ARMS),
        "declared_contrasts": [list(item) for item in DECLARED_CONTRASTS],
        "models": {"reader": args.reader_model, "judge": args.judge_model},
        "prompt_hashes": {
            "reader_system": core.sha256_text(core.READER_SYS),
            "con_reader_system": core.sha256_text(CON_READER_SYS),
            "reader_user": core.sha256_text(core.READER_USR),
            "judge": core.sha256_text(core.JUDGE_PROMPT),
        },
        "planned_arm_reader_judge_pairs": len(manifest) * len(ARMS) * 2 * 2,
        "mode": "freeze-only" if args.freeze_only else "summarize-only" if args.summarize_only else "run",
    }
    audit_path = args.out / "input_audit.json"
    if not args.summarize_only or not audit_path.exists():
        core.atomic_write_json(audit_path, audit)
    if args.freeze_only:
        print(json.dumps(audit, indent=2))
        return 0
    state_dir = args.out / "state"
    if args.summarize_only:
        rows = [core.load_case_state(state_path(state_dir, case["cluster_id"])) for case in manifest]
        materialized = [row for row in rows if row is not None]
        core.atomic_write_text(
            args.out / "per_case.jsonl",
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in materialized),
        )
        report = summarize(materialized, args, proto_hash, manifest_hash, orders_hash)
        core.atomic_write_json(args.out / "report.json", report)
        print(json.dumps({k: report[k] for k in ("n_complete", "arms", "paired_target_comparisons")}, indent=2))
        return 0 if report["n_complete"] == len(manifest) else 1
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required")
    client = BudgetedChatClient(args, {args.reader_model: "reader", args.judge_model: "judge"})
    state_dir.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(execute_case, case, orders[case["cluster_id"]], client, args, state_dir, proto_hash)
            for case in manifest
        ]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            future.result()
            if index % 20 == 0 or index == len(futures):
                core.log(f"readtime arms progress {index}/{len(futures)}")
    rows = [core.load_case_state(state_path(state_dir, case["cluster_id"])) for case in manifest]
    materialized = [row for row in rows if row is not None]
    core.atomic_write_text(
        args.out / "per_case.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in materialized),
    )
    report = summarize(materialized, args, proto_hash, manifest_hash, orders_hash)
    core.atomic_write_json(args.out / "report.json", report)
    print(json.dumps({k: report[k] for k in ("n_complete", "arms", "paired_target_comparisons")}, indent=2))
    return 0 if report["n_complete"] == len(manifest) else 1


if __name__ == "__main__":
    raise SystemExit(main())
