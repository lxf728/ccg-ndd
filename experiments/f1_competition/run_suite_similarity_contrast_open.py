#!/usr/bin/env python3
"""Open-weight replication of the matched-budget similarity contrast.

Same frozen arms as run_suite_similarity_contrast.py (imported from it), but
the reader is local Qwen3-8B (greedy, thinking disabled) and the judge is
local Ministral-8B-Instruct-2410 (greedy), both served by vLLM.  Greedy local
decoding is deterministic, so each arm gets one pass, matching the paper's
open-weight replication convention.  No hosted API is involved.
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
from experiments.f1_competition import run_suite_similarity_contrast as S

VERSION = "suite-similarity-contrast-open-v1"
DEFAULT_OUT = ROOT / "results/experiments/suite_similarity_contrast_qwen"
READER_MODEL = "Qwen/Qwen3-8B"
JUDGE_MODEL = "mistralai/Ministral-8B-Instruct-2410"
READER_URL = "http://127.0.0.1:8001/v1/chat/completions"
JUDGE_URL = "http://127.0.0.1:8002/v1/chat/completions"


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
                "max_tokens": 512,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        elif model == JUDGE_MODEL:
            url = JUDGE_URL
            payload = {"model": model, "messages": messages, "temperature": 0, "max_tokens": 8}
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


def run_arm_once(question: str, gold: str, entries, client, args) -> dict[str, Any]:
    single = core.run_reader_judge_pass(question, gold, entries, client, args, 1)
    ok = single.get("status") == "ok"
    return {
        "status": "ok" if ok else "error",
        "correct": bool(single["correct"]) if ok else None,
        "passes": [single],
        "context_ids": [core.entry_id(item) for item in entries],
        "n_context": len(entries),
        "errors": [] if ok else [str(single.get("error"))],
    }


def execute_case(case, natural_pool, manifest, client, args, state_dir, proto_hash):
    cid = case["cluster_id"]
    path = state_dir / f"{core.sha256_text(cid)}.json"
    state = core.load_case_state(path)
    if state is None:
        state = {
            "cluster_id": cid,
            "group": case["group"],
            "protocol_version": VERSION,
            "protocol_hash": proto_hash,
            "order_hash": case["order_hash"],
            "question": case["q_T"]["question"],
            "gold": case["q_T"]["gold"],
            "arms": {},
            "status": "pending",
        }
        core.atomic_write_json(path, state)
    elif state.get("protocol_hash") != proto_hash:
        raise RuntimeError(f"resume protocol mismatch: {cid}")
    for arm in S.ARMS:
        existing = state["arms"].get(arm, {})
        if existing.get("status") in ("ok", "skipped"):
            continue
        try:
            entries, meta = S.build_arm(arm, case, natural_pool, manifest)
        except S.SkipCase as exc:
            state["arms"][arm] = {"status": "skipped", "reason": str(exc)}
            core.atomic_write_json(path, state)
            continue
        result = run_arm_once(case["q_T"]["question"], case["q_T"]["gold"], entries, client, args)
        result["build_meta"] = meta
        state["arms"][arm] = result
        core.atomic_write_json(path, state)
    state["status"] = (
        "complete"
        if all(state["arms"].get(arm, {}).get("status") in ("ok", "skipped") for arm in S.ARMS)
        else "partial"
    )
    core.atomic_write_json(path, state)
    return state


def protocol_hash(manifest_hash: str) -> str:
    return core.sha256_text(
        core.canonical_json(
            {
                "version": VERSION,
                "manifest_sha256": manifest_hash,
                "arms": S.ARMS,
                "reader": READER_MODEL,
                "judge": JUDGE_MODEL,
                "reader_system": core.READER_SYS,
                "reader_user": core.READER_USR,
                "judge_prompt": core.JUDGE_PROMPT,
                "passes": 1,
                "decoding": "greedy, thinking disabled, max_tokens 512 (reader) / 8 (judge)",
                "neutral_tail": S.NEUTRAL_TAIL,
            }
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--judge-attempts", type=int, default=2)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args(argv)
    args.reader_model = READER_MODEL
    args.judge_model = JUDGE_MODEL

    cases = S.load_manifest()
    manifest_hash = core.sha256_text(S.MANIFEST.read_text(encoding="utf-8"))
    natural_pool = S.load_natural_pool()
    proto_hash = protocol_hash(manifest_hash)
    args.out.mkdir(parents=True, exist_ok=True)
    state_dir = args.out / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        client = LocalClient()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(execute_case, case, natural_pool, cases, client, args, state_dir, proto_hash)
                for case in cases
            ]
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                future.result()
                if index % 25 == 0 or index == len(futures):
                    core.log(f"suite-similarity-open progress {index}/{len(futures)}")
    rows = [core.load_case_state(state_dir / f"{core.sha256_text(case['cluster_id'])}.json") for case in cases]
    materialized = [row for row in rows if row is not None]
    core.atomic_write_text(
        args.out / "per_case.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in materialized),
    )
    report = S.summarize(materialized, cases, args, proto_hash, manifest_hash)
    report["protocol_version"] = VERSION
    report["note"] = "open-weight single-pass replication; unified_no_edit_replication block is cross-reader and descriptive only"
    core.atomic_write_json(args.out / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["n_complete"] == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
