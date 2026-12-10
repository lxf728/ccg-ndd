#!/usr/bin/env python3
"""Non-template (naturalized) constructed family.

The constructed traps are template-based, so the stress-test magnitudes could
in principle ride on the template surface.  This driver takes a seeded random
sample of the 300 unified traps, has an independent rewriter family
(deepseek-chat -- the paper's alternative-rewriter role; never a reader,
judge, or generator in the constructed chain) rewrite EVERY record as
free-form conversational text under an invent-nothing constraint, verifies
each rewrite deterministically (the set of four-digit years must be exactly
preserved per record, the speaker name must survive, length ratio < 2.5), and
then measures stable harmful confusion on the naturalized store with the same
frozen per-trap permutation, reader (gpt-4o-mini), judge (gpt-5-nano), and
two-pass rule as the unified run.

Arms per trap (two passes each):
  orig_full      original records, frozen permutation (same-day re-run of the
                 unified no-edit arm, so the paired contrast is same-endpoint)
  orig_evidence  original target record alone (capability gate)
  nat_full       naturalized records, same permutation
  nat_evidence   naturalized target record alone

Headline: stable-confusion rate on naturalized vs original stores among traps
capability-ok in both versions, with paired discordants and exact McNemar; a
similar rate on the naturalized store shows the mechanism does not require
the template surface.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import zlib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core

VERSION = "naturalized-trap-family-v1"
TRAPS = ROOT / "data_frozen/constructed_suite/selected_traps.jsonl"
STORE = ROOT / "data_frozen/constructed_suite/store.jsonl"
SEED = 20260716

REWRITE_SYS = (
    "You rewrite short memory records as natural, free-form conversational messages. "
    "You never invent, drop, or alter facts. Output only JSON."
)
REWRITE_TEMPLATE = (
    "Rewrite the memory record below as ONE natural, free-form conversational message from the "
    "same speaker. Requirements: keep EVERY fact exactly (names, years, dates, places, events); "
    "change the sentence structure and wording substantially so it does not follow the original "
    "phrasing; do not add any new fact, date, or person; do not answer any question; keep it a "
    "similar length. Start the message with the speaker attribution exactly as in the original "
    "(e.g. \"Anna (on 2024-05-01):\").\n\n"
    "Record:\n{text}\n\n"
    'Output JSON: {{"rewritten":"..."}}'
)


def years_of(text: str) -> tuple[str, ...]:
    return tuple(sorted(set(re.findall(r"\b(\d{4})\b", text or ""))))


def wilson(k: int, n: int) -> list[float]:
    import math
    if n == 0:
        return [float("nan"), float("nan")]
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [100 * (c - half) / d, 100 * (c + half) / d]


def mcnemar_exact(b: int, c: int) -> float:
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(0, min(b, c) + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def rewrite_record(row: dict[str, Any], client: core.ChatClient, args: argparse.Namespace) -> dict[str, Any]:
    speaker_prefix = str(row["text"]).split(":", 1)[0]
    for attempt in (1, 2):
        try:
            out = client.chat(
                [{"role": "system", "content": REWRITE_SYS},
                 {"role": "user", "content": REWRITE_TEMPLATE.replace("{text}", str(row["text"]))}],
                args.rewriter_model, json_mode=True)
            text = json.loads(out["content"]).get("rewritten", "").strip()
        except Exception as exc:  # noqa: BLE001
            if attempt == 2:
                return {"status": "error", "error": str(exc)[:300]}
            continue
        ok = (
            years_of(text) == years_of(str(row["text"]))
            and text.split(":", 1)[0].strip().startswith(speaker_prefix.split(" (")[0])
            and 0 < len(text) < 2.5 * len(str(row["text"]))
            and text != str(row["text"])
        )
        if ok:
            return {"status": "ok", "rewritten": text}
    return {"status": "failed_audit", "rewritten": text}


def eval_trap(trap: dict[str, Any], store: dict[str, dict[str, Any]],
              client: core.ChatClient, args: argparse.Namespace, state_dir: Path) -> dict[str, Any]:
    cid = str(trap["cluster_id"])
    sp = state_dir / f"{cid}.json"
    state: dict[str, Any] = {"cluster_id": cid, "status": "pending"}
    if sp.exists():
        try:
            state = json.loads(sp.read_text(encoding="utf-8"))
            if state.get("status") == "ok":
                return state
            if state.get("status") == "excluded":
                return state
        except Exception:
            state = {"cluster_id": cid, "status": "pending"}

    ids = [str(trap["target_id"]), *map(str, trap["confuser_ids"]), *map(str, trap.get("filler_ids", []))]
    order = list(ids)
    random.Random(zlib.crc32(cid.encode("utf-8")) & 0xFFFF).shuffle(order)
    question = str(trap["q_T"]["question"])
    gold = str(trap["q_T"]["gold"])

    rewrites = state.get("rewrites") or {}
    for rid in ids:
        if rewrites.get(rid, {}).get("status") == "ok":
            continue
        rewrites[rid] = rewrite_record(store[rid], client, args)
    state["rewrites"] = rewrites
    bad = [rid for rid in ids if rewrites[rid].get("status") != "ok"]
    if bad:
        state["status"] = "excluded"
        state["excluded_reason"] = f"rewrite failed deterministic audit for {len(bad)} records"
        sp.write_text(json.dumps(state, ensure_ascii=False) + "\n", encoding="utf-8")
        return state

    orig_rows = {rid: store[rid] for rid in ids}
    nat_rows = {rid: {**store[rid], "text": rewrites[rid]["rewritten"]} for rid in ids}
    arms = {
        "orig_evidence": [orig_rows[str(trap["target_id"])]],
        "orig_full": [orig_rows[r] for r in order],
        "nat_evidence": [nat_rows[str(trap["target_id"])]],
        "nat_full": [nat_rows[r] for r in order],
    }
    results = state.get("arms") or {}
    for arm, entries in arms.items():
        if results.get(arm, {}).get("ok"):
            continue
        passes = [core.run_reader_judge_pass(question, gold, entries, client, args, i) for i in (1, 2)]
        arm_ok = all(p.get("status") == "ok" and p.get("correct") is not None for p in passes)
        results[arm] = {
            "ok": arm_ok,
            "correct_both": bool(passes[0].get("correct") and passes[1].get("correct")) if arm_ok else None,
            "wrong_both": (not passes[0].get("correct") and not passes[1].get("correct")) if arm_ok else None,
            "answers": [p.get("reader_answer") for p in passes],
        }
    state["arms"] = results
    if all(results.get(a, {}).get("ok") for a in arms):
        state["status"] = "ok"
        cap_orig = results["orig_evidence"]["correct_both"]
        cap_nat = results["nat_evidence"]["correct_both"]
        state["capability_ok_both"] = bool(cap_orig and cap_nat)
        state["confused_orig"] = bool(cap_orig and results["orig_full"]["wrong_both"])
        state["confused_nat"] = bool(cap_nat and results["nat_full"]["wrong_both"])
        confuser_years = set()
        for rid in map(str, trap["confuser_ids"]):
            confuser_years.update(years_of(str(store[rid]["text"])))
        confuser_years -= {gold}
        state["nat_substitution"] = bool(
            state["confused_nat"] and any(
                y in (a or "") for a in results["nat_full"]["answers"] for y in confuser_years))
    sp.write_text(json.dumps(state, ensure_ascii=False) + "\n", encoding="utf-8")
    return state


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "results/experiments/naturalized_trap_family_v1")
    p.add_argument("--n-sample", type=int, default=150)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--reader-model", default="gpt-4o-mini")
    p.add_argument("--judge-model", default="gpt-5-nano")
    p.add_argument("--rewriter-model", default="deepseek-chat")
    p.add_argument("--judge-attempts", type=int, default=2)
    p.add_argument("--network-retries", type=int, default=6)
    p.add_argument("--timeout", type=int, default=240)
    p.add_argument("--base-url", default=core.DEFAULT_BASE_URL)
    p.add_argument("--proxy", default=os.environ.get("https_proxy") or "")
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()

    traps = core.read_jsonl(TRAPS)
    store = {str(r["entry_id"]): r for r in core.read_jsonl(STORE)}
    rng = random.Random(SEED)
    sample = sorted(rng.sample(range(len(traps)), args.n_sample))
    chosen = [traps[i] for i in sample]

    args.out.mkdir(parents=True, exist_ok=True)
    state_dir = args.out / "state"
    state_dir.mkdir(exist_ok=True)

    results: list[dict[str, Any]] = []
    if not args.summarize_only:
        client = core.ChatClient(args)
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for rec in ex.map(lambda t: eval_trap(t, store, client, args, state_dir), chosen):
                results.append(rec)
                done += 1
                if done % 10 == 0 or done == len(chosen):
                    print(f"naturalized progress {done}/{len(chosen)}", flush=True)
    else:
        for t in chosen:
            sp = state_dir / f"{t['cluster_id']}.json"
            if sp.exists():
                results.append(json.loads(sp.read_text(encoding="utf-8")))

    ok = [r for r in results if r.get("status") == "ok"]
    excluded = [r for r in results if r.get("status") == "excluded"]
    both_cap = [r for r in ok if r.get("capability_ok_both")]
    b = sum(1 for r in both_cap if r["confused_orig"] and not r["confused_nat"])
    c = sum(1 for r in both_cap if r["confused_nat"] and not r["confused_orig"])
    k_orig = sum(r["confused_orig"] for r in both_cap)
    k_nat = sum(r["confused_nat"] for r in both_cap)
    subs = sum(bool(r.get("nat_substitution")) for r in both_cap if r["confused_nat"])
    report = {
        "protocol_version": VERSION,
        "seed": SEED,
        "n_sampled": len(chosen),
        "n_ok": len(ok),
        "n_excluded_rewrite_audit": len(excluded),
        "reader_model": args.reader_model,
        "judge_model": args.judge_model,
        "rewriter_model": args.rewriter_model,
        "capability_ok_both": len(both_cap),
        "confusion_original": {"k": k_orig, "n": len(both_cap),
                               "pct": 100 * k_orig / len(both_cap) if both_cap else None,
                               "wilson95": wilson(k_orig, len(both_cap))},
        "confusion_naturalized": {"k": k_nat, "n": len(both_cap),
                                  "pct": 100 * k_nat / len(both_cap) if both_cap else None,
                                  "wilson95": wilson(k_nat, len(both_cap))},
        "paired": {"orig_only_b": b, "nat_only_c": c, "mcnemar_exact_p": mcnemar_exact(b, c)},
        "naturalized_substitution": {"k": subs, "n": k_nat,
                                     "pct": 100 * subs / k_nat if k_nat else None},
        "api_key_persisted": False,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("n_ok", "n_excluded_rewrite_audit", "capability_ok_both",
                                             "confusion_original", "confusion_naturalized", "paired",
                                             "naturalized_substitution")}, indent=1))
    incomplete = len(chosen) - len(ok) - len(excluded)
    if incomplete and not args.summarize_only:
        print(f"INCOMPLETE: {incomplete} traps", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
