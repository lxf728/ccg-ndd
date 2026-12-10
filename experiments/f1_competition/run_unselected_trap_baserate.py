#!/usr/bin/env python3
"""Unselected harmful-confusion base rate over the full trap generation pool.

The constructed suite is failure-mined: 300 of 9,331 generated clusters.
This driver draws a seeded uniform random
sample of the FULL generation pool (data_frozen/generation_pool/
generated_clusters.jsonl, no validity or hardness filtering) and measures the
same stable harmful-confusion quantity the suite uses, with the unified
random-order protocol pieces: the CRC32-derived per-cluster permutation, the
constructed-store record rendering, the gpt-4o-mini reader, the gpt-5-nano
judge, and the two-pass rule (stable confusion = both evidence-only passes
correct AND both full-context passes wrong).

Report: the funnel on the unselected sample -- deterministic-validity share
(recorded generation-time gates), capability-ok share, stable confusion among
capability-ok, and stable confusion over ALL sampled generated clusters
(invalid or capability-failing clusters count as non-confusing) -- each with
Wilson intervals; this is the unselected-generation prevalence the mined 300
must be read against.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import sys
import zlib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core

VERSION = "unselected-trap-baserate-v1"
POOL = ROOT / "data_frozen/generation_pool/generated_clusters.jsonl"
VALIDATION = ROOT / "data_frozen/generation_pool/percluster_validation.jsonl"
SELECTED = ROOT / "data_frozen/constructed_suite/selected_traps.jsonl"
SEED = 20260716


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


def render(memory: dict[str, Any], entry_id: str) -> dict[str, Any]:
    return {
        "entry_id": entry_id,
        "text": f"{memory['speaker']} (on {memory['date']}): {memory['text']}",
        "date": str(memory["date"]),
    }


def cluster_rows(cluster: dict[str, Any]) -> list[dict[str, Any]]:
    cid = str(cluster["cluster_id"])
    rows = [render(cluster["target_memory"], f"{cid}::tgt")]
    rows += [render(m, f"{cid}::cf{i}") for i, m in enumerate(cluster["confuser_memories"])]
    rows += [render(m, f"{cid}::fil{i}") for i, m in enumerate(cluster.get("filler_memories", []))]
    order = list(range(len(rows)))
    random.Random(zlib.crc32(cid.encode("utf-8")) & 0xFFFF).shuffle(order)
    return [rows[i] for i in order]


def eval_cluster(cluster: dict[str, Any], client: core.ChatClient, args: argparse.Namespace,
                 state_dir: Path) -> dict[str, Any]:
    cid = str(cluster["cluster_id"])
    sp = state_dir / f"{cid}.json"
    if sp.exists():
        try:
            rec = json.loads(sp.read_text(encoding="utf-8"))
            if rec.get("status") == "ok":
                return rec
        except Exception:
            pass
        sp.unlink()
    question = str(cluster["q_T"]["question"])
    gold = str(cluster["q_T"]["gold"])
    evidence = [render(cluster["target_memory"], f"{cid}::tgt")]
    full = cluster_rows(cluster)
    rec: dict[str, Any] = {"cluster_id": cid, "status": "error", "arms": {}}
    ok = True
    for arm, entries in (("evidence_only", evidence), ("full", full)):
        passes = [core.run_reader_judge_pass(question, gold, entries, client, args, i) for i in (1, 2)]
        arm_ok = all(p.get("status") == "ok" and p.get("correct") is not None for p in passes)
        rec["arms"][arm] = {
            "ok": arm_ok,
            "correct_both": bool(passes[0].get("correct") and passes[1].get("correct")) if arm_ok else None,
            "wrong_both": (not passes[0].get("correct") and not passes[1].get("correct")) if arm_ok else None,
            "passes": passes,
        }
        ok = ok and arm_ok
    if ok:
        rec["status"] = "ok"
        rec["capability_ok"] = rec["arms"]["evidence_only"]["correct_both"]
        rec["stable_confusion"] = bool(rec["capability_ok"] and rec["arms"]["full"]["wrong_both"])
    (state_dir / f"{cid}.json").write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    return rec


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "results/experiments/unselected_trap_baserate_v1")
    p.add_argument("--n-sample", type=int, default=400)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--reader-model", default="gpt-4o-mini")
    p.add_argument("--judge-model", default="gpt-5-nano")
    p.add_argument("--judge-attempts", type=int, default=2)
    p.add_argument("--network-retries", type=int, default=6)
    p.add_argument("--timeout", type=int, default=240)
    p.add_argument("--base-url", default=core.DEFAULT_BASE_URL)
    p.add_argument("--proxy", default=os.environ.get("https_proxy") or "")
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()

    pool = core.read_jsonl(POOL)
    validation = {str(r["cluster_id"]): r for r in core.read_jsonl(VALIDATION)}
    selected_ids = {str(r["cluster_id"]) for r in core.read_jsonl(SELECTED)}
    rng = random.Random(SEED)
    sample = sorted(rng.sample(range(len(pool)), args.n_sample))
    clusters = [pool[i] for i in sample]

    args.out.mkdir(parents=True, exist_ok=True)
    state_dir = args.out / "state"
    state_dir.mkdir(exist_ok=True)

    results: list[dict[str, Any]] = []
    if not args.summarize_only:
        client = core.ChatClient(args)
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for rec in ex.map(lambda c: eval_cluster(c, client, args, state_dir), clusters):
                results.append(rec)
                done += 1
                if done % 20 == 0 or done == len(clusters):
                    print(f"baserate progress {done}/{len(clusters)}", flush=True)
    else:
        for c in clusters:
            sp = state_dir / f"{c['cluster_id']}.json"
            if sp.exists():
                results.append(json.loads(sp.read_text(encoding="utf-8")))

    by_id = {r["cluster_id"]: r for r in results if r.get("status") == "ok"}
    n_ok = len(by_id)
    val_pass = 0
    cap_ok = 0
    confused = 0
    confused_validpass = 0
    val_pass_ids = []
    for c in clusters:
        cid = str(c["cluster_id"])
        v = validation.get(cid, {})
        accepted = v.get("result") == "validated"
        if accepted:
            val_pass += 1
            val_pass_ids.append(cid)
        r = by_id.get(cid)
        if r is None:
            continue
        if r["capability_ok"]:
            cap_ok += 1
        if r["stable_confusion"]:
            confused += 1
            if accepted:
                confused_validpass += 1

    validation_results: dict[str, int] = {}
    for c in clusters:
        v = validation.get(str(c["cluster_id"]), {})
        key = str(v.get("result", "missing"))
        validation_results[key] = validation_results.get(key, 0) + 1

    report = {
        "protocol_version": VERSION,
        "seed": SEED,
        "pool_size": len(pool),
        "n_sampled": len(clusters),
        "n_evaluated_ok": n_ok,
        "sample_overlap_with_selected_300": sum(str(c["cluster_id"]) in selected_ids for c in clusters),
        "reader_model": args.reader_model,
        "judge_model": args.judge_model,
        "generation_time_validation_results": validation_results,
        "funnel": {
            "validity_accepted": {"k": val_pass, "n": len(clusters), "pct": 100 * val_pass / len(clusters),
                                  "wilson95": wilson(val_pass, len(clusters))},
            "capability_ok": {"k": cap_ok, "n": n_ok, "pct": 100 * cap_ok / n_ok if n_ok else None,
                              "wilson95": wilson(cap_ok, n_ok)},
            "stable_confusion_over_all_generated": {
                "k": confused, "n": n_ok, "pct": 100 * confused / n_ok if n_ok else None,
                "wilson95": wilson(confused, n_ok)},
            "stable_confusion_over_capability_ok": {
                "k": confused, "n": cap_ok, "pct": 100 * confused / cap_ok if cap_ok else None,
                "wilson95": wilson(confused, cap_ok)},
            "stable_confusion_among_validity_accepted": {
                "k": confused_validpass, "n": val_pass,
                "pct": 100 * confused_validpass / val_pass if val_pass else None,
                "wilson95": wilson(confused_validpass, val_pass)},
        },
        "api_key_persisted": False,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report["funnel"], indent=1))
    incomplete = len(clusters) - n_ok
    if incomplete and not args.summarize_only:
        print(f"INCOMPLETE: {incomplete} clusters", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
