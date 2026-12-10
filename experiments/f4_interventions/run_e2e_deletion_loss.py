#!/usr/bin/env python3
"""End-to-end deletion loss on natural dependent questions.

The paper's preservation probes are conditional-usability estimates: each
probe is evaluated in a context that still CONTAINS the diagnosed record.
This driver measures the end-to-end quantity
instead.  For every record diagnosed by the 225-entry ten-run audit, take
every OTHER benchmark question that lists the record among its evidence (the
same deterministic benchmark-reuse join as deletion_expected_loss.py) and
score each such dependent question with the full deployed pipeline -- hybrid
BM25+BGE-M3 retrieval over the (edited) store, top-50 context, timestamp
display order, two paired reader passes, LLM judge -- under three store
conditions:

  intact         the store as deployed;
  delete_diag    the diagnosed record is removed from the store BEFORE
                 retrieval; BM25 corpus statistics and the dense candidate
                 pool are recomputed on the edited store, exactly;
  delete_random  seeded control: one retrieved record that is NOT evidence
                 for the dependent question (and never the diagnosed record)
                 is removed instead.

LoCoMo carries the measurement (86 diagnosed records, 102 dependent pairs);
LongMemEval-S/-M have structurally zero benchmark reuse -- no dependent
questions exist -- which the report re-verifies and states explicitly.

Phases:
  --materialize-only   deterministic; runs retrieval (query embedding needs
                       the configured GPU) and freezes every context to
                       contexts.jsonl before any reader output is observed.
  (default)            evaluates all frozen contexts with the requested
                       backend, resumable via one state file per distinct
                       (pair, context); identical contexts across conditions
                       share one evaluation by construction.
  --summarize-only     rebuilds report.json from persisted state.

Backends: hosted (Gemini 2.5 Flash reader + gpt-5-nano judge = the primary
chain) or local (env-configured vLLM stack of local_two_pass.py).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core

PROTOCOL_VERSION = "e2e-deletion-loss-v1"
EDGES = ROOT / "results/experiments/edge_calibration_10run/per_edge_10run.jsonl"
DATASET_KEYS = {"LoCoMo": "locomo", "LongMemEval-S": "longmemeval", "LongMemEval-M": "longmemeval_m"}
CONDITIONS = ("intact", "delete_diag", "delete_random")
CONTEXT_FIELDS = (
    "entry_id", "text", "timestamp", "session_id", "round_id", "chunk_idx",
    "question_id", "retrieval_score",
)
TOP_K = 50


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def context_ids_hash(rows: list[dict[str, Any]]) -> str:
    payload = json.dumps([str(r.get("entry_id")) for r in rows], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sanitize(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", key)


# --------------------------------------------------------------------------
# Phase 1: materialize frozen contexts
# --------------------------------------------------------------------------

def build_pairs() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    edges = read_jsonl(EDGES)
    if len(edges) != 225:
        raise RuntimeError(f"expected 225 audit edges, got {len(edges)}")
    structural: dict[str, Any] = {}
    pairs: list[dict[str, Any]] = []
    for display, key in DATASET_KEYS.items():
        processed = ROOT / "data" / (key if key != "longmemeval_m" else "longmemeval_m") / "processed"
        emap = json.loads((processed / "evidence_map.json").read_text(encoding="utf-8"))
        queries = {str(q["question_id"]): q for q in json.loads((processed / "queries.json").read_text(encoding="utf-8"))}
        inverted: dict[str, set[str]] = {}
        for qid, records in emap.items():
            for record in records:
                inverted.setdefault(str(record), set()).add(str(qid))
        subset = [e for e in edges if e["dataset"] == display]
        n_pairs = 0
        for edge in subset:
            record = str(edge["confuser_id"])
            for qid in sorted(inverted.get(record, set()) - {str(edge["qid"])}):
                n_pairs += 1
                if display != "LoCoMo":
                    continue
                query = queries[qid]
                evidence_ids = [str(r) for r in emap[qid]]
                pairs.append({
                    "dataset": display,
                    "dataset_key": key,
                    "record_id": record,
                    "diagnosing_qid": str(edge["qid"]),
                    "qid": qid,
                    "question": str(query["question"]),
                    "gold": str(query["gold"]),
                    "category": str(query.get("category", "")),
                    "is_abstention": bool(query.get("is_abstention", False)),
                    "evidence_ids": evidence_ids,
                    "sole_evidence": len(evidence_ids) == 1,
                })
        structural[display] = {
            "n_diagnosed_records": len({str(e["confuser_id"]) for e in subset}),
            "n_dependent_pairs": n_pairs,
        }
    # one row per unique (record, qid); keep first (edges can repeat records)
    seen: set[tuple[str, str]] = set()
    unique_pairs = []
    for p in pairs:
        k = (p["record_id"], p["qid"])
        if k in seen:
            continue
        seen.add(k)
        unique_pairs.append(p)
    return unique_pairs, structural


def bm25_from_entries(dataset: str, entries: list[dict[str, Any]]):
    from src.retrieve.bm25 import BM25Index, tokenize

    docs_by_haystack: dict[str, list[int]] = defaultdict(list)
    term_freqs: list[Counter[str]] = []
    doc_lens: list[int] = []
    doc_freqs: Counter[str] = Counter()
    for idx, entry in enumerate(entries):
        docs_by_haystack[str(entry.get("question_id"))].append(idx)
        tokens = tokenize(str(entry.get("text", "")))
        tf = Counter(tokens)
        term_freqs.append(tf)
        doc_lens.append(len(tokens))
        doc_freqs.update(tf.keys())
    avgdl = sum(doc_lens) / len(doc_lens) if doc_lens else 0.0
    return BM25Index(dataset, entries, dict(docs_by_haystack), term_freqs, doc_lens, dict(doc_freqs), avgdl)


def materialize(args: argparse.Namespace) -> int:
    # The installed torchvision build is ABI-incompatible with this host's
    # PyTorch while BGE-M3 is text-only (same guard as
    # materialize_prospective_contexts.py).
    import transformers.utils as _tu
    import transformers.utils.import_utils as _tiu
    if hasattr(_tiu.is_torchvision_available, "cache_clear"):
        _tiu.is_torchvision_available.cache_clear()
    _tiu.is_torchvision_available = lambda: False
    _tu.is_torchvision_available = lambda: False

    import numpy as np

    from src.retrieve.bm25 import BM25Index
    from src.retrieve.dense import DenseIndex
    from src.retrieve.hybrid import HybridRetriever

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    pairs, structural = build_pairs()
    print(f"dependent pairs to materialize (LoCoMo): {len(pairs)}")
    print(f"structural reuse summary: {json.dumps(structural)}")

    dataset_key = "locomo"
    base = HybridRetriever.from_dataset(dataset_key)
    base.top_k = TOP_K
    entries = base.dense.entries
    idx_by_entry_id = {str(e.get("entry_id")): i for i, e in enumerate(entries)}

    def retriever_without(record_id: str) -> HybridRetriever:
        drop = idx_by_entry_id[record_id]
        kept = [i for i in range(len(entries)) if i != drop]
        entries_f = [entries[i] for i in kept]
        emb_f = base.dense.embeddings[np.array(kept, dtype=np.int64)]
        dense_f = DenseIndex(dataset_key, entries_f, emb_f, base.dense.embedder)
        bm25_f = bm25_from_entries(dataset_key, entries_f)
        view = HybridRetriever(dataset=dataset_key, dense=dense_f, bm25=bm25_f, queries=base.queries)
        view.top_k = TOP_K
        return view

    def strip(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{f: r.get(f) for f in CONTEXT_FIELDS} for r in rows]

    diag_views: dict[str, HybridRetriever] = {}
    rows_out: list[dict[str, Any]] = []
    for n, pair in enumerate(pairs, 1):
        record, qid = pair["record_id"], pair["qid"]
        if record not in idx_by_entry_id:
            raise RuntimeError(f"diagnosed record {record} missing from store")
        intact = strip(base.retrieve(qid, pair["question"], top_k=TOP_K))
        if record not in diag_views:
            diag_views[record] = retriever_without(record)
        deleted = strip(diag_views[record].retrieve(qid, pair["question"], top_k=TOP_K))

        intact_ids = [str(r["entry_id"]) for r in intact]
        rng = random.Random(f"e2e-deletion-loss-v1|{record}|{qid}")
        candidates = [i for i in intact_ids if i != record and i not in set(pair["evidence_ids"])]
        random_record = rng.choice(candidates) if candidates else None
        if random_record is not None:
            rnd_view = retriever_without(random_record)
            deleted_rnd = strip(rnd_view.retrieve(qid, pair["question"], top_k=TOP_K))
            del rnd_view
        else:
            deleted_rnd = intact

        deleted_ids = [str(r["entry_id"]) for r in deleted]
        rnd_ids = [str(r["entry_id"]) for r in deleted_rnd]
        rows_out.append({
            **pair,
            "random_record_id": random_record,
            "diag_in_intact": record in intact_ids,
            "evidence_in_intact": sum(e in intact_ids for e in pair["evidence_ids"]),
            "evidence_in_delete_diag": sum(e in deleted_ids for e in pair["evidence_ids"]),
            "evidence_lost_delete_diag": not any(e in deleted_ids for e in pair["evidence_ids"]),
            "context_changed_delete_diag": intact_ids != deleted_ids,
            "context_changed_delete_random": intact_ids != rnd_ids,
            "contexts": {"intact": intact, "delete_diag": deleted, "delete_random": deleted_rnd},
            "context_hashes": {
                "intact": context_ids_hash(intact),
                "delete_diag": context_ids_hash(deleted),
                "delete_random": context_ids_hash(deleted_rnd),
            },
        })
        if n % 20 == 0 or n == len(pairs):
            print(f"materialized {n}/{len(pairs)}")

    ctx_path = out / "contexts.jsonl"
    with ctx_path.open("w", encoding="utf-8") as fh:
        for row in rows_out:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "edges_sha256": sha256_file(EDGES),
        "store_sha256": sha256_file(ROOT / "data/locomo/processed/store.jsonl"),
        "contexts_sha256": sha256_file(ctx_path),
        "top_k": TOP_K,
        "structural_reuse": structural,
        "n_pairs": len(rows_out),
        "n_records": len({r["record_id"] for r in rows_out}),
        "retrieval": "HybridRetriever (BM25 top-50 + BGE-M3 top-50, RRF k=60); edited-store "
                     "conditions rebuild BM25 statistics and the dense pool on the filtered store",
        "random_rule": "seeded rng over intact-context entry ids excluding the diagnosed record "
                       "and the dependent question's evidence records",
    }
    (out / "materialize_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=1))
    return 0


# --------------------------------------------------------------------------
# Phase 2: evaluation (hosted or local), resumable
# --------------------------------------------------------------------------

_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def eval_unit(pair: dict[str, Any], ctx_hash: str, entries: list[dict[str, Any]],
              args: argparse.Namespace, client: Any) -> dict[str, Any]:
    key = f"{pair['record_id']}|{pair['qid']}|{ctx_hash[:16]}"
    passes = []
    for pass_index in (1, 2):
        if args.backend == "local":
            from experiments import local_two_pass as ltp
            res = ltp.reader_judge_pass(pair["question"], pair["gold"], entries, client,
                                        pass_index, seed_key=f"e2e|{key}", judge_attempts=args.judge_attempts)
        else:
            res = core.run_reader_judge_pass(pair["question"], pair["gold"], entries, client, args, pass_index)
        passes.append(res)
    ok = all(p.get("status") == "ok" and p.get("correct") is not None for p in passes)
    return {
        "key": key,
        "record_id": pair["record_id"],
        "qid": pair["qid"],
        "context_hash": ctx_hash,
        "status": "ok" if ok else "error",
        "two_pass_correct": bool(passes[0].get("correct") and passes[1].get("correct")) if ok else None,
        "pass_correct": [p.get("correct") for p in passes],
        "passes": passes,
    }


def run_eval(args: argparse.Namespace) -> int:
    rows = read_jsonl(args.out / "contexts.jsonl")
    state_dir = args.out / ("state_local" if args.backend == "local" else "state")
    state_dir.mkdir(parents=True, exist_ok=True)

    units: dict[str, tuple[dict[str, Any], str, list[dict[str, Any]]]] = {}
    for pair in rows:
        for cond in CONDITIONS:
            h = pair["context_hashes"][cond]
            key = f"{pair['record_id']}|{pair['qid']}|{h[:16]}"
            if key not in units:
                units[key] = (pair, h, pair["contexts"][cond])

    pending = []
    for key, (pair, h, entries) in sorted(units.items()):
        sp = state_dir / (sanitize(key) + ".json")
        if sp.exists():
            try:
                rec = json.loads(sp.read_text(encoding="utf-8"))
                if rec.get("status") == "ok":
                    continue
            except Exception:
                pass
            sp.unlink()  # purge stale error state on re-entry
        pending.append((key, pair, h, entries))
    log(f"distinct evaluations: {len(units)}; pending: {len(pending)}")

    if pending:
        if args.backend == "local":
            from experiments import local_two_pass as ltp
            client: Any = ltp.LocalClient(timeout=args.timeout, retries=args.network_retries)
        else:
            client = core.ChatClient(args)
        done = 0

        def work(item):
            key, pair, h, entries = item
            rec = eval_unit(pair, h, entries, args, client)
            (state_dir / (sanitize(key) + ".json")).write_text(
                json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
            return rec["status"]

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for status in ex.map(work, pending):
                done += 1
                if done % 10 == 0 or done == len(pending):
                    log(f"e2e-deletion-loss progress {done}/{len(pending)}")

    return summarize(args)


# --------------------------------------------------------------------------
# Phase 3: summary
# --------------------------------------------------------------------------

def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - half) / d, (c + half) / d)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    from math import comb
    tail = sum(comb(n, i) for i in range(0, min(b, c) + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def summarize(args: argparse.Namespace) -> int:
    rows = read_jsonl(args.out / "contexts.jsonl")
    manifest = json.loads((args.out / "materialize_manifest.json").read_text(encoding="utf-8"))
    state_dir = args.out / ("state_local" if args.backend == "local" else "state")
    states: dict[str, dict[str, Any]] = {}
    for sp in state_dir.glob("*.json"):
        try:
            rec = json.loads(sp.read_text(encoding="utf-8"))
            if rec.get("status") == "ok":
                states[rec["key"]] = rec
        except Exception:
            continue

    def outcome(pair: dict[str, Any], cond: str) -> bool | None:
        h = pair["context_hashes"][cond]
        rec = states.get(f"{pair['record_id']}|{pair['qid']}|{h[:16]}")
        return None if rec is None else rec["two_pass_correct"]

    complete = [p for p in rows if all(outcome(p, c) is not None for c in CONDITIONS)]
    headline = [p for p in complete if not p["is_abstention"]]
    abstention = [p for p in complete if p["is_abstention"]]

    def acc(pairs: list[dict[str, Any]], cond: str) -> float | None:
        return (sum(outcome(p, cond) for p in pairs) / len(pairs)) if pairs else None

    def paired(pairs: list[dict[str, Any]], cond: str) -> dict[str, Any]:
        b = sum(1 for p in pairs if outcome(p, "intact") and not outcome(p, cond))     # lost
        c = sum(1 for p in pairs if not outcome(p, "intact") and outcome(p, cond))     # gained
        # record-cluster bootstrap on the accuracy difference
        by_rec: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p in pairs:
            by_rec[p["record_id"]].append(p)
        recs = sorted(by_rec)
        rng = random.Random(20260716)
        diffs = []
        for _ in range(10000):
            sample = [by_rec[recs[rng.randrange(len(recs))]] for _ in recs]
            flat = [p for grp in sample for p in grp]
            if not flat:
                continue
            diffs.append(sum(outcome(p, cond) for p in flat) / len(flat)
                         - sum(outcome(p, "intact") for p in flat) / len(flat))
        diffs.sort()
        ci = ([diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1]] if diffs else [None, None])
        return {"lost_b": b, "gained_c": c, "mcnemar_exact_p": mcnemar_exact(b, c),
                "diff_pts": (acc(pairs, cond) - acc(pairs, "intact")) * 100 if pairs else None,
                "diff_ci95_pts": [ci[0] * 100 if ci[0] is not None else None,
                                  ci[1] * 100 if ci[1] is not None else None]}

    def block(pairs: list[dict[str, Any]], label: str) -> dict[str, Any]:
        out = {"label": label, "n_pairs": len(pairs),
               "n_records": len({p["record_id"] for p in pairs})}
        for cond in CONDITIONS:
            k = sum(bool(outcome(p, cond)) for p in pairs)
            lo, hi = wilson(k, len(pairs))
            out[f"acc_{cond}"] = {"k": k, "n": len(pairs),
                                  "pct": 100 * k / len(pairs) if pairs else None,
                                  "wilson95_pct": [100 * lo, 100 * hi]}
        out["delete_diag_vs_intact"] = paired(pairs, "delete_diag")
        out["delete_random_vs_intact"] = paired(pairs, "delete_random")
        return out

    # per-record end-to-end expected loss over ALL diagnosed LoCoMo records
    edges = read_jsonl(EDGES)
    all_loco_records = sorted({str(e["confuser_id"]) for e in edges if e["dataset"] == "LoCoMo"})
    loss_by_record = {r: 0 for r in all_loco_records}
    for p in headline:
        loss_by_record[p["record_id"]] += int(bool(outcome(p, "intact")) and not outcome(p, "delete_diag"))
    net_by_record = {r: 0 for r in all_loco_records}
    for p in headline:
        net_by_record[p["record_id"]] += int(bool(outcome(p, "intact")) and not outcome(p, "delete_diag"))
        net_by_record[p["record_id"]] -= int(not outcome(p, "intact") and bool(outcome(p, "delete_diag")))

    report = {
        "protocol_version": PROTOCOL_VERSION,
        "backend": args.backend,
        "reader_model": (os.environ.get("CCG_LOCAL_READER_MODEL", "Qwen/Qwen3-8B")
                          if args.backend == "local" else args.reader_model),
        "judge_model": (os.environ.get("CCG_LOCAL_JUDGE_MODEL", "mistralai/Ministral-8B-Instruct-2410")
                         if args.backend == "local" else args.judge_model),
        "materialize_manifest": manifest,
        "n_pairs_total": len(rows),
        "n_pairs_complete": len(complete),
        "headline_non_abstention": block(headline, "non-abstention dependent pairs"),
        "abstention_pairs": block(abstention, "abstention (adversarial) dependent pairs") if abstention else None,
        "subgroups": {
            "sole_evidence": block([p for p in headline if p["sole_evidence"]], "sole evidence"),
            "redundant_evidence": block([p for p in headline if not p["sole_evidence"]], "redundant evidence"),
            "evidence_lost": block([p for p in headline if p["evidence_lost_delete_diag"]], "all evidence gone after deletion"),
            "evidence_retained": block([p for p in headline if not p["evidence_lost_delete_diag"]], "some evidence still retrieved"),
        },
        "retrieval_decomposition": {
            "diag_record_retrieved_for_dependent_q": sum(p["diag_in_intact"] for p in complete),
            "context_changed_delete_diag": sum(p["context_changed_delete_diag"] for p in complete),
            "context_changed_delete_random": sum(p["context_changed_delete_random"] for p in complete),
            "evidence_lost_delete_diag": sum(p["evidence_lost_delete_diag"] for p in complete),
        },
        "per_deletion_expected_loss": {
            "denominator_records": len(all_loco_records),
            "note": "mean over ALL diagnosed LoCoMo records (zero-reuse records contribute 0); "
                    "non-abstention dependent questions only",
            "mean_lost_answers_per_deleted_record": sum(loss_by_record.values()) / len(all_loco_records),
            "mean_net_lost_answers_per_deleted_record": sum(net_by_record.values()) / len(all_loco_records),
            "records_with_any_loss": sum(v > 0 for v in loss_by_record.values()),
            "loss_histogram": dict(Counter(loss_by_record.values())),
        },
        "structural_reuse": manifest["structural_reuse"],
        "api_key_persisted": False,
    }
    out_path = args.out / ("report_local.json" if args.backend == "local" else "report.json")
    out_path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("n_pairs_complete", "headline_non_abstention",
                                             "per_deletion_expected_loss")}, indent=1))
    incomplete = len(rows) - len(complete)
    if incomplete and not args.summarize_only:
        print(f"INCOMPLETE: {incomplete} pairs missing evaluations", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "results/experiments/e2e_deletion_loss_v1")
    p.add_argument("--backend", choices=("hosted", "local"), default="hosted")
    p.add_argument("--materialize-only", action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--reader-model", default="gemini-2.5-flash")
    p.add_argument("--judge-model", default="gpt-5-nano")
    p.add_argument("--judge-attempts", type=int, default=2)
    p.add_argument("--network-retries", type=int, default=6)
    p.add_argument("--timeout", type=int, default=240)
    p.add_argument("--base-url", default=core.DEFAULT_BASE_URL)
    p.add_argument("--proxy", default=os.environ.get("https_proxy") or "")
    args = p.parse_args()
    if args.materialize_only:
        return materialize(args)
    if args.summarize_only:
        return summarize(args)
    return run_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())
