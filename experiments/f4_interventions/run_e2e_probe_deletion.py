#!/usr/bin/env python3
"""End-to-end deletion loss on the frozen 180-probe cohort (all three corpora).

The primary end-to-end deletion cost is
measured on a single reuse-bearing corpus (LoCoMo benchmark reuse, 81
dependent pairs) because LongMemEval has structurally zero benchmark reuse.
This driver adds a second reuse-bearing evaluation as a
CONTROLLED CONSTRUCTED REUSE STORE: the dependent questions are the frozen
180-case natural preservation-probe cohort of
hosted_core.py -- one probe question per diagnosed
record, generated from that record alone, answerability-validated, and
hash-locked in a prior revision (cohort identity sha256 pinned), i.e. frozen
before this experiment was designed.  Each probe stands in for the future
traffic a reused store exists to serve; unlike the paper's conditional
preservation probes, every condition here reruns the FULL deployed pipeline:

  hybrid BM25+BGE-M3 retrieval over the (edited) store, top-50 context,
  timestamp display order, two paired reader passes, LLM judge,

under three store conditions per case:

  intact         the store as deployed;
  delete_diag    the diagnosed record removed BEFORE retrieval, with BM25
                 corpus statistics and the dense candidate pool recomputed
                 exactly on the edited store;
  delete_random  seeded control: one intact-retrieved record that is not the
                 diagnosed record is removed instead.

Because LongMemEval-S holds 296k records and LongMemEval-M 2.7M, the edited
stores are realized as exact O(1) deletion deltas over the base indexes
rather than full rebuilds: removing one document changes BM25's n_docs, the
per-term document frequencies (by the removed document's distinct terms),
avgdl, and the candidate document set; dense embeddings of the remaining
documents are unchanged, so exclusion from the haystack mask suffices; RRF
re-ranks the filtered lists identically.  --verify-delta checks the delta
path against literal index rebuilds (bit-identical retrieved contexts) on
sampled cases of every dataset.

The LoCoMo slice doubles as a validation of the constructed-probe design:
the same corpus carries the benchmark-reuse end-to-end measurement
(run_e2e_deletion_loss.py), so probe-based and benchmark-reuse estimates of
diagnosed-deletion loss can be compared on one store.

Phases:
  --materialize-only   deterministic retrieval; freezes every context to
                       contexts.jsonl before any reader output is observed
                       (query embedding needs the configured GPU).
  (default)            evaluates all frozen contexts with the requested
                       backend, resumable via one state file per distinct
                       (case, context); identical contexts across conditions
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
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core

PROTOCOL_VERSION = "e2e-probe-deletion-v1"
CONDITIONS = ("intact", "delete_diag", "delete_random")
CONTEXT_FIELDS = (
    "entry_id", "text", "timestamp", "session_id", "round_id", "chunk_idx",
    "question_id", "retrieval_score",
)
TOP_K = 50
DATASET_ORDER = ("locomo", "longmemeval", "longmemeval_m")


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
# Exact deletion-delta retrieval
# --------------------------------------------------------------------------

class DeltaStore:
    """Exact top-K hybrid retrieval over the base store minus one record."""

    def __init__(self, retriever: Any) -> None:
        self.base = retriever
        self.total_doc_len = sum(retriever.bm25.doc_lens)  # exact integer sum
        self.idx_by_entry_id = {
            str(e.get("entry_id")): i for i, e in enumerate(retriever.bm25.entries)
        }
        self._qvec_cache: dict[str, Any] = {}

    def _qvec(self, query: str):
        if query not in self._qvec_cache:
            self._qvec_cache[query] = self.base.dense.embedder.encode([query])[0]
        return self._qvec_cache[query]

    def _bm25_search(self, haystack_id: str, query: str, drop_idx: int | None, top_k: int):
        from src.retrieve.bm25 import tokenize

        index = self.base.bm25
        query_terms = tokenize(query)
        if drop_idx is None:
            n_docs = len(index.entries)
            avgdl = index.avgdl
            drop_tf: dict[str, int] = {}
        else:
            n_docs = len(index.entries) - 1
            avgdl = ((self.total_doc_len - index.doc_lens[drop_idx]) / n_docs) if n_docs else 0.0
            drop_tf = index.term_freqs[drop_idx]

        def score_doc(doc_idx: int) -> float:
            score = 0.0
            if n_docs == 0:
                return score
            tf = index.term_freqs[doc_idx]
            doc_len = index.doc_lens[doc_idx] or 1
            for term in query_terms:
                freq = tf.get(term, 0)
                if not freq:
                    continue
                df = index.doc_freqs.get(term, 0) - (1 if term in drop_tf else 0)
                idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + index.k1 * (1 - index.b + index.b * doc_len / (avgdl or 1))
                score += idf * freq * (index.k1 + 1) / denom
            return score

        scored = [
            (index.entries[doc_idx], score_doc(doc_idx))
            for doc_idx in index.docs_by_haystack.get(str(haystack_id), [])
            if doc_idx != drop_idx
        ]
        scored.sort(key=lambda item: (-item[1], str(item[0].get("entry_id", ""))))
        return scored[:top_k]

    def _dense_search(self, haystack_id: str, query: str, drop_entry_id: str | None, top_k: int):
        index = self.base.dense
        if not index.entries:
            return []
        q_vec = self._qvec(query)
        mask = [
            idx for idx, entry in enumerate(index.entries)
            if str(entry.get("question_id")) == str(haystack_id)
            and (drop_entry_id is None or str(entry.get("entry_id")) != drop_entry_id)
        ]
        if not mask:
            return []
        scores = index.embeddings[mask] @ q_vec
        scored = [
            (index.entries[mask[idx]], float(scores[idx]))
            for idx in range(len(mask))
            if not math.isnan(float(scores[idx]))
        ]
        scored.sort(key=lambda item: (-item[1], str(item[0].get("entry_id", ""))))
        return scored[:top_k]

    def retrieve(self, question_id: str, query: str, drop_entry_id: str | None) -> list[dict[str, Any]]:
        base = self.base
        haystack_id = base._haystack_for(question_id)
        drop_idx = None
        if drop_entry_id is not None:
            if drop_entry_id not in self.idx_by_entry_id:
                raise RuntimeError(f"record {drop_entry_id!r} missing from store")
            drop_idx = self.idx_by_entry_id[drop_entry_id]
        dense_results = self._dense_search(haystack_id, query, drop_entry_id, base.dense_top_k)
        bm25_results = self._bm25_search(haystack_id, query, drop_idx, base.bm25_top_k)
        scores: dict[str, float] = {}
        entries: dict[str, dict[str, Any]] = {}
        for results in (dense_results, bm25_results):
            for rank, (entry, _) in enumerate(results, 1):
                entry_id = str(entry["entry_id"])
                entries[entry_id] = entry
                scores[entry_id] = scores.get(entry_id, 0.0) + 1.0 / (base.rrf_k + rank)
        ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:TOP_K]
        output: list[dict[str, Any]] = []
        for entry_id, score in ordered:
            row = dict(entries[entry_id])
            row["retrieval_score"] = score
            output.append(row)
        return output


def rebuild_retrieve_without(base: Any, dataset_key: str, question_id: str, query: str,
                             drop_entry_id: str) -> list[dict[str, Any]]:
    """Literal filtered-index rebuild (the run_e2e_deletion_loss.py path)."""
    import numpy as np

    from src.retrieve.bm25 import BM25Index, tokenize
    from src.retrieve.dense import DenseIndex
    from src.retrieve.hybrid import HybridRetriever
    from collections import Counter

    entries = base.dense.entries
    idx_by_entry_id = {str(e.get("entry_id")): i for i, e in enumerate(entries)}
    drop = idx_by_entry_id[drop_entry_id]
    kept = [i for i in range(len(entries)) if i != drop]
    entries_f = [entries[i] for i in kept]
    emb_f = base.dense.embeddings[np.array(kept, dtype=np.int64)]
    dense_f = DenseIndex(dataset_key, entries_f, emb_f, base.dense.embedder)

    docs_by_haystack: dict[str, list[int]] = defaultdict(list)
    term_freqs: list[Any] = []
    doc_lens: list[int] = []
    doc_freqs: Counter[str] = Counter()
    for idx, entry in enumerate(entries_f):
        docs_by_haystack[str(entry.get("question_id"))].append(idx)
        tokens = tokenize(str(entry.get("text", "")))
        tf = Counter(tokens)
        term_freqs.append(tf)
        doc_lens.append(len(tokens))
        doc_freqs.update(tf.keys())
    avgdl = sum(doc_lens) / len(doc_lens) if doc_lens else 0.0
    bm25_f = BM25Index(dataset_key, entries_f, dict(docs_by_haystack), term_freqs, doc_lens,
                       dict(doc_freqs), avgdl)
    view = HybridRetriever(dataset=dataset_key, dense=dense_f, bm25=bm25_f, queries=base.queries)
    view.top_k = TOP_K
    return view.retrieve(question_id, query, top_k=TOP_K)


# --------------------------------------------------------------------------
# Phase 1: materialize frozen contexts
# --------------------------------------------------------------------------

def materialize(args: argparse.Namespace) -> int:
    import transformers.utils as _tu
    import transformers.utils.import_utils as _tiu
    if hasattr(_tiu.is_torchvision_available, "cache_clear"):
        _tiu.is_torchvision_available.cache_clear()
    _tiu.is_torchvision_available = lambda: False
    _tu.is_torchvision_available = lambda: False

    from src.retrieve.hybrid import HybridRetriever

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    cases, cohort_summary = core.build_frozen_cohort()
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        by_dataset[case["dataset"]].append(case)
    print(f"frozen probe cohort: {len(cases)} cases; per dataset "
          f"{ {k: len(v) for k, v in sorted(by_dataset.items())} }")

    def strip(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{f: r.get(f) for f in CONTEXT_FIELDS} for r in rows]

    rows_out: list[dict[str, Any]] = []
    verify_report: list[dict[str, Any]] = []
    store_hashes: dict[str, str] = {}
    for dataset_key in DATASET_ORDER:
        subset = by_dataset.get(dataset_key, [])
        if not subset:
            continue
        print(f"loading retrieval indexes for {dataset_key} ({len(subset)} cases) ...")
        base = HybridRetriever.from_dataset(dataset_key)
        base.top_k = TOP_K
        store_hashes[dataset_key] = sha256_file(ROOT / "data" / dataset_key / "processed" / "store.jsonl")
        delta = DeltaStore(base)
        verify_budget = args.verify_delta
        for n, case in enumerate(sorted(subset, key=lambda c: c["key"]), 1):
            record, qid, question = case["confuser_id"], case["qid"], case["question"]
            if str(qid) not in base.queries:
                raise RuntimeError(f"diagnosing qid {qid!r} missing from {dataset_key} queries.json")
            if record not in delta.idx_by_entry_id:
                raise RuntimeError(f"diagnosed record {record!r} missing from {dataset_key} store")
            intact = strip(delta.retrieve(qid, question, None))
            deleted = strip(delta.retrieve(qid, question, record))
            intact_ids = [str(r["entry_id"]) for r in intact]
            rng = random.Random(f"{PROTOCOL_VERSION}|{record}|{case['key']}")
            candidates = [i for i in intact_ids if i != record]
            random_record = rng.choice(candidates) if candidates else None
            deleted_rnd = strip(delta.retrieve(qid, question, random_record)) if random_record else intact

            if verify_budget > 0:
                mismatches = []
                for label, drop_id, got in (("delete_diag", record, deleted),
                                            ("delete_random", random_record, deleted_rnd)):
                    if drop_id is None:
                        continue
                    ref = strip(rebuild_retrieve_without(base, dataset_key, qid, question, drop_id))
                    if [r["entry_id"] for r in ref] != [r["entry_id"] for r in got]:
                        mismatches.append(label)
                verify_report.append({
                    "dataset": dataset_key, "key": case["key"], "mismatches": mismatches,
                })
                if mismatches:
                    raise RuntimeError(f"delta-vs-rebuild mismatch on {case['key']}: {mismatches}")
                verify_budget -= 1
                print(f"  verified delta==rebuild for {case['key']}")

            deleted_ids = [str(r["entry_id"]) for r in deleted]
            rnd_ids = [str(r["entry_id"]) for r in deleted_rnd]
            rows_out.append({
                "key": case["key"],
                "dataset": dataset_key,
                "dataset_name": case["dataset_name"],
                "record_id": record,
                "qid": qid,
                "question": question,
                "gold": case["gold"],
                "diagnosis_K": case["diagnosis_K"],
                "random_record_id": random_record,
                "diag_in_intact": record in intact_ids,
                "diag_in_delete_random": record in rnd_ids,
                "context_changed_delete_diag": intact_ids != deleted_ids,
                "context_changed_delete_random": intact_ids != rnd_ids,
                "contexts": {"intact": intact, "delete_diag": deleted, "delete_random": deleted_rnd},
                "context_hashes": {
                    "intact": context_ids_hash(intact),
                    "delete_diag": context_ids_hash(deleted),
                    "delete_random": context_ids_hash(deleted_rnd),
                },
            })
            if n % 10 == 0 or n == len(subset):
                print(f"  materialized {n}/{len(subset)} ({dataset_key})")
        del base, delta

    ctx_path = out / "contexts.jsonl"
    with ctx_path.open("w", encoding="utf-8") as fh:
        for row in rows_out:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "cohort": cohort_summary,
        "store_sha256": store_hashes,
        "contexts_sha256": sha256_file(ctx_path),
        "top_k": TOP_K,
        "n_cases": len(rows_out),
        "per_dataset": {k: len(v) for k, v in sorted(by_dataset.items())},
        "retrieval": "HybridRetriever (BM25 top-50 + BGE-M3 top-50, RRF k=60); edited-store "
                     "conditions apply an exact single-record deletion delta (BM25 n_docs, "
                     "per-term document frequencies, avgdl, candidate sets, and the dense "
                     "mask all recomputed for the edited store), verified against literal "
                     "index rebuilds",
        "delta_verification": verify_report,
        "random_rule": "seeded rng over intact-context entry ids excluding the diagnosed "
                       "record (the probe's sole mapped evidence by construction)",
    }
    (out / "materialize_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("delta_verification",)}, indent=1))
    return 0


# --------------------------------------------------------------------------
# Phase 2: evaluation (hosted or local), resumable
# --------------------------------------------------------------------------

_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def eval_unit(row: dict[str, Any], ctx_hash: str, entries: list[dict[str, Any]],
              args: argparse.Namespace, client: Any) -> dict[str, Any]:
    key = f"{row['key']}|{ctx_hash[:16]}"
    passes = []
    for pass_index in (1, 2):
        if args.backend == "local":
            from experiments import local_two_pass as ltp
            res = ltp.reader_judge_pass(row["question"], row["gold"], entries, client,
                                        pass_index, seed_key=f"e2ep|{key}",
                                        judge_attempts=args.judge_attempts)
        else:
            res = core.run_reader_judge_pass(row["question"], row["gold"], entries, client, args, pass_index)
        passes.append(res)
    ok = all(p.get("status") == "ok" and p.get("correct") is not None for p in passes)
    return {
        "key": key,
        "case_key": row["key"],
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
    for row in rows:
        for cond in CONDITIONS:
            h = row["context_hashes"][cond]
            key = f"{row['key']}|{h[:16]}"
            if key not in units:
                units[key] = (row, h, row["contexts"][cond])

    pending = []
    for key, (row, h, entries) in sorted(units.items()):
        sp = state_dir / (sanitize(key) + ".json")
        if sp.exists():
            try:
                rec = json.loads(sp.read_text(encoding="utf-8"))
                if rec.get("status") == "ok":
                    continue
            except Exception:
                pass
            sp.unlink()
        pending.append((key, row, h, entries))
    log(f"distinct evaluations: {len(units)}; pending: {len(pending)}")

    if pending:
        if args.backend == "local":
            from experiments import local_two_pass as ltp
            client: Any = ltp.LocalClient(timeout=args.timeout, retries=args.network_retries)
        else:
            client = core.ChatClient(args)
        done = 0

        def work(item):
            key, row, h, entries = item
            rec = eval_unit(row, h, entries, args, client)
            (state_dir / (sanitize(key) + ".json")).write_text(
                json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
            return rec["status"]

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for status in ex.map(work, pending):
                done += 1
                if done % 10 == 0 or done == len(pending):
                    log(f"e2e-probe-deletion progress {done}/{len(pending)}")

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

    def outcome(row: dict[str, Any], cond: str) -> bool | None:
        h = row["context_hashes"][cond]
        rec = states.get(f"{row['key']}|{h[:16]}")
        return None if rec is None else rec["two_pass_correct"]

    complete = [r for r in rows if all(outcome(r, c) is not None for c in CONDITIONS)]

    def cluster_of(row: dict[str, Any]) -> str:
        return f"{row['dataset']}|{row['qid']}"

    def block(cases: list[dict[str, Any]], label: str) -> dict[str, Any]:
        out: dict[str, Any] = {"label": label, "n_cases": len(cases),
                               "n_records": len({r["record_id"] for r in cases}),
                               "n_clusters": len({cluster_of(r) for r in cases})}
        for cond in CONDITIONS:
            k = sum(bool(outcome(r, cond)) for r in cases)
            lo, hi = wilson(k, len(cases))
            out[f"acc_{cond}"] = {"k": k, "n": len(cases), "pct": 100 * k / len(cases) if cases else None,
                                  "wilson95_pct": [100 * lo, 100 * hi]}
        for cond in ("delete_diag", "delete_random"):
            b = sum(1 for r in cases if outcome(r, "intact") and not outcome(r, cond))
            c = sum(1 for r in cases if not outcome(r, "intact") and outcome(r, cond))
            by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in cases:
                by_cluster[cluster_of(r)].append(r)
            clusters = sorted(by_cluster)
            rng = random.Random(20260716)
            diffs = []
            for _ in range(10000):
                sample = [by_cluster[clusters[rng.randrange(len(clusters))]] for _ in clusters]
                flat = [r for grp in sample for r in grp]
                if not flat:
                    continue
                d = (sum(bool(outcome(r, cond)) for r in flat) -
                     sum(bool(outcome(r, "intact")) for r in flat)) / len(flat)
                diffs.append(100 * d)
            diffs.sort()
            ci = [diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs))]] if diffs else [None, None]
            out[f"{cond}_vs_intact"] = {
                "lost_b": b, "gained_c": c, "mcnemar_exact_p": mcnemar_exact(b, c),
                "diff_pts": (out[f"acc_{cond}"]["pct"] or 0) - (out["acc_intact"]["pct"] or 0),
                "diff_ci95_pts_cluster_bootstrap": ci,
            }
        return out

    report: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "backend": args.backend,
        "reader_model": (os.environ.get("CCG_LOCAL_READER_MODEL", "Qwen/Qwen3-8B")
                         if args.backend == "local" else args.reader_model),
        "judge_model": (os.environ.get("CCG_LOCAL_JUDGE_MODEL", "mistralai/Ministral-8B-Instruct-2410")
                        if args.backend == "local" else args.judge_model),
        "materialize_manifest": {k: v for k, v in manifest.items() if k != "delta_verification"},
        "n_cases_total": len(rows),
        "n_cases_complete": len(complete),
        "pooled": block(complete, "all three corpora, frozen probe cohort"),
        "per_dataset": {},
        "retrieval_decomposition": {
            "diag_record_retrieved_intact": sum(1 for r in complete if r["diag_in_intact"]),
            "context_changed_delete_diag": sum(1 for r in complete if r["context_changed_delete_diag"]),
            "context_changed_delete_random": sum(1 for r in complete if r["context_changed_delete_random"]),
        },
        "api_key_persisted": False,
    }
    for name in ("LoCoMo", "LongMemEval-S", "LongMemEval-M"):
        subset = [r for r in complete if r["dataset_name"] == name]
        if subset:
            report["per_dataset"][name] = block(subset, name)
    out_path = args.out / ("report_local.json" if args.backend == "local" else "report.json")
    out_path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("n_cases_total", "n_cases_complete", "pooled")}, indent=1))
    print(f"report written to {out_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "results/experiments/e2e_probe_deletion_v1")
    ap.add_argument("--materialize-only", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--verify-delta", type=int, default=0,
                    help="verify the deletion delta against a literal rebuild on the first N cases per dataset")
    ap.add_argument("--backend", choices=("hosted", "local"), default="hosted")
    ap.add_argument("--reader-model", default="gemini-2.5-flash")
    ap.add_argument("--judge-model", default="gpt-5-nano")
    ap.add_argument("--base-url", default=core.DEFAULT_BASE_URL)
    ap.add_argument("--proxy", default=os.environ.get("https_proxy") or "")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--network-retries", type=int, default=6)
    ap.add_argument("--judge-attempts", type=int, default=2)
    args = ap.parse_args()

    if args.materialize_only:
        return materialize(args)
    if args.summarize_only:
        return summarize(args)
    if not (args.out / "contexts.jsonl").exists():
        raise SystemExit("contexts.jsonl missing; run --materialize-only first")
    return run_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())
