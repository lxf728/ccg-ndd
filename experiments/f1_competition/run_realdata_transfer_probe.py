#!/usr/bin/env python3
"""Real-data transfer probe: does the competition mechanism and the
reuse-driven deletion risk transfer to a human-written corpus with genuine,
non-machine-generated cross-question evidence reuse?

Corpus: HotpotQA distractor dev (Yang et al. 2018) -- crowdworker-written
questions over real Wikipedia paragraphs, with human-annotated supporting
facts.  Unlike the two simulated-conversation benchmark stores, the store
here is human-written text and the SAME record is gold evidence for many
different human-written questions (genuine reuse), which is exactly the
structure the deletion findings depend on.  This is deliberately NOT a
conversational memory store; the probe tests mechanism transfer, not
prevalence generalization.

Design (mirrors the paper's protocols on the seeded open chain):
  arms per sampled question (two seeded passes each, CRC32 convention):
    evidence_only   the two gold paragraphs alone            (capability gate)
    retrieved       hybrid top-20 over the full store        (natural rate)
    neighbors       2 golds at fixed slots 3/7 + top-8 non-gold retrieved
    unrelated       2 golds at the SAME slots + 8 budget-matched unrelated
                    paragraphs (never retrieved in this query's top-50 and
                    sharing no content words with question or gold answer)
  competition increment = acc(unrelated) - acc(neighbors), exact McNemar --
  the matched-budget F1 contrast: slot count, evidence positions, and
  per-slot budget frozen; only non-evidence slot CONTENT varies.

Preregistered extension (EXTENSION_PREREG.md, declared before any new call;
still exploratory, outside the confirmatory ledger):
  * the sample grows 420 -> 1680 questions under the identical protocol
    (the deterministic sampler keeps the original 420 as an exact prefix;
    their frozen verdicts are reused, never recomputed);
  * two near-twin arms on every sampled question test the POSITIVE
    competition effect on human-written text -- the store-side analogue of
    the constructed suite's near-twin confusers:
    twins           2 golds at slots 3/7 + the top-8 store paragraphs by
                    max BGE-M3 cosine to either gold paragraph (golds
                    excluded; overlap with retrieved neighbors recorded)
    unrelated_twin  2 golds at the SAME slots + 8 unrelated paragraphs
                    budget-matched to the twins (same rule as `unrelated`)
  twin competition increment = acc(unrelated_twin) - acc(twins), exact
  McNemar over capability-ok cases; combined and extension-only cohorts
  are reported separately for every contrast.

  deletion phase (per sampled reused record R with a dependent question q,
  both capability-gated): end-to-end retrieval over the exactly edited store
    intact / delete-R / delete-random (a non-gold record from q's intact
    top-20), BM25 statistics and the dense candidate pool recomputed exactly
    on the edited store; two seeded passes per condition.

Chain: Qwen3-8B reader (temperature 0.7 / top-p 0.8, thinking off, per-call
CRC32 seeds) + Ministral-8B judge (greedy) -- the paper's open-chain
convention; prompts are byte-identical to the natural pipeline except that
the reader system prompt says "records" instead of "conversation logs"
(disclosed; Wikipedia paragraphs are not conversation logs).

Phases: --phase prepare | embed | run | deletion | summarize (resume-safe).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import sys
import threading
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core
from experiments import local_two_pass as local

VERSION = "realdata-transfer-probe-v1"
DATA_DIR = ROOT / "data/hotpotqa"
RAW_JSON = DATA_DIR / "hotpot_dev_distractor_v1.json"
STORE_JSONL = DATA_DIR / "store.jsonl"
EMB_NPY = DATA_DIR / "store_bge_m3.npy"
EMB_IDS = DATA_DIR / "store_bge_m3_ids.json"
DEFAULT_OUT = ROOT / "results/experiments/realdata_transfer_probe"
RAW_PARQUET = DATA_DIR / "validation-00000-of-00001.parquet"
HOTPOT_URLS = (
    "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet",
    "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json",
)
PROXY = os.environ.get("https_proxy", "")

# The natural pipeline's reader system prompt verbatim, with the single
# disclosed substitution "conversation logs" -> "records".
READER_SYS = core.READER_SYS.replace("conversation logs", "records")
READER_USR = core.READER_USR
JUDGE_PROMPT = core.JUDGE_PROMPT

SEED = 13
TOP_K = 20
FUSE_TOP = 50
# Preregistered extension: 420 -> 1680 under the identical protocol; the
# deterministic sampler keeps the original 420 as an exact prefix, and the
# report splits every contrast by cohort (original / extension_only).
N_QUESTIONS = 1680
ORIGINAL_N_QUESTIONS = 420
N_TWINS = 8
N_DELETION_PAIRS = 120
EVIDENCE_SLOTS = (2, 6)  # 0-indexed slots 3 and 7 of a 10-slot context
N_SLOTS = 10

STOPWORDS = set(
    "the a an and or of to in on for with by at from as is are was were be been being "
    "that this these those it its his her their our your my which who whom whose what "
    "when where why how not no nor but if then than so such do does did done have has "
    "had having will would can could should may might must about into over under between".split()
)


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in STOPWORDS}


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


# ---------------------------------------------------------------- prepare
def parquet_to_rows(path: Path) -> list[dict[str, Any]]:
    """Convert the HF parquet schema back to the official HotpotQA dict shape."""
    import pyarrow.parquet as pq

    table = pq.read_table(path).to_pylist()
    rows = []
    for rec in table:
        ctx = rec["context"]
        sf = rec["supporting_facts"]
        rows.append(
            {
                "_id": rec["id"],
                "question": rec["question"],
                "answer": rec["answer"],
                "type": rec.get("type"),
                "level": rec.get("level"),
                "context": [[t, list(s)] for t, s in zip(ctx["title"], ctx["sentences"])],
                "supporting_facts": [[t, int(i)] for t, i in zip(sf["title"], sf["sent_id"])],
            }
        )
    return rows


def download_raw() -> None:
    if RAW_JSON.exists() and RAW_JSON.stat().st_size > 10_000_000:
        core.log(f"raw file present: {RAW_JSON}")
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": PROXY, "https": PROXY})
    )
    last = None
    for url in HOTPOT_URLS:
        try:
            core.log(f"downloading {url}")
            target = RAW_PARQUET if url.endswith(".parquet") else RAW_JSON
            request = urllib.request.Request(url, headers={"User-Agent": "ccg-ndd-experiments/1.0"})
            with opener.open(request, timeout=600) as resp, target.open("wb") as fh:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            if target.suffix == ".parquet" and target.stat().st_size > 10_000_000:
                rows = parquet_to_rows(target)
                RAW_JSON.write_text(json.dumps(rows, ensure_ascii=False))
                core.log(f"downloaded parquet -> {len(rows)} rows -> {RAW_JSON}")
                return
            if target == RAW_JSON and target.stat().st_size > 10_000_000:
                core.log(f"downloaded {target.stat().st_size} bytes")
                return
        except Exception as exc:  # try the next mirror
            last = exc
            core.log(f"download failed: {exc}")
    raise RuntimeError(f"could not download HotpotQA: {last}")


def prepare() -> None:
    download_raw()
    rows = json.loads(RAW_JSON.read_text(encoding="utf-8"))
    core.log(f"questions: {len(rows)}")
    store: dict[str, str] = {}
    for row in rows:
        for title, sentences in row["context"]:
            if title not in store:
                store[title] = " ".join(s.strip() for s in sentences).strip()
    entries = [
        {"entry_id": f"hp::{title}", "title": title, "text": f"{title}. {text}"}
        for title, text in sorted(store.items())
    ]
    with STORE_JSONL.open("w", encoding="utf-8") as fh:
        for entry in entries:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    reuse: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        for title in {t for t, _ in row["supporting_facts"]}:
            reuse[title].append(row["_id"])
    reuse_counts = Counter(len(v) for v in reuse.values())
    core.log(
        f"store: {len(entries)} unique paragraphs; gold-title reuse: "
        f"{sum(1 for v in reuse.values() if len(v) >= 2)} titles serve >=2 questions "
        f"(max {max(reuse_counts)} ... distribution head {dict(sorted(reuse_counts.items())[:6])})"
    )
    (DATA_DIR / "reuse_map.json").write_text(
        json.dumps({k: v for k, v in reuse.items()}, ensure_ascii=False)
    )


# ---------------------------------------------------------------- embed
def embed() -> None:
    from sentence_transformers import SentenceTransformer

    entries = load_store()
    model_path = str(ROOT / "models/hub/BAAI--bge-m3")
    core.log(f"loading {model_path}")
    model = SentenceTransformer(model_path, device="cuda:0")
    model.max_seq_length = 512  # paragraphs are short; the 8k default OOMs on a shared GPU
    texts = [e["text"] for e in entries]
    vecs = model.encode(
        texts, batch_size=64, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True
    ).astype(np.float16)
    np.save(EMB_NPY, vecs)
    EMB_IDS.write_text(json.dumps([e["entry_id"] for e in entries]))
    core.log(f"embedded {vecs.shape}")


def load_store() -> list[dict[str, Any]]:
    with STORE_JSONL.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ---------------------------------------------------------------- retrieval
class Bm25:
    def __init__(self, entries: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.ids = [e["entry_id"] for e in entries]
        self.docs = [tokenize(e["text"]) for e in entries]
        self.doc_len = np.array([len(d) for d in self.docs], dtype=np.float32)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, doc in enumerate(self.docs):
            for term, tf in Counter(doc).items():
                self.postings[term].append((i, tf))

    def search(self, query: str, top_n: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        # Exact BM25 over the edited store: N, df, and avgdl all honor the mask.
        alive = mask if mask is not None else np.ones(len(self.ids), dtype=bool)
        n_docs = int(alive.sum())
        avgdl = float(self.doc_len[alive].mean())
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            plist = self.postings.get(term)
            if not plist:
                continue
            df = sum(1 for i, _ in plist if alive[i])
            if df == 0:
                continue
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for i, tf in plist:
                if not alive[i]:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / avgdl)
                scores[i] += idf * tf * (self.k1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]
        return ranked


class Retriever:
    def __init__(self, entries: list[dict[str, Any]]):
        self.entries = entries
        self.by_id = {e["entry_id"]: e for e in entries}
        self.bm25 = Bm25(entries)
        vecs = np.load(EMB_NPY).astype(np.float32)
        ids = json.loads(EMB_IDS.read_text())
        assert ids == [e["entry_id"] for e in entries], "embedding ids out of sync with store"
        self.vecs = vecs
        self.id_to_idx = {e["entry_id"]: i for i, e in enumerate(entries)}
        self._query_cache: dict[str, np.ndarray] = {}
        self._st = None
        self._st_lock = threading.Lock()

    def evidence_twins(self, gold_ids: list[str], n: int) -> list[dict[str, Any]]:
        """Top-n store paragraphs by max cosine to either gold paragraph
        (golds excluded) -- deterministic near twins of the evidence."""
        gold_idx = [self.id_to_idx[g] for g in gold_ids]
        sims = self.vecs @ self.vecs[gold_idx].T  # (store, n_gold)
        best = sims.max(axis=1)
        best[gold_idx] = -1e9
        order = np.argsort(-best, kind="stable")[:n]
        return [self.entries[int(i)] for i in order]

    def _query_vec(self, query: str) -> np.ndarray:
        with self._st_lock:
            if query not in self._query_cache:
                if self._st is None:
                    from sentence_transformers import SentenceTransformer

                    self._st = SentenceTransformer(str(ROOT / "models/hub/BAAI--bge-m3"), device="cuda:0")
                self._query_cache[query] = self._st.encode(
                    [query], convert_to_numpy=True, normalize_embeddings=True
                )[0].astype(np.float32)
            return self._query_cache[query]

    def retrieve(self, query: str, top_k: int, deleted: set[str] | None = None) -> list[dict[str, Any]]:
        mask = np.ones(len(self.entries), dtype=bool)
        if deleted:
            for entry_id in deleted:
                mask[self.bm25.ids.index(entry_id)] = False
        qv = self._query_vec(query)
        sims = self.vecs @ qv
        sims[~mask] = -1e9
        dense_rank = np.argsort(-sims)[:FUSE_TOP]
        bm25_rank = self.bm25.search(query, FUSE_TOP, mask=mask)
        scores: dict[int, float] = defaultdict(float)
        for rank, i in enumerate(dense_rank, 1):
            scores[int(i)] += 1.0 / (60 + rank)
        for rank, (i, _) in enumerate(bm25_rank, 1):
            scores[int(i)] += 1.0 / (60 + rank)
        ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return [self.entries[i] for i, _ in ordered]


# ---------------------------------------------------------------- helpers
def rng_for(*parts: Any) -> np.random.Generator:
    return np.random.default_rng(local.call_seed(VERSION, *parts))


def two_pass(
    client: local.LocalClient, case_key: str, arm: str, question: str, gold: str,
    entries: list[dict[str, Any]],
) -> dict[str, Any]:
    passes = []
    for pass_index in (1, 2):
        seed = local.call_seed(f"{VERSION}|{case_key}|{arm}", pass_index)
        try:
            user = READER_USR.replace("{context}", core.format_context(entries)).replace(
                "{question}", question
            )
            reader = client.chat(
                [{"role": "system", "content": READER_SYS}, {"role": "user", "content": user}],
                model=local.READER_MODEL, seed=seed,
            )
            answer = reader["content"].strip()
            judge_user = (
                JUDGE_PROMPT.replace("{question}", question)
                .replace("{gold}", gold)
                .replace("{answer}", answer)
            )
            verdict = None
            for _ in range(2):
                judge = client.chat([{"role": "user", "content": judge_user}], model=local.JUDGE_MODEL)
                text = judge["content"].strip().upper()
                if "INCORRECT" in text:
                    verdict = False
                    break
                if "CORRECT" in text:
                    verdict = True
                    break
            passes.append({"pass": pass_index, "answer": answer, "correct": verdict,
                           "status": "ok" if verdict is not None else "judge_unparsed"})
        except local.ContextTooLongError:
            passes.append({"pass": pass_index, "status": "too_long", "correct": None})
        except Exception as exc:
            passes.append({"pass": pass_index, "status": "error", "correct": None,
                           "error": f"{type(exc).__name__}: {str(exc)[:400]}"})
    ok = all(p.get("status") == "ok" for p in passes)
    return {
        "arm": arm,
        "status": "ok" if ok else ("too_long" if any(p.get("status") == "too_long" for p in passes) else "error"),
        "correct": all(bool(p["correct"]) for p in passes) if ok else None,
        "passes": passes,
        "context_hash": core.context_hash(entries),
        "n_entries": len(entries),
    }


def pick_unrelated(
    retriever: Retriever, question: str, gold_answer: str, neighbors: list[dict[str, Any]],
    banned_ids: set[str], case_key: str,
) -> list[dict[str, Any]] | None:
    """Budget-matched unrelated records: never in this query's fused top-50,
    no content-word overlap with question or gold, length-matched per slot."""
    q_words = content_words(question) | content_words(gold_answer)
    rng = rng_for(case_key, "unrelated")
    pool_idx = rng.permutation(len(retriever.entries))
    chosen: list[dict[str, Any]] = []
    used: set[str] = set()
    for target in neighbors:
        target_len = len(target["text"])
        best = None
        for i in pool_idx:
            e = retriever.entries[int(i)]
            if e["entry_id"] in banned_ids or e["entry_id"] in used:
                continue
            if abs(len(e["text"]) - target_len) > 0.3 * target_len + 80:
                continue
            if content_words(e["text"]) & q_words:
                continue
            best = e
            break
        if best is None:
            return None
        chosen.append(best)
        used.add(best["entry_id"])
    return chosen


def state_path(out: Path, case_id: str) -> Path:
    sub = out / "state/cases" / case_id[:2]
    sub.mkdir(parents=True, exist_ok=True)
    return sub / f"{case_id}.json"


# ---------------------------------------------------------------- run
def build_cases(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rng = rng_for("sample")
    order = rng.permutation(len(rows))
    picked = []
    for i in order:
        row = rows[int(i)]
        gold_titles = sorted({t for t, _ in row["supporting_facts"]})
        if len(gold_titles) != 2 or not str(row.get("answer", "")).strip():
            continue
        picked.append(row)
        if len(picked) >= N_QUESTIONS:
            break
    return picked


def run_phase(args: argparse.Namespace) -> None:
    rows = json.loads(RAW_JSON.read_text(encoding="utf-8"))
    cases = build_cases(rows)
    entries = load_store()
    retriever = Retriever(entries)
    client = local.LocalClient(timeout=900, retries=4)
    core.log(f"run phase over {len(cases)} sampled questions")

    def one_case(row: dict[str, Any]) -> None:
        case_id = row["_id"]
        path = state_path(args.out, case_id)
        state = core.load_case_state(path) or {
            "case_id": case_id, "version": VERSION, "question": row["question"],
            "gold": row["answer"], "type": row.get("type"), "level": row.get("level"),
            "gold_titles": sorted({t for t, _ in row["supporting_facts"]}), "arms": {},
        }
        gold_ids = [f"hp::{t}" for t in state["gold_titles"]]
        gold_entries = [retriever.by_id[g] for g in gold_ids if g in retriever.by_id]
        if len(gold_entries) != 2:
            state["status"] = "gold_missing"
            core.atomic_write_json(path, state)
            return
        fused50 = retriever.retrieve(row["question"], FUSE_TOP)
        fused_ids = [e["entry_id"] for e in fused50]
        state["evidence_retrieved_top20"] = all(g in fused_ids[:TOP_K] for g in gold_ids)
        state["evidence_retrieved_top50"] = all(g in fused_ids for g in gold_ids)
        neighbors8 = [e for e in fused50 if e["entry_id"] not in gold_ids][:8]
        # frozen 10-slot layout: golds at slots 3 and 7 (0-indexed 2 and 6)
        slots: list[dict[str, Any]] = []
        n_iter = iter(neighbors8)
        for slot in range(N_SLOTS):
            if slot == EVIDENCE_SLOTS[0]:
                slots.append(gold_entries[0])
            elif slot == EVIDENCE_SLOTS[1]:
                slots.append(gold_entries[1])
            else:
                slots.append(next(n_iter))
        unrelated = pick_unrelated(
            retriever, row["question"], row["answer"], neighbors8,
            banned_ids=set(fused_ids) | set(gold_ids), case_key=case_id,
        )
        if unrelated is None:
            state["status"] = "no_unrelated_match"
            core.atomic_write_json(path, state)
            return
        u_iter = iter(unrelated)
        u_slots = [
            gold_entries[0] if s == EVIDENCE_SLOTS[0]
            else gold_entries[1] if s == EVIDENCE_SLOTS[1]
            else next(u_iter)
            for s in range(N_SLOTS)
        ]
        arm_entries = {
            "evidence_only": gold_entries,
            "retrieved": fused50[:TOP_K],
            "neighbors": slots,
            "unrelated": u_slots,
        }
        # Preregistered near-twin arms (EXTENSION_PREREG.md): the same 10-slot
        # layout, but the eight non-evidence slots hold the store's nearest
        # human-written paragraphs to the evidence itself.
        twins = retriever.evidence_twins(gold_ids, N_TWINS)
        twin_ids = [e["entry_id"] for e in twins]
        state["twin_ids"] = twin_ids
        state["twin_overlap_neighbors"] = len(set(twin_ids) & {e["entry_id"] for e in neighbors8})
        state["twin_in_fused50"] = len(set(twin_ids) & set(fused_ids))
        gold_answer = str(row["answer"]).strip().lower()
        state["twin_contains_gold_answer"] = sum(
            1 for e in twins if gold_answer and gold_answer in e["text"].lower()
        )
        t_iter = iter(twins)
        t_slots = [
            gold_entries[0] if s == EVIDENCE_SLOTS[0]
            else gold_entries[1] if s == EVIDENCE_SLOTS[1]
            else next(t_iter)
            for s in range(N_SLOTS)
        ]
        unrelated_twin = pick_unrelated(
            retriever, row["question"], row["answer"], twins,
            banned_ids=set(fused_ids) | set(gold_ids) | set(twin_ids),
            case_key=case_id + "|twin",
        )
        if unrelated_twin is None:
            state["twin_status"] = "no_unrelated_twin_match"
        else:
            ut_iter = iter(unrelated_twin)
            ut_slots = [
                gold_entries[0] if s == EVIDENCE_SLOTS[0]
                else gold_entries[1] if s == EVIDENCE_SLOTS[1]
                else next(ut_iter)
                for s in range(N_SLOTS)
            ]
            arm_entries["twins"] = t_slots
            arm_entries["unrelated_twin"] = ut_slots
        for arm in arm_entries:
            if state["arms"].get(arm, {}).get("status") == "ok":
                continue
            state["arms"][arm] = two_pass(client, case_id, arm, row["question"], row["answer"], arm_entries[arm])
            core.atomic_write_json(path, state)
        state["status"] = "complete" if all(
            state["arms"].get(a, {}).get("status") == "ok" for a in arm_entries
        ) else "partial"
        core.atomic_write_json(path, state)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one_case, row) for row in cases]
        for idx, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            fut.result()
            if idx % 25 == 0 or idx == len(futures):
                core.log(f"transfer run {idx}/{len(futures)}")


# ---------------------------------------------------------------- deletion
def deletion_phase(args: argparse.Namespace) -> None:
    rows = json.loads(RAW_JSON.read_text(encoding="utf-8"))
    by_qid = {row["_id"]: row for row in rows}
    reuse = json.loads((DATA_DIR / "reuse_map.json").read_text())
    entries = load_store()
    retriever = Retriever(entries)
    client = local.LocalClient(timeout=900, retries=4)

    reused = sorted([(t, qids) for t, qids in reuse.items() if len(qids) >= 2])
    rng = rng_for("deletion_sample")
    order = rng.permutation(len(reused))
    pairs: list[tuple[str, str]] = []
    seen_titles: set[str] = set()
    for i in order:
        title, qids = reused[int(i)]
        if title in seen_titles:
            continue
        qid = sorted(qids)[int(rng_for("depq", title).integers(0, len(qids)))]
        row = by_qid[qid]
        if len({t for t, _ in row["supporting_facts"]}) != 2 or not str(row.get("answer", "")).strip():
            continue
        pairs.append((title, qid))
        seen_titles.add(title)
        if len(pairs) >= N_DELETION_PAIRS:
            break
    core.log(f"deletion phase over {len(pairs)} (record, dependent question) pairs")

    def one_pair(pair: tuple[str, str]) -> None:
        title, qid = pair
        row = by_qid[qid]
        case_id = f"del_{core.sha256_text(title + '|' + qid)[:16]}"
        path = state_path(args.out, case_id)
        state = core.load_case_state(path) or {
            "case_id": case_id, "version": VERSION, "record_title": title,
            "record_id": f"hp::{title}", "question_id": qid, "question": row["question"],
            "gold": row["answer"], "n_dependents_of_record": len(reuse[title]),
            "gold_titles": sorted({t for t, _ in row["supporting_facts"]}), "arms": {},
        }
        gold_ids = [f"hp::{t}" for t in state["gold_titles"]]
        # capability gate: evidence-only two-pass
        if state["arms"].get("evidence_only", {}).get("status") != "ok":
            gold_entries = [retriever.by_id[g] for g in gold_ids]
            state["arms"]["evidence_only"] = two_pass(
                client, case_id, "evidence_only", row["question"], row["answer"], gold_entries
            )
            core.atomic_write_json(path, state)
        intact_top = retriever.retrieve(row["question"], TOP_K)
        intact_ids = [e["entry_id"] for e in intact_top]
        state["record_retrieved_intact"] = state["record_id"] in intact_ids
        random_pool = [e for e in intact_top if e["entry_id"] not in set(gold_ids) | {state["record_id"]}]
        if not random_pool:
            state["status"] = "no_random_candidate"
            core.atomic_write_json(path, state)
            return
        rand_entry = random_pool[int(rng_for("rand", case_id).integers(0, len(random_pool)))]
        state["random_deleted_id"] = rand_entry["entry_id"]
        conditions = {
            "intact": intact_top,
            "deleted": retriever.retrieve(row["question"], TOP_K, deleted={state["record_id"]}),
            "random_deleted": retriever.retrieve(row["question"], TOP_K, deleted={rand_entry["entry_id"]}),
        }
        for arm, ctx in conditions.items():
            if state["arms"].get(arm, {}).get("status") == "ok":
                continue
            state["arms"][arm] = two_pass(client, case_id, arm, row["question"], row["answer"], ctx)
            core.atomic_write_json(path, state)
        state["status"] = "complete" if all(
            state["arms"].get(a, {}).get("status") == "ok"
            for a in ("evidence_only", "intact", "deleted", "random_deleted")
        ) else "partial"
        core.atomic_write_json(path, state)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one_pair, p) for p in pairs]
        for idx, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            fut.result()
            if idx % 20 == 0 or idx == len(futures):
                core.log(f"transfer deletion {idx}/{len(futures)}")


# ---------------------------------------------------------------- summarize
def exact_mcnemar_bc(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def summarize(args: argparse.Namespace) -> None:
    states = []
    for path in sorted((args.out / "state/cases").rglob("*.json")):
        states.append(json.loads(path.read_text(encoding="utf-8")))
    q_states = [s for s in states if not s["case_id"].startswith("del_")]
    d_states = [s for s in states if s["case_id"].startswith("del_")]
    # The original-cohort membership is derived from the deterministic sampler
    # and persisted, so the artifact's frozen-scoring path works without the
    # (git-ignored, regenerable) HotpotQA raw file.
    cohort_file = args.out / "original_cohort_ids.json"
    if RAW_JSON.exists():
        rows = json.loads(RAW_JSON.read_text(encoding="utf-8"))
        original_ids = {row["_id"] for row in build_cases(rows)[:ORIGINAL_N_QUESTIONS]}
        core.atomic_write_json(cohort_file, sorted(original_ids))
    elif cohort_file.exists():
        original_ids = set(json.loads(cohort_file.read_text(encoding="utf-8")))
        core.log(f"raw file absent; original cohort from {cohort_file.name}")
    else:
        original_ids = set()
        core.log("raw file and cohort sidecar absent; cohort splits will be empty")

    def arm_ok(s: dict, arm: str) -> bool:
        return s.get("arms", {}).get(arm, {}).get("status") == "ok"

    def correct(s: dict, arm: str) -> bool:
        return bool(s["arms"][arm]["correct"])

    def mcnemar_block(cases: list[dict], win_arm: str, lose_arm: str) -> dict[str, Any]:
        b = sum(1 for s in cases if correct(s, win_arm) and not correct(s, lose_arm))
        c = sum(1 for s in cases if not correct(s, win_arm) and correct(s, lose_arm))
        n = len(cases)
        return {
            "n": n,
            "points": (
                100 * (sum(correct(s, win_arm) for s in cases) - sum(correct(s, lose_arm) for s in cases)) / n
                if n else None
            ),
            "discordants": [b, c],
            "exact_mcnemar_p": exact_mcnemar_bc(b, c),
        }

    def by_cohort(cases: list[dict], win_arm: str, lose_arm: str) -> dict[str, Any]:
        orig = [s for s in cases if s["case_id"] in original_ids]
        ext = [s for s in cases if s["case_id"] not in original_ids]
        return {
            "original": mcnemar_block(orig, win_arm, lose_arm),
            "extension_only": mcnemar_block(ext, win_arm, lose_arm),
        }

    report: dict[str, Any] = {
        "version": VERSION,
        "chain": {"reader": local.READER_MODEL, "judge": local.JUDGE_MODEL,
                  "convention": "seeded two-pass reader (T=0.7 top-p 0.8, CRC32 seeds), greedy judge"},
        "protocol": {
            "corpus": "HotpotQA distractor dev (human-written questions, real Wikipedia paragraphs, human-annotated supporting facts)",
            "reader_sys_substitution": "conversation logs -> records (only prompt change)",
            "top_k": TOP_K, "slots": N_SLOTS, "evidence_slots_1idx": [s + 1 for s in EVIDENCE_SLOTS],
            "seed": SEED,
        },
    }

    # ---- question-level arms
    complete = [s for s in q_states if all(arm_ok(s, a) for a in ("evidence_only", "retrieved", "neighbors", "unrelated"))]
    cap_ok = [s for s in complete if correct(s, "evidence_only")]
    report["counts"] = {
        "sampled": len(q_states), "complete": len(complete), "capability_ok": len(cap_ok),
        "original_cohort": len([s for s in q_states if s["case_id"] in original_ids]),
        "extension_cohort": len([s for s in q_states if s["case_id"] not in original_ids]),
        "skipped": Counter(s.get("status") for s in q_states if s.get("status") not in ("complete", "partial")),
    }
    report["extension"] = {
        "prereg": "EXTENSION_PREREG.md (declared before any extension call)",
        "original_n_questions": ORIGINAL_N_QUESTIONS,
        "extended_n_questions": N_QUESTIONS,
        "original_run_report": "original 420-question run report (preserved verbatim)",
        "status": "exploratory, outside the confirmatory ledger, like the original probe",
    }
    arms: dict[str, Any] = {}
    for arm in ("evidence_only", "retrieved", "neighbors", "unrelated"):
        rows = [correct(s, arm) for s in cap_ok]
        arms[arm] = {"n": len(rows), "correct": int(sum(rows)),
                     "rate": (sum(rows) / len(rows)) if rows else None,
                     "wilson95": core.wilson_interval(int(sum(rows)), len(rows))}
    report["arms_capability_ok"] = arms

    # competition increment: unrelated vs neighbors (paired, capability-ok)
    b = sum(1 for s in cap_ok if correct(s, "unrelated") and not correct(s, "neighbors"))
    c = sum(1 for s in cap_ok if not correct(s, "unrelated") and correct(s, "neighbors"))
    inc = (arms["unrelated"]["rate"] - arms["neighbors"]["rate"]) * 100 if cap_ok else None
    report["competition_increment"] = {
        "points": inc, "discordant_unrelated_only_vs_neighbors_only": [b, c],
        "exact_mcnemar_p": exact_mcnemar_bc(b, c),
        "definition": "acc(golds+8 budget-matched unrelated) - acc(golds+8 retrieved neighbors), same slots",
        "by_cohort": by_cohort(cap_ok, "unrelated", "neighbors"),
    }

    # near-twin competition increment (preregistered extension; EXTENSION_PREREG.md)
    twin_complete = [
        s for s in q_states
        if all(arm_ok(s, a) for a in ("evidence_only", "twins", "unrelated_twin"))
    ]
    twin_cap = [s for s in twin_complete if correct(s, "evidence_only")]
    twin_arms: dict[str, Any] = {}
    for arm in ("twins", "unrelated_twin"):
        rows_ok = [correct(s, arm) for s in twin_cap]
        twin_arms[arm] = {"n": len(rows_ok), "correct": int(sum(rows_ok)),
                          "rate": (sum(rows_ok) / len(rows_ok)) if rows_ok else None,
                          "wilson95": core.wilson_interval(int(sum(rows_ok)), len(rows_ok))}
    tb = sum(1 for s in twin_cap if correct(s, "unrelated_twin") and not correct(s, "twins"))
    tc = sum(1 for s in twin_cap if not correct(s, "unrelated_twin") and correct(s, "twins"))
    report["twin_competition_increment"] = {
        "arms_capability_ok": twin_arms,
        "points": (
            (twin_arms["unrelated_twin"]["rate"] - twin_arms["twins"]["rate"]) * 100 if twin_cap else None
        ),
        "discordant_unrelated_only_vs_twins_only": [tb, tc],
        "exact_mcnemar_p": exact_mcnemar_bc(tb, tc),
        "definition": "acc(golds+8 budget-matched unrelated) - acc(golds+8 evidence-similar near twins), same slots",
        "twin_selection": "top-8 store paragraphs by max BGE-M3 cosine to either gold paragraph (golds excluded)",
        "by_cohort": by_cohort(twin_cap, "unrelated_twin", "twins"),
        "twin_overlap_with_neighbors_mean": (
            float(np.mean([s.get("twin_overlap_neighbors", 0) for s in twin_cap])) if twin_cap else None
        ),
        "twin_in_fused50_mean": (
            float(np.mean([s.get("twin_in_fused50", 0) for s in twin_cap])) if twin_cap else None
        ),
        "twin_contains_gold_answer_mean": (
            float(np.mean([s.get("twin_contains_gold_answer", 0) for s in twin_cap])) if twin_cap else None
        ),
        "note": "twins may legitimately contain or support the gold answer (recorded above), "
                "which biases this contrast toward zero; exploratory, outside the confirmatory ledger",
    }
    # unrelated-vs-evidence-only (is unrelated text inert?)
    b2 = sum(1 for s in cap_ok if correct(s, "unrelated") and not correct(s, "evidence_only"))
    c2 = sum(1 for s in cap_ok if not correct(s, "unrelated") and correct(s, "evidence_only"))
    report["unrelated_vs_evidence_only"] = {
        "discordants": [b2, c2], "exact_mcnemar_p": exact_mcnemar_bc(b2, c2),
        "note": "evidence_only is the capability gate (all correct by conditioning); "
                "count of capability-ok cases that fail with unrelated fill",
        "unrelated_fail_rate_pct": 100 - arms["unrelated"]["rate"] * 100 if cap_ok else None,
    }
    # natural confusion under retrieval (evidence-retrieved + capability gates)
    nat = [s for s in cap_ok if s.get("evidence_retrieved_top20")]
    conf = [s for s in nat if not correct(s, "retrieved")]
    report["natural_flip_rate_retrieved_top20"] = {
        "n_evidence_retrieved_capability_ok": len(nat), "flipped": len(conf),
        "rate_pct": (100 * len(conf) / len(nat)) if nat else None,
        "wilson95": core.wilson_interval(len(conf), len(nat)) if nat else None,
        "evidence_retrieval_rate_pct": 100 * sum(1 for s in complete if s.get("evidence_retrieved_top20")) / len(complete) if complete else None,
        "caveat": "per-pair non-contradiction is NOT model-certified here (no hosted annotator); "
                  "the paired matched-budget contrast above is the transfer test",
    }

    # ---- deletion arms
    d_complete = [s for s in d_states if all(arm_ok(s, a) for a in ("evidence_only", "intact", "deleted", "random_deleted"))]
    d_cap = [s for s in d_complete if correct(s, "evidence_only")]
    d_arms: dict[str, Any] = {}
    for arm in ("intact", "deleted", "random_deleted"):
        rows = [correct(s, arm) for s in d_cap]
        d_arms[arm] = {"n": len(rows), "correct": int(sum(rows)),
                       "rate": (sum(rows) / len(rows)) if rows else None,
                       "wilson95": core.wilson_interval(int(sum(rows)), len(rows))}
    db = sum(1 for s in d_cap if correct(s, "intact") and not correct(s, "deleted"))
    dc = sum(1 for s in d_cap if not correct(s, "intact") and correct(s, "deleted"))
    rb = sum(1 for s in d_cap if correct(s, "intact") and not correct(s, "random_deleted"))
    rc = sum(1 for s in d_cap if not correct(s, "intact") and correct(s, "random_deleted"))
    report["deletion"] = {
        "n_pairs_sampled": len(d_states), "complete": len(d_complete), "capability_ok": len(d_cap),
        "arms": d_arms,
        "drop_points": (d_arms["intact"]["rate"] - d_arms["deleted"]["rate"]) * 100 if d_cap else None,
        "diagnosed_discordants": [db, dc], "diagnosed_exact_p": exact_mcnemar_bc(db, dc),
        "random_delta_points": (d_arms["random_deleted"]["rate"] - d_arms["intact"]["rate"]) * 100 if d_cap else None,
        "random_discordants": [rb, rc], "random_exact_p": exact_mcnemar_bc(rb, rc),
        "record_retrieved_intact_rate": (
            100 * sum(1 for s in d_cap if s.get("record_retrieved_intact")) / len(d_cap) if d_cap else None
        ),
        "mean_dependents_per_record": (
            float(np.mean([s["n_dependents_of_record"] for s in d_cap])) if d_cap else None
        ),
        "note": "record = human-annotated gold paragraph serving >=2 human-written questions; "
                "each pair evaluates ONE dependent question end to end over the exactly edited store",
    }
    core.atomic_write_json(args.out / "report.json", report)
    print(json.dumps(core.compact_long_string_lists(report), indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True,
                        choices=("prepare", "embed", "run", "deletion", "summarize"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "prepare":
        prepare()
    elif args.phase == "embed":
        embed()
    elif args.phase == "run":
        run_phase(args)
    elif args.phase == "deletion":
        deletion_phase(args)
    else:
        summarize(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
