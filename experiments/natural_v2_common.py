#!/usr/bin/env python3
"""Shared infrastructure for the three repost-version natural experiments (v2).

- Loads single_source_confusion CCG edges (dedup by dataset+qid+confuser_id, with K_values).
- Reader/judge identical to the K-growth audit (reader=gemini-3-flash-preview, judge=claude-haiku-4-5).
- qC discovery (invert evidence_map): which OTHER question has confuser C as evidence.
- Disk cache of reconstructed top-K=50 HybridRetriever contexts per qid (so all 3 experiments reuse).

multi_source_confusion is intentionally NOT loaded: it records no per-edge confuser_id, so edge-level
analysis is impossible.
"""
import sys, json, re, collections
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.oa_client import chat as oa_chat

READER_MODEL = "gemini-3-flash-preview"
JUDGE_MODEL  = "claude-haiku-4-5-20251001"

DATASETS = {
    "LongMemEval-S": {"conf": "results/longterm/longterm_confusion_by_K.json",      "proc": "data/longmemeval/processed",   "key": "longmemeval"},
    "LongMemEval-M": {"conf": "results/longterm/longmemeval_m_hybrid_confusion_by_K.json", "proc": "data/longmemeval_m/processed", "key": "longmemeval_m"},
    "LoCoMo":        {"conf": "results/longterm/locomo_large_confusion_by_K.json",   "proc": "data/locomo/processed",        "key": "locomo"},
}

CTX_CACHE_DIR = ROOT / "results/longterm/_ctx_cache_v2"
CTX_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ── reader / judge (K-growth prompts, verbatim) ──
READER_SYS = (
    "You are a memory retrieval assistant. Answer questions based only on the "
    "provided conversation logs. Be concise and give the direct answer without preamble."
)
READER_USR = "Memory records:\n\n{context}\n\nQuestion: {question}"
JUDGE_PROMPT = (
    "Question: {question}\n"
    "Gold answer: {gold}\n"
    "Candidate answer: {answer}\n\n"
    "Does the candidate correctly answer the question? "
    "A candidate is CORRECT if it conveys the same factual content as the gold "
    "(different wording, fuller sentence, or minor extra context are fine). "
    "INCORRECT only if the candidate states wrong facts or is clearly off-topic.\n\n"
    "Respond with exactly: CORRECT or INCORRECT"
)


def fmt_context(entries):
    sorted_ents = sorted(entries, key=lambda e: (
        str(e.get("timestamp", "")), str(e.get("session_id", "")),
        int(e.get("round_id", 0) or 0), int(e.get("chunk_idx", 0) or 0)))
    lines = []
    for i, e in enumerate(sorted_ents, 1):
        ts = e.get("timestamp", "")
        ts_str = f" ({ts})" if ts else ""
        lines.append(f"[{i}]{ts_str} {str(e.get('text','')).strip()}")
    return "\n\n".join(lines)


def reader(question, entries):
    usr = READER_USR.replace("{context}", fmt_context(entries)).replace("{question}", question)
    return oa_chat([{"role": "system", "content": READER_SYS}, {"role": "user", "content": usr}],
                   model=READER_MODEL, temperature=0, max_tokens=256)


def judge(question, gold, answer):
    prompt = JUDGE_PROMPT.replace("{question}", question).replace("{gold}", gold).replace("{answer}", answer)
    out = oa_chat([{"role": "user", "content": prompt}], model=JUDGE_MODEL, temperature=0, max_tokens=32)
    toks = set(re.findall(r"\b(CORRECT|INCORRECT)\b", out.upper()))
    if toks == {"CORRECT"}:   return True, out.strip()[:60]
    if toks == {"INCORRECT"}: return False, out.strip()[:60]
    return False, out.strip()[:60]


def read_and_judge(question, gold, entries):
    ans = reader(question, entries)
    ok, verdict = judge(question, gold, ans)
    return ok, ans.strip()[:400], verdict


# ── data loading ──
def load_processed(name):
    pd = ROOT / DATASETS[name]["proc"]
    store = {}
    with open(pd / "store.jsonl") as f:
        for l in f:
            if l.strip():
                e = json.loads(l); store[str(e["entry_id"])] = e
    em = json.loads((pd / "evidence_map.json").read_text())
    queries = {str(x["question_id"]): x for x in json.loads((pd / "queries.json").read_text())}
    return store, em, queries


def load_edges(name):
    """Return (edges, n_single_rows, n_multi_rows). edges: OrderedDict[(qid,confuser_id)] = sorted K list."""
    d = json.loads((ROOT / DATASETS[name]["conf"]).read_text())
    rows = d.get("per_row", [])
    ss = [r for r in rows if r.get("label") == "single_source_confusion"]
    ms = [r for r in rows if r.get("label") == "multi_source_confusion"]
    edges = collections.OrderedDict()
    for r in ss:
        edges.setdefault((str(r["qid"]), str(r["confuser_id"])), set()).add(int(r["K"]))
    edges = collections.OrderedDict((k, sorted(v)) for k, v in edges.items())
    return edges, len(ss), len(ms)


def invert_evidence(em, store):
    """entry_id -> set of qids for which it is evidence (only entries present in store)."""
    inv = collections.defaultdict(set)
    for qid, ev in em.items():
        for e in ev:
            if str(e) in store:
                inv[str(e)].add(str(qid))
    return inv


# ── context cache ──
def ctx_cache_path(name):
    return CTX_CACHE_DIR / f"{DATASETS[name]['key']}.jsonl"


def load_ctx_cache(name):
    p = ctx_cache_path(name)
    cache = {}
    if p.exists():
        for l in open(p):
            if l.strip():
                o = json.loads(l); cache[str(o["qid"])] = o["entries"]
    return cache
