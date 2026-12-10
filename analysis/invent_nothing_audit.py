"""String-level invent-nothing audit of NDD enrich rewrites.

Question: could enrich rewrites smuggle the gold answer into the
store and inflate repair numbers? This audit checks, for every persisted
rewrite, whether the normalized gold-answer string appears in the rewritten
text while being absent from the original record.

Two corpora:
1. Constructed suite: the frozen enrichment map under data_frozen/enrichment/
   enrich_maps.jsonl (300 clusters x {joint, indep}; the unified suite
   run regenerates rewrites on the fly and does not persist
   them -- same generator gpt-5.4-mini and prompt family). Roles: target /
   confuser / filler from data_frozen/constructed_suite/selected_traps.jsonl.
   Introducing q_T.gold into the TARGET rewrite is the documented mechanism
   (derived-value resolution, e.g. "four years ago" -> "2021"); introducing it
   into a NON-target record would be a red flag.
2. Natural: results/longterm/same_reader_natural_repair/enrich_map.jsonl
   (5,031 records) joined to originals in results/longterm/_ctx_cache_v2/ and
   golds/evidence ids per confused row, rebuilt exactly as
   the same-reader natural-repair driver builds its jobs.

Output: results/paper_stats/invent_nothing_audit.json
"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import natural_v2_common as NC


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(s).lower())).strip()


def contains(g, text):
    # word-boundary match on normalized strings, so gold "2" does not fire on
    # the character 2 inside an added absolute date like "2023-05-02"
    return re.search(r"(?<!\w)" + re.escape(g) + r"(?!\w)", text) is not None


def introduced(gold, orig, rw):
    g = norm(gold)
    return bool(g) and contains(g, norm(rw)) and not contains(g, norm(orig))


out = {}

# ---------- constructed suite ----------
store = {}
for l in open(ROOT / "data_frozen/constructed_suite/store.jsonl"):
    r = json.loads(l)
    store[r["entry_id"]] = r["text"]
traps = {}
for l in open(ROOT / "data_frozen/constructed_suite/selected_traps.jsonl"):
    t = json.loads(l)
    traps[t["cluster_id"]] = t
maps = [json.loads(l) for l in open(
    ROOT / "data_frozen/enrichment/enrich_maps.jsonl")]

cnt = {"target": [0, 0], "confuser": [0, 0], "filler": [0, 0]}  # [flagged, total]
flags = []
for m in maps:
    t = traps[m["cluster_id"]]
    gold = t["q_T"]["gold"]
    role = {t["target_id"]: "target"}
    role.update({c: "confuser" for c in t["confuser_ids"]})
    role.update({f: "filler" for f in t["filler_ids"]})
    for arm in ("joint", "indep"):
        for eid, rw in m.get(arm, {}).items():
            r = role.get(eid)
            if r is None or eid not in store:
                continue
            cnt[r][1] += 1
            if introduced(gold, store[eid], rw):
                cnt[r][0] += 1
                if r != "target":
                    flags.append({"cluster": m["cluster_id"], "arm": arm, "role": r,
                                  "entry": eid, "gold": gold,
                                  "orig": store[eid][:160], "rw": rw[:160]})
out["constructed"] = {
    "source": "data_frozen/enrichment/enrich_maps.jsonl (joint+indep), 300 clusters",
    "gold": "q_T.gold per cluster",
    "rewrites_checked": {k: v[1] for k, v in cnt.items()},
    "gold_introduced": {k: v[0] for k, v in cnt.items()},
    "non_target_flags": flags,
}

# ---------- natural ----------
emap = {}
for l in open(ROOT / "results/longterm/same_reader_natural_repair/enrich_map.jsonl"):
    r = json.loads(l)
    emap[r["id"]] = (r["rw"], r.get("ok", False))

seen = set()
ncnt = {"evidence": [0, 0], "non_evidence": [0, 0]}
nflags = []
for ds, dk in [("LongMemEval-S", "longmemeval"), ("LongMemEval-M", "longmemeval_m"),
               ("LoCoMo", "locomo")]:
    rows = [json.loads(l) for l in open(
        ROOT / f"results/longterm/kgrowth_glite_nano_2run/{dk}_perrow.jsonl")]
    ctx = NC.load_ctx_cache(ds)
    _, em, queries = NC.load_processed(ds)
    for r in rows:
        if r["final"] != "confusion":
            continue
        qid = str(r["qid"])
        if qid not in ctx or qid not in queries:
            continue
        g = queries[qid].get("answer") or queries[qid].get("gold")
        if g is None:
            continue
        ev = set(str(x) for x in em.get(qid, []))
        for e in ctx[qid][:r["K"]]:
            eid = str(e["entry_id"])
            key = (dk, qid, eid)
            if key in seen or eid not in emap:
                continue
            seen.add(key)
            rw, ok = emap[eid]
            kind = "evidence" if eid in ev else "non_evidence"
            ncnt[kind][1] += 1
            if ok and introduced(g, e.get("text", ""), rw):
                ncnt[kind][0] += 1
                if kind == "non_evidence":
                    nflags.append({"ds": dk, "qid": qid, "entry": eid,
                                   "gold": str(g)[:80],
                                   "orig": str(e.get("text", ""))[:160],
                                   "rw": str(rw)[:160]})
out["natural"] = {
    "source": "same_reader_natural_repair/enrich_map.jsonl joined to _ctx_cache_v2 originals",
    "unit": "unique (dataset, qid, entry) among confused rows' K-contexts",
    "records_checked": {k: v[1] for k, v in ncnt.items()},
    "gold_introduced": {k: v[0] for k, v in ncnt.items()},
    "non_evidence_flags": nflags[:50],
    "non_evidence_flag_total": len(nflags),
}

dst = ROOT / "results/paper_stats/invent_nothing_audit.json"
json.dump(out, open(dst, "w"), indent=1, ensure_ascii=False)
s = out["constructed"]
print("constructed: checked", s["rewrites_checked"], "introduced", s["gold_introduced"])
n = out["natural"]
print("natural: checked", n["records_checked"], "introduced", n["gold_introduced"])
print("written:", dst)
