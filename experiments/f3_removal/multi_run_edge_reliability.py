"""Multi-run soft-label edge reliability.

For each of the 225 single-source natural edges: N=5 independent single-pass runs
of three arms in the qid's cached K=50 context:
  full          : full context (matched no-op re-measurement)
  delete_conf   : context minus the diagnosed confuser
  delete_random : context minus one random non-evidence, non-confuser record
                  (fixed per edge, seed 13)
Reader gemini-2.5-flash-lite, judge gpt-5-nano, temperature 0, no cache
(protocol of the K-growth audit). Yields per-edge probabilistic outcomes:
P(confused|full), P(correct|-c), P(correct|-random), the soft edge weight,
and a high-confidence edge subset.

Usage: OPENAI_API_KEY=... python3 experiments/f3_removal/multi_run_edge_reliability.py
Output: results/experiments/multi_run_edges/{per_edge.jsonl,report.json,run.log}
"""
import json, os, random, sys, threading, time, zlib
import concurrent.futures
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.hosted_chat import read_once, judge_once

if str(ROOT / "experiments") not in sys.path:
    # lets shared helper modules resolve their own sibling imports
    sys.path.append(str(ROOT / "experiments"))
try:
    from experiments import natural_v2_common as NC
except ImportError:
    try:
        from mechanism import natural_v2_common as NC
    except ImportError:
        import natural_v2_common as NC

READER, JUDGE, N_RUNS, WORKERS = "gemini-2.5-flash-lite", "gpt-5-nano", 5, 12
OUT = ROOT / "results/experiments/multi_run_edges"; OUT.mkdir(parents=True, exist_ok=True)
PER = OUT / "per_edge.jsonl"
_lk = threading.Lock(); LOG = open(OUT / "run.log", "a")
def log(*a):
    m = " ".join(str(x) for x in a)
    with _lk: print(m, flush=True); LOG.write(m + "\n"); LOG.flush()

DSMAP = {"LongMemEval-S": "LongMemEval-S", "LongMemEval-M": "LongMemEval-M", "LoCoMo": "LoCoMo"}
edges = [json.loads(l) for l in open(ROOT / "results/longterm/natural_neutral_replacement_newkg/neutral_eval.jsonl")]
ctx_by_ds = {ds: NC.load_ctx_cache(ds) for ds in {e["dataset"] for e in edges}}
log(f"=== multi_run_edge_reliability | edges={len(edges)} N={N_RUNS} reader={READER} judge={JUDGE} ===")

done = set()
if PER.exists():
    for l in open(PER):
        try: done.add(json.loads(l)["key"])
        except Exception: pass

fout = open(PER, "a")

def one_edge(e):
    key = f"{e['dataset']}|{e['qid']}|{e['confuser_id']}"
    if key in done: return None
    ctx = ctx_by_ds[e["dataset"]].get(str(e["qid"]))
    if not ctx: return {"key": key, "error": "no_ctx"}
    byid = {str(x["entry_id"]): x for x in ctx}
    ids = [str(i) for i in e["context_ids"] if str(i) in byid]
    full = [byid[i] for i in ids]
    excl = set(map(str, e["target_ids"])) | {str(e["confuser_id"])}
    pool = [i for i in ids if i not in excl]
    rnd = random.Random(13 + zlib.crc32(key.encode("utf-8")) % 10000).choice(pool) if pool else None
    arms = {"full": full,
            "delete_conf": [byid[i] for i in ids if i != str(e["confuser_id"])],
            "delete_random": [byid[i] for i in ids if i != rnd] if rnd else None}
    rec = {"key": key, "dataset": e["dataset"], "qid": e["qid"], "confuser_id": e["confuser_id"],
           "random_deleted": rnd}
    for arm, ents in arms.items():
        if ents is None:
            rec[arm] = None; continue
        outs = []
        for _ in range(N_RUNS):
            try:
                a = read_once(e["question"], ents, READER, natural=True)
                outs.append(bool(judge_once(e["question"], e["gold"], a, JUDGE)))
            except Exception as ex:
                outs.append(None); log(f"  err {key} {arm}: {str(ex)[:80]}")
        rec[arm] = outs
    with _lk:
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
    return rec

t0 = time.time(); n = 0
with concurrent.futures.ThreadPoolExecutor(WORKERS) as ex:
    for r in ex.map(one_edge, edges):
        n += 1
        if n % 15 == 0: log(f"progress {n}/{len(edges)} ({(time.time()-t0)/60:.1f} min)")
fout.close()

# ---- report ----
rows = [json.loads(l) for l in open(PER)]
rows = [r for r in rows if "error" not in r and r.get("full")]
def rate(outs):
    v = [x for x in outs if x is not None]
    return sum(v) / len(v) if v else None
import statistics
p_conf = [1 - rate(r["full"]) for r in rows if rate(r["full"]) is not None]
w_conf = []; w_rand = []; hi = 0
for r in rows:
    pf, pc = rate(r["full"]), rate(r["delete_conf"])
    pr = rate(r["delete_random"]) if r.get("delete_random") else None
    if pf is None or pc is None: continue
    w_conf.append(pc - (1 - (1 - pf)))  # P(correct|-c) - P(correct|full)
    if pr is not None: w_rand.append(pr - (1 - (1 - pf)))
    if pf <= 0.2 and pc >= 0.8: hi += 1  # confused >=4/5 and delete-correct >=4/5
report = {
    "n_edges": len(rows), "n_runs": N_RUNS,
    "mean_P_confused_full": round(statistics.mean(p_conf), 4),
    "mean_soft_weight_delete_conf": round(statistics.mean(w_conf), 4),
    "mean_soft_weight_delete_random": round(statistics.mean(w_rand), 4) if w_rand else None,
    "median_soft_weight_delete_conf": round(statistics.median(w_conf), 4),
    "high_confidence_edges_(conf>=4of5_and_deleteok>=4of5)": hi,
    "hi_frac": round(hi / len(rows), 4),
}
json.dump(report, open(OUT / "report.json", "w"), indent=1)
log("REPORT " + json.dumps(report))
