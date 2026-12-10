"""C2: Rewriter-family ablation on the constructed suite.

Answers the style-homogeneity objection (the trap generator gpt-5.4-mini also
performs all rewrites): rewrite a fixed 100-trap subset with deepseek-chat, a
different model family, using the identical enrich prompt, then evaluate
ndd_enrich with the flagship stack (reader gpt-4o-mini, judge claude-haiku-4-5,
2-run stable, per-cluster seeded shuffled order). Compare against the original
gpt-5.4-mini-rewritten enrich verdicts on the same 100 traps (per_case.jsonl).

Usage: OPENAI_API_KEY=... python3 analysis/rewriter_family_ablation.py
Output: results/experiments/rewriter_family/{per_trap.jsonl,report.json,run.log}
"""
import json, os, random, re, sys, threading, time, zlib
import concurrent.futures
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.hosted_chat import chat, judge_once, fmt_ctx_date, READER_SYS, READER_USR

GEN2, READER, JUDGE, N_TRAPS, WORKERS = "deepseek-chat", "gpt-4o-mini", "claude-haiku-4-5-20251001", 100, 10
ENR_SYS = "You rewrite memory records to be self-contained and unambiguous WITHOUT adding new facts. Output only JSON."
D = ROOT / "data/suite_llm_closed_hard_v3"
OUT = ROOT / "results/experiments/rewriter_family"; OUT.mkdir(parents=True, exist_ok=True)
PER = OUT / "per_trap.jsonl"
_lk = threading.Lock(); LOG = open(OUT / "run.log", "a")
def log(*a):
    m = " ".join(str(x) for x in a)
    with _lk: print(m, flush=True); LOG.write(m + "\n"); LOG.flush()

traps = [json.loads(l) for l in open(D / "selected_traps.jsonl") if l.strip()]
store = {e["entry_id"]: e for e in (json.loads(l) for l in open(D / "store.jsonl") if l.strip())}
random.Random(13).shuffle(traps)
subset = traps[:N_TRAPS]
orig = {}
for l in open(ROOT / "results/suite_llm_closed_hard_v3/method_comparison/per_case.jsonl"):
    r = json.loads(l)
    if r.get("strategy") == "ndd_enrich" and r.get("q") == "qT":
        orig[r["cluster_id"]] = bool(r["correct"])
log(f"=== rewriter_family_ablation | subset={len(subset)} gen2={GEN2} reader={READER} ===")

done = set()
if PER.exists():
    for l in open(PER):
        try: done.add(json.loads(l)["cluster_id"])
        except Exception: pass
fout = open(PER, "a")

def enrich_cluster2(texts):
    numbered = "\n".join(f"[{i+1}] {t}" for i, t in enumerate(texts))
    usr = ("Rewrite EACH record to: make every relative time explicit using the record's own date; name the "
           "specific person/entity/event; keep ALL and ONLY the original facts (invent nothing, answer no question). "
           "Preserve the leading 'Speaker (on DATE):' prefix.\n\nRecords:\n" + numbered +
           '\n\nOutput JSON: {"rewritten":["...",...]} one per input, same order.')
    raw = chat([{"role": "system", "content": ENR_SYS}, {"role": "user", "content": usr}], GEN2, json_mode=True)
    rw = json.loads(re.search(r"\{.*\}", raw, re.DOTALL).group(0)).get("rewritten", [])
    if len(rw) == len(texts) and all(isinstance(x, str) and x.strip() for x in rw):
        return rw, True
    return texts, False

def rj2(question, gold, entries):
    ok = []
    ans = []
    for _ in range(2):
        usr = READER_USR.replace("{context}", fmt_ctx_date(entries)).replace("{question}", question)
        a = chat([{"role": "system", "content": READER_SYS}, {"role": "user", "content": usr}], READER)
        ans.append(a.strip()[:200])
        ok.append(judge_once(question, gold, a, JUDGE))
    return ok[0] and ok[1], ans

def one(t):
    cid = t["cluster_id"]
    if cid in done: return None
    ids = [t["target_id"]] + list(t["confuser_ids"]) + list(t["filler_ids"])
    ents = [dict(store[i]) for i in ids if i in store]
    try:
        rw, ok = enrich_cluster2([e["text"] for e in ents])
        ents2 = [dict(e, text=r) for e, r in zip(ents, rw)]
        random.Random(13 + zlib.crc32(cid.encode("utf-8")) % 100000).shuffle(ents2)
        correct, ans = rj2(t["q_T"]["question"], t["q_T"]["gold"], ents2)
        rec = {"cluster_id": cid, "enrich_ok": ok, "correct_gen2": correct,
               "correct_orig_gen": orig.get(cid), "answers": ans}
    except Exception as ex:
        rec = {"cluster_id": cid, "error": str(ex)[:120]}
        log(f"  err {cid}: {str(ex)[:80]}")
    with _lk:
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
    return rec

t0 = time.time(); n = 0
with concurrent.futures.ThreadPoolExecutor(WORKERS) as ex:
    for r in ex.map(one, subset):
        n += 1
        if n % 10 == 0: log(f"progress {n}/{len(subset)} ({(time.time()-t0)/60:.1f} min)")
fout.close()

# ---- report ----
per = [json.loads(l) for l in open(PER)]
ok = [r for r in per if "error" not in r and r.get("correct_orig_gen") is not None]
g2 = sum(1 for r in ok if r["correct_gen2"]) / len(ok)
g1 = sum(1 for r in ok if r["correct_orig_gen"]) / len(ok)
n10 = sum(1 for r in ok if r["correct_gen2"] and not r["correct_orig_gen"])
n01 = sum(1 for r in ok if not r["correct_gen2"] and r["correct_orig_gen"])
from scipy.stats import binomtest
p = binomtest(min(n10, n01), n10 + n01, 0.5).pvalue if (n10 + n01) else 1.0
report = {"n": len(ok), "repair_gen2_deepseek": round(g2, 4), "repair_orig_gpt54mini": round(g1, 4),
          "mcnemar_n10_gen2_only": n10, "mcnemar_n01_orig_only": n01, "p_two_sided": round(p, 4)}
json.dump(report, open(OUT / "report.json", "w"), indent=1)
log("REPORT " + json.dumps(report))
