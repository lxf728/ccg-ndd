"""C3: Second-judge-family validation of the natural repair arms.

Re-judges every stored answer of results/longterm/same_reader_natural_repair/
per_case.jsonl with claude-haiku-4-5 (a different family from the original
gpt-5-nano), applying the same two-pass conjunction. Reports row-level kappa
vs the original verdicts and the strategy rates under the second judge.

Usage: OPENAI_API_KEY=... python3 analysis/natural_second_judge.py
Output: results/experiments/natural_second_judge/{per_row.jsonl,report.json,run.log}
"""
import json, os, sys, threading, time
import concurrent.futures
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.hosted_chat import judge_once
from experiments import natural_v2_common as NC

JUDGE2, WORKERS = "claude-haiku-4-5-20251001", 12
OUT = ROOT / "results/experiments/natural_second_judge"; OUT.mkdir(parents=True, exist_ok=True)
PER = OUT / "per_row.jsonl"
_lk = threading.Lock(); LOG = open(OUT / "run.log", "a")
def log(*a):
    m = " ".join(str(x) for x in a)
    with _lk: print(m, flush=True); LOG.write(m + "\n"); LOG.flush()

rows = [json.loads(l) for l in open(ROOT / "results/longterm/same_reader_natural_repair/per_case.jsonl")]
qmeta = {}
for ds, dk in [("LongMemEval-S", "longmemeval"), ("LongMemEval-M", "longmemeval_m"), ("LoCoMo", "locomo")]:
    _, _, queries = NC.load_processed(ds)
    for qid, q in queries.items():
        qq = q.get("question") or q.get("question_text")
        gg = q.get("answer") or q.get("gold")
        qmeta[(dk, str(qid))] = (qq, str(gg))
log(f"=== natural_second_judge | rows={len(rows)} judge2={JUDGE2} ===")

done = set()
if PER.exists():
    for l in open(PER):
        try:
            r = json.loads(l); done.add((r["ds"], r["qid"], r["K"], r["arm"]))
        except Exception: pass
fout = open(PER, "a")

def one(row):
    key = (row["ds"], row["qid"], row["K"], row["arm"])
    if key in done: return None
    qq, gg = qmeta.get((row["ds"], str(row["qid"])), (None, None))
    if qq is None: return None
    verdicts = []
    for a in row.get("answers", [])[:2]:
        try:
            verdicts.append(bool(judge_once(qq, gg, a, JUDGE2)))
        except Exception as ex:
            verdicts.append(None); log(f"  err {key}: {str(ex)[:80]}")
    ok2 = (len(verdicts) == 2 and verdicts[0] is True and verdicts[1] is True)
    rec = {"ds": row["ds"], "qid": row["qid"], "K": row["K"], "arm": row["arm"],
           "orig_correct": row["correct"], "judge2_passes": verdicts, "judge2_correct": ok2}
    with _lk:
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
    return rec

t0 = time.time(); n = 0
with concurrent.futures.ThreadPoolExecutor(WORKERS) as ex:
    for r in ex.map(one, rows):
        n += 1
        if n % 100 == 0: log(f"progress {n}/{len(rows)} ({(time.time()-t0)/60:.1f} min)")
fout.close()

# ---- report ----
per = [json.loads(l) for l in open(PER)]
pairs = [(bool(r["orig_correct"]), bool(r["judge2_correct"])) for r in per
         if None not in r["judge2_passes"]]
n = len(pairs)
po = sum(a == b for a, b in pairs) / n
pa = sum(a for a, _ in pairs) / n; pb = sum(b for _, b in pairs) / n
pe = pa * pb + (1 - pa) * (1 - pb)
kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
arms = {}
for r in per:
    arms.setdefault(r["arm"], {"orig": [], "j2": []})
    arms[r["arm"]]["orig"].append(bool(r["orig_correct"]))
    arms[r["arm"]]["j2"].append(bool(r["judge2_correct"]))
rates = {a: {"n": len(v["orig"]), "orig": round(sum(v["orig"]) / len(v["orig"]), 4),
             "judge2": round(sum(v["j2"]) / len(v["j2"]), 4)} for a, v in arms.items()}
report = {"n_rows": n, "agreement": round(po, 4), "kappa": round(kappa, 4),
          "strategy_rates": rates, "judge2": JUDGE2}
json.dump(report, open(OUT / "report.json", "w"), indent=1)
log("REPORT " + json.dumps(report))
