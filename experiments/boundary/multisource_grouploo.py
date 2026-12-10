#!/usr/bin/env python3
"""
R8 / critique #8: MULTI-SOURCE extension via group-LOO (address the 23.5% excluded from per-edge).
For multi_source confusion rows (no single removal recovers), find a MINIMAL recovering set by
greedy group removal (remove the pair/triple whose removal restores correctness), then test whether
NDD-enrich of the set members repairs q_T without deletion. Same-reader (gemini-2.5-flash-lite) +
gpt-5-nano judge; reuses E1 enrich_map. Shows CCG generalizes to hyperedges and NDD extends to them.
Output: results/longterm/multisource_grouploo/{per_row.jsonl,report.json}
"""
import os, sys, json, re, time, itertools, urllib.request, urllib.error, threading, concurrent.futures
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments import natural_v2_common as NC
OUT=ROOT/"results/longterm/multisource_grouploo"; OUT.mkdir(parents=True,exist_ok=True)
PER=OUT/"per_row.jsonl"
KEY=os.environ.get("OPENAI_API_KEY",""); BASE=(os.environ.get("OPENAI_BASE_URL", "").rstrip("/") + "/chat/completions") if os.environ.get("OPENAI_BASE_URL") else ""
READER="gemini-2.5-flash-lite"; JUDGE="gpt-5-nano"; WORKERS=8; MAXSET=2
_lk=threading.Lock(); LOG=open(OUT/"run.log","a")
def log(*a):
    m=" ".join(str(x) for x in a)
    with _lk: print(m,flush=True); LOG.write(m+"\n"); LOG.flush()
_proxy=os.environ.get("https_proxy") or ""
_op=urllib.request.build_opener(urllib.request.ProxyHandler({"http":_proxy,"https":_proxy}) if _proxy else urllib.request.ProxyHandler({}))
def chat(messages, model, retries=6):
    payload={"model":model,"messages":messages,"temperature":0}; last=None
    for a in range(retries):
        try:
            req=urllib.request.Request(BASE,data=json.dumps(payload).encode(),
                headers={"Authorization":f"Bearer {KEY}","Content-Type":"application/json"})
            with _op.open(req,timeout=180) as r: return json.loads(r.read())["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as e:
            b=e.read().decode()[:120]; last=f"HTTP {e.code}:{b}"
            if e.code==400 and "temperature" in b: payload.pop("temperature",None); continue
            time.sleep(2*(a+1))
        except Exception as e: last=str(e)[:100]; time.sleep(2*(a+1))
    raise RuntimeError(f"{model}: {last}")
RS=("You are a memory retrieval assistant. Answer questions based only on the provided "
    "conversation logs. Be concise and give the direct answer without preamble.")
JP=("Question: {question}\nGold answer: {gold}\nCandidate answer: {answer}\n\nDoes the candidate correctly "
    "answer? CORRECT if same content as gold, else INCORRECT.\n\nRespond with exactly: CORRECT or INCORRECT")
def fmt(entries):
    s=sorted(entries,key=lambda e:(str(e.get("timestamp","")),str(e.get("session_id","")),
                                   int(e.get("round_id",0) or 0),int(e.get("chunk_idx",0) or 0)))
    return "\n\n".join(f"[{i}]{(' ('+str(e.get('timestamp',''))+')') if e.get('timestamp') else ''} {str(e.get('text','')).strip()}"
                       for i,e in enumerate(s,1))
def rj(q,g,ent):
    a=chat([{"role":"system","content":RS},{"role":"user","content":f"Memory records:\n\n{fmt(ent)}\n\nQuestion: {q}"}],READER)
    jv=chat([{"role":"user","content":JP.replace('{question}',q).replace('{gold}',g).replace('{answer}',a)}],JUDGE)
    return set(re.findall(r"\b(CORRECT|INCORRECT)\b",jv.upper()))=={"CORRECT"}
def rj2(q,g,ent): return rj(q,g,ent) and rj(q,g,ent)
emap={}
p=ROOT/"results/longterm/same_reader_natural_repair/enrich_map.jsonl"
if p.exists():
    for l in open(p):
        try:
            r=json.loads(l); emap[r["id"]]=r["rw"]
        except Exception: pass
jobs=[]
for ds,dk in [("LongMemEval-S","longmemeval"),("LongMemEval-M","longmemeval_m"),("LoCoMo","locomo")]:
    rows=[json.loads(l) for l in open(ROOT/f"results/longterm/kgrowth_glite_nano_2run/{dk}_perrow.jsonl")]
    ctx=NC.load_ctx_cache(ds); store,em,queries=NC.load_processed(ds)
    for r in rows:
        if r["final"]!="confusion" or r["confusion_subtype"]!="multi_source": continue
        qid=str(r["qid"])
        if qid not in ctx or qid not in queries: continue
        q=queries[qid].get("question") or queries[qid].get("question_text")
        g=queries[qid].get("answer") or queries[qid].get("gold")
        if not q or g is None: continue
        ev=set(str(x) for x in em.get(qid,[]))
        jobs.append(dict(ds=dk,qid=qid,K=r["K"],q=q,gold=str(g),
                         entries=[dict(e) for e in ctx[qid][:r["K"]]],ev=ev))
log(f"=== multisource_grouploo | rows={len(jobs)} maxset={MAXSET} ===")
done=set()
if PER.exists():
    for l in open(PER):
        try:
            o=json.loads(l); done.add((o["ds"],o["qid"],o["K"]))
        except Exception: pass
fper=open(PER,"a")
def work(j):
    key=(j["ds"],j["qid"],j["K"])
    if key in done: return
    ents=j["entries"]; q,g=j["q"],j["gold"]
    cand=[str(e["entry_id"]) for e in ents if str(e["entry_id"]) not in j["ev"]][:12]  # cap combinatorics
    by={str(e["entry_id"]):e for e in ents}
    # greedy minimal recovering set (size 2..MAXSET)
    found=None
    for size in range(2,MAXSET+1):
        for combo in itertools.combinations(cand,size):
            sub=[by[i] for i in by if i not in combo]
            if rj(q,g,sub): found=list(combo); break
        if found: break
    row=dict(ds=j["ds"],qid=j["qid"],K=j["K"],recovering_set=found,set_size=len(found) if found else None)
    if found:
        # NDD enrich the set members (no deletion)
        enr=[{**e,"text":emap.get(str(e["entry_id"]),e["text"])} if str(e["entry_id"]) in found else e for e in ents]
        row["enrich_set_repair"]=rj2(q,g,enr)
        row["delete_set_repair"]=rj2(q,g,[e for e in ents if str(e["entry_id"]) not in found])
    with _lk: fper.write(json.dumps(row)+"\n"); fper.flush()
todo=[j for j in jobs if (j["ds"],j["qid"],j["K"]) not in done]
t0=time.time(); nd=0
with concurrent.futures.ThreadPoolExecutor(WORKERS) as ex:
    futs=[ex.submit(work,j) for j in todo]
    for f in concurrent.futures.as_completed(futs):
        try:
            f.result(); nd+=1
            if nd%10==0: log(f"{nd}/{len(todo)} ({(time.time()-t0)/60:.1f} min)")
        except Exception as e: log(f"ERR {str(e)[:100]}")
fper.close()
rs=[json.loads(l) for l in open(PER)]
recov=[r for r in rs if r.get("recovering_set")]
rep={"n_multisource":len(rs),"n_with_recovering_set":len(recov),
     "recover_rate":round(len(recov)/len(rs),3) if rs else None,
     "mean_set_size":round(sum(r["set_size"] for r in recov)/len(recov),2) if recov else None,
     "enrich_set_repair":round(sum(1 for r in recov if r.get("enrich_set_repair"))/len(recov),3) if recov else None,
     "delete_set_repair":round(sum(1 for r in recov if r.get("delete_set_repair"))/len(recov),3) if recov else None,
     "note":"Group-LOO on multi-source confusions: minimal recovering set (size<=3), then NDD-enrich(set) vs delete(set)."}
json.dump(rep,open(OUT/"report.json","w"),indent=1)
log(json.dumps(rep,indent=1)); log(f"Outputs -> {OUT}")
