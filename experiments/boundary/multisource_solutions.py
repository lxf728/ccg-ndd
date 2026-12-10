#!/usr/bin/env python3
"""
R9: SOLVING multi-source confusion (the 23.5% excluded mass).
Known: no_edit 0.00, CAS .50 (E1), enrich-pair-only .05, delete-pair .90 but destructive (R8).
New non-destructive arms on all 52 natural multi-source rows (same-reader stack):
  ev_first          : evidence records moved to the FRONT of the context (order is a write-free,
                      non-destructive lever; the position effect suggests it matters)
  enrich+ev_first   : per-record enriched store AND evidence-first order
  cas+ev_first      : selection over enriched store, evidence-first order among selected
Plus policy synthesis (no new calls): among R8's 20 recovered pairs, the fraction whose members
are NOT evidence of any other query (invert_evidence) -> safely deletable; combined policy repair =
safe-delete where possible else best non-destructive arm.
Output: results/longterm/multisource_solutions/{per_row.jsonl,report.json}
"""
import os, sys, json, re, time, urllib.request, urllib.error, threading, concurrent.futures
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments import natural_v2_common as NC
OUT=ROOT/"results/longterm/multisource_solutions"; OUT.mkdir(parents=True,exist_ok=True)
PER=OUT/"per_row.jsonl"
KEY=os.environ.get("OPENAI_API_KEY",""); BASE=(os.environ.get("OPENAI_BASE_URL", "").rstrip("/") + "/chat/completions") if os.environ.get("OPENAI_BASE_URL") else ""
READER="gemini-2.5-flash-lite"; JUDGE="gpt-5-nano"; WORKERS=10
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
            with _op.open(req,timeout=180) as r:
                out=json.loads(r.read())["choices"][0]["message"]["content"] or ""
                if "<html" in out.lower() or "<!doctype" in out.lower() or not out.strip():
                    last="garbage"; time.sleep(2*(a+1)); continue
                return out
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
def fmt_ordered(entries):
    # preserves the GIVEN order (no timestamp sort) so evidence-first is expressible
    return "\n\n".join(f"[{i}]{(' ('+str(e.get('timestamp',''))+')') if e.get('timestamp') else ''} {str(e.get('text','')).strip()}"
                       for i,e in enumerate(entries,1))
def rj2(q,g,entries):
    def once():
        a=chat([{"role":"system","content":RS},{"role":"user","content":f"Memory records:\n\n{fmt_ordered(entries)}\n\nQuestion: {q}"}],READER)
        jv=chat([{"role":"user","content":JP.replace('{question}',q).replace('{gold}',g).replace('{answer}',a)}],JUDGE)
        return set(re.findall(r"\b(CORRECT|INCORRECT)\b",jv.upper()))=={"CORRECT"}
    return once() and once()
def select(q,entries):
    listing="\n".join(f"[{i+1}] {str(e.get('text','')).strip()[:400]}" for i,e in enumerate(entries))
    out=chat([{"role":"system","content":"You select the minimal set of memory records needed to answer a question. Output only indices."},
              {"role":"user","content":f"Question: {q}\n\nMemory records:\n{listing}\n\nReturn the comma-separated indices of the SMALLEST set of records sufficient to answer. If one suffices, return just that index. Indices only."}],"gpt-4.1-mini")
    idx=sorted({int(x) for x in re.findall(r"\d+",out) if 1<=int(x)<=len(entries)})
    return [entries[i-1] for i in idx] if idx else entries
emap={}
for l in open(ROOT/"results/longterm/same_reader_natural_repair/enrich_map.jsonl"):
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
log(f"=== multisource_solutions | rows={len(jobs)} ===")
done=set()
if PER.exists():
    for l in open(PER):
        try:
            o=json.loads(l); done.add((o["ds"],o["qid"],o["K"],o["arm"]))
        except Exception: pass
fper=open(PER,"a")
def ts_sorted(entries):
    return sorted(entries,key=lambda e:(str(e.get("timestamp","")),str(e.get("session_id","")),
                                        int(e.get("round_id",0) or 0),int(e.get("chunk_idx",0) or 0)))
def rec(j,arm,entries):
    if (j["ds"],j["qid"],j["K"],arm) in done: return
    ok=rj2(j["q"],j["gold"],entries)
    with _lk: fper.write(json.dumps(dict(ds=j["ds"],qid=j["qid"],K=j["K"],arm=arm,correct=bool(ok)))+"\n"); fper.flush()
def evfirst(entries,ev):
    s=ts_sorted(entries)
    return [e for e in s if str(e["entry_id"]) in ev]+[e for e in s if str(e["entry_id"]) not in ev]
def swap(entries):
    return [{**e,"text":emap.get(str(e["entry_id"]),e["text"])} for e in entries]
def work(j):
    ent=j["entries"]; ev=j["ev"]
    rec(j,"ev_first",evfirst(ent,ev))
    rec(j,"enrich+ev_first",evfirst(swap(ent),ev))
    if (j["ds"],j["qid"],j["K"],"cas+ev_first") not in done:
        sel=select(j["q"],swap(ent))
        rec(j,"cas+ev_first",evfirst(sel,ev))
    return j["qid"]
t0=time.time(); nd=0
with concurrent.futures.ThreadPoolExecutor(WORKERS) as ex:
    futs=[ex.submit(work,j) for j in jobs]
    for f in concurrent.futures.as_completed(futs):
        try:
            f.result(); nd+=1
            if nd%10==0: log(f"{nd}/{len(jobs)} ({(time.time()-t0)/60:.1f} min)")
        except Exception as e: log(f"ERR {str(e)[:110]}")
fper.close()
rs=[json.loads(l) for l in open(PER)]
by={}
for r in rs: by.setdefault(r["arm"],[]).append(r["correct"])
rep={a:{"n":len(v),"repair":round(sum(v)/len(v),3)} for a,v in sorted(by.items())}
# policy synthesis: safe-deletable pairs
grp=[json.loads(l) for l in open(ROOT/"results/longterm/multisource_grouploo/per_row.jsonl")]
inv_all={}
for ds,dk in [("LongMemEval-S","longmemeval"),("LongMemEval-M","longmemeval_m"),("LoCoMo","locomo")]:
    store,em,queries=NC.load_processed(ds)
    inv=NC.invert_evidence(em,store)
    inv_all[dk]=inv
safe=0; unsafe=0
for g in grp:
    if not g.get("recovering_set"): continue
    inv=inv_all.get(g["ds"],{})
    if any(inv.get(str(c)) for c in g["recovering_set"]): unsafe+=1
    else: safe+=1
rep["policy"]={"pairs_recovered":safe+unsafe,"safely_deletable_pairs":safe,"unsafe_pairs":unsafe,
    "note":"safe = no member of the recovering pair is evidence for any other benchmark query (invert_evidence); combined policy = safe-delete (repair .90) where safe, else best non-destructive arm"}
json.dump(rep,open(OUT/"report.json","w"),indent=1)
log(json.dumps(rep,indent=1)); log(f"Outputs -> {OUT}")
