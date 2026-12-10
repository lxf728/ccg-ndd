#!/usr/bin/env python3
"""
F2: NATURAL DELETION TRAP on LoCoMo.
144 (confuser c, query q') pairs where a K-growth-diagnosed confuser c is itself the
EVIDENCE of another real benchmark query q' (invert_evidence). For each pair, evaluate q'
under three store conditions (2-run, protocol = kgrowth audit; reader gemini-2.5-flash-lite,
judge gpt-5-nano):
  intact   : q''s own retrieved context (top-K containing c)
  deleted  : same context with c removed        <- what a deletion policy does to q'
  enriched : same context with c replaced by its per-record enrichment (from E1 map)
Metric: natural preserve = P(q' correct | deleted) among pairs correct when intact;
enriched should preserve. Converts the deletion trap from constructed design to natural
observation. Pairs filtered to those where c appears in q''s top-K (K=min containing, cap 20).
Output: results/longterm/natural_deletion_trap/{per_pair.jsonl,report.json,run.log}
"""
import os, sys, json, re, time, urllib.request, urllib.error, threading, concurrent.futures
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments import natural_v2_common as NC
OUT=ROOT/"results/longterm/natural_deletion_trap"; OUT.mkdir(parents=True,exist_ok=True)
PER=OUT/"per_pair.jsonl"
KEY=os.environ.get("OPENAI_API_KEY",""); BASE=(os.environ.get("OPENAI_BASE_URL", "").rstrip("/") + "/chat/completions") if os.environ.get("OPENAI_BASE_URL") else ""
READER="gemini-2.5-flash-lite"; JUDGE="gpt-5-nano"; WORKERS=10
_lk=threading.Lock(); LOG=open(OUT/"run.log","a")
def log(*a):
    m=" ".join(str(x) for x in a)
    with _lk: print(m,flush=True); LOG.write(m+"\n"); LOG.flush()
_proxy=os.environ.get("https_proxy") or ""
_op=urllib.request.build_opener(urllib.request.ProxyHandler({"http":_proxy,"https":_proxy}) if _proxy else urllib.request.ProxyHandler({}))
def chat(messages, model, retries=6):
    payload={"model":model,"messages":messages,"temperature":0}
    last=None
    for a in range(retries):
        try:
            req=urllib.request.Request(BASE,data=json.dumps(payload).encode(),
                headers={"Authorization":f"Bearer {KEY}","Content-Type":"application/json"})
            with _op.open(req,timeout=240) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as e:
            b=e.read().decode()[:120]; last=f"HTTP {e.code}:{b}"
            if e.code==400 and "temperature" in b: payload.pop("temperature",None); continue
            time.sleep(2*(a+1))
        except Exception as e: last=str(e)[:100]; time.sleep(2*(a+1))
    raise RuntimeError(f"{model}: {last}")
RS=("You are a memory retrieval assistant. Answer questions based only on "
    "the provided conversation logs. Be concise and give the direct answer without preamble.")
JP=("Question: {question}\nGold answer: {gold}\nCandidate answer: {answer}\n\n"
    "Does the candidate correctly answer the question? "
    "A candidate is CORRECT if it conveys the same factual content as the gold "
    "(different wording, fuller sentence, or minor extra context are fine). "
    "INCORRECT only if the candidate states wrong facts or is clearly off-topic.\n\n"
    "Respond with exactly: CORRECT or INCORRECT")
def fmt(entries):
    s=sorted(entries,key=lambda e:(str(e.get("timestamp","")),str(e.get("session_id","")),
                                   int(e.get("round_id",0) or 0),int(e.get("chunk_idx",0) or 0)))
    return "\n\n".join(f"[{i}]{(' ('+str(e.get('timestamp',''))+')') if e.get('timestamp') else ''} {str(e.get('text','')).strip()}"
                       for i,e in enumerate(s,1))
def rj2(q,g,entries):
    def once():
        a=chat([{"role":"system","content":RS},{"role":"user","content":f"Memory records:\n\n{fmt(entries)}\n\nQuestion: {q}"}],READER)
        jv=chat([{"role":"user","content":JP.replace("{question}",q).replace("{gold}",g).replace("{answer}",a)}],JUDGE)
        return set(re.findall(r"\b(CORRECT|INCORRECT)\b",jv.upper()))=={"CORRECT"}
    return once() and once()

# enrich map (E1 covered LoCoMo confusers by construction)
emap={}
for p in (ROOT/"results/longterm/same_reader_natural_repair/enrich_map.jsonl",):
    if p.exists():
        for l in open(p):
            try:
                r=json.loads(l); emap[r["id"]]=r["rw"]
            except Exception: pass

rows=[json.loads(l) for l in open(ROOT/"results/longterm/kgrowth_glite_nano_2run/locomo_perrow.jsonl")]
confusers=set()
for r in rows:
    if r["final"]=="confusion":
        for c in (r.get("confuser_a"),r.get("confuser_b")):
            if c: confusers.add(str(c))
store,em,queries=NC.load_processed("LoCoMo")
ctx=NC.load_ctx_cache("LoCoMo")
inv=NC.invert_evidence(em,store)
pairs=[]
for c in sorted(confusers):
    for q2 in sorted(inv.get(c,())):
        q2=str(q2)
        if q2 not in queries or q2 not in ctx: continue
        ids=[str(e["entry_id"]) for e in ctx[q2][:20]]
        if c in ids:
            K=max(10,ids.index(c)+1)
            pairs.append((c,q2,K))
log(f"=== natural_deletion_trap LoCoMo | raw pairs 144 -> retrievable pairs={len(pairs)} ===")
done=set()
if PER.exists():
    for l in open(PER):
        try:
            r=json.loads(l); done.add((r["confuser"],r["qid"]))
        except Exception: pass
fp=open(PER,"a")
def work(p):
    c,q2,K=p
    if (c,q2) in done: return
    q=queries[q2].get("question") or queries[q2].get("question_text")
    g=str(queries[q2].get("answer") or queries[q2].get("gold"))
    ents=[dict(e) for e in ctx[q2][:K]]
    intact=rj2(q,g,ents)
    deleted=rj2(q,g,[e for e in ents if str(e["entry_id"])!=c])
    enr=[{**e,"text":emap.get(str(e["entry_id"]),e["text"])} if str(e["entry_id"])==c else e for e in ents]
    enriched=rj2(q,g,enr)
    with _lk: fp.write(json.dumps(dict(confuser=c,qid=q2,K=K,intact=intact,deleted=deleted,
                                       enriched=enriched,c_in_map=c in emap))+"\n"); fp.flush()
t0=time.time(); nd=0
with concurrent.futures.ThreadPoolExecutor(WORKERS) as ex:
    futs=[ex.submit(work,p) for p in pairs]
    for f in concurrent.futures.as_completed(futs):
        try:
            f.result(); nd+=1
            if nd%20==0: log(f"  {nd}/{len(pairs)} ({(time.time()-t0)/60:.1f} min)")
        except Exception as e: log(f"ERR {str(e)[:120]}")
fp.close()
rs=[json.loads(l) for l in open(PER)]
ok=[r for r in rs if r["intact"]]
rep={"n_pairs":len(rs),"n_intact_correct":len(ok),
     "preserve_after_DELETION":round(sum(r["deleted"] for r in ok)/len(ok),4) if ok else None,
     "preserve_after_ENRICH":round(sum(r["enriched"] for r in ok)/len(ok),4) if ok else None,
     "broken_by_deletion":f"{sum(1 for r in ok if not r['deleted'])}/{len(ok)}",
     "broken_by_enrich":f"{sum(1 for r in ok if not r['enriched'])}/{len(ok)}",
     "note":"NATURAL deletion trap: q' are real benchmark queries whose evidence IS a diagnosed confuser; LoCoMo interim; reader/judge = audit stack."}
json.dump(rep,open(OUT/"report.json","w"),indent=1)
log(json.dumps(rep,indent=1)); log(f"Outputs -> {OUT}")
