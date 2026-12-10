#!/usr/bin/env python3
"""
F3: COLLATERAL OF THE RECIPE ON HEALTHY QUERIES.
Deployment question: does read-time selection / CAS hurt the queries that were fine?
Sample: 120 no_failure rows (stable-correct in the K-growth audit), S+M, K in {20,50}.
Arms (2-run, audit stack: reader gemini-2.5-flash-lite, judge gpt-5-nano):
  no_edit (stability control), qas_selector, cas (selector over E1-enriched store),
  enrich_indep (write-time only).
Metric: retention = P(still correct). Output: results/longterm/healthy_collateral/
"""
import os, sys, json, re, time, random, urllib.request, urllib.error, threading, concurrent.futures
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments import natural_v2_common as NC
OUT=ROOT/"results/longterm/healthy_collateral"; OUT.mkdir(parents=True,exist_ok=True)
PER=OUT/"per_case.jsonl"; EXTRA=OUT/"enrich_extra.jsonl"
KEY=os.environ.get("OPENAI_API_KEY",""); BASE=(os.environ.get("OPENAI_BASE_URL", "").rstrip("/") + "/chat/completions") if os.environ.get("OPENAI_BASE_URL") else ""
READER="gemini-2.5-flash-lite"; JUDGE="gpt-5-nano"; GEN="gpt-5.4-mini"; SEL="gpt-4.1-mini"; WORKERS=10
_lk=threading.Lock(); LOG=open(OUT/"run.log","a")
def log(*a):
    m=" ".join(str(x) for x in a)
    with _lk: print(m,flush=True); LOG.write(m+"\n"); LOG.flush()
_proxy=os.environ.get("https_proxy") or ""
_op=urllib.request.build_opener(urllib.request.ProxyHandler({"http":_proxy,"https":_proxy}) if _proxy else urllib.request.ProxyHandler({}))
def chat(messages, model, json_mode=False, retries=6):
    payload={"model":model,"messages":messages,"temperature":0}
    if json_mode: payload["response_format"]={"type":"json_object"}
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
            if e.code==400 and "response_format" in b: payload.pop("response_format",None); continue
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
def select(q,entries):
    s=sorted(entries,key=lambda e:(str(e.get("timestamp","")),str(e.get("session_id","")),
                                   int(e.get("round_id",0) or 0),int(e.get("chunk_idx",0) or 0)))
    listing="\n".join(f"[{i+1}] {str(e.get('text','')).strip()[:400]}" for i,e in enumerate(s))
    out=chat([{"role":"system","content":"You select the minimal set of memory records needed to answer a question. Output only indices."},
              {"role":"user","content":f"Question: {q}\n\nMemory records:\n{listing}\n\nReturn the comma-separated indices of the SMALLEST set of records sufficient to answer. If one suffices, return just that index. Indices only."}],SEL)
    idx=sorted({int(x) for x in re.findall(r"\d+",out) if 1<=int(x)<=len(s)})
    return [s[i-1] for i in idx] if idx else entries
def enrich_one(text,ts):
    usr=("Rewrite the memory record below to be self-contained and unambiguous: resolve every relative "
         "time expression to an absolute date using the record's own timestamp; name the specific "
         "person/entity/event explicitly; keep ALL and ONLY the original facts (invent nothing, answer "
         "no question); keep the original speaker format.\n\n"
         f"Record timestamp: {ts}\nRecord:\n{text}\n\n"+'Output JSON: {"rewritten":"..."}')
    try:
        raw=chat([{"role":"system","content":"You rewrite memory records to be self-contained and unambiguous WITHOUT adding new facts. Output only JSON."},
                  {"role":"user","content":usr}],GEN,json_mode=True)
        rw=json.loads(re.search(r"\{.*\}",raw,re.DOTALL).group(0)).get("rewritten","")
        if isinstance(rw,str) and rw.strip(): return rw
    except Exception: pass
    return text

emap={}
for p in (ROOT/"results/longterm/same_reader_natural_repair/enrich_map.jsonl",EXTRA):
    if p.exists():
        for l in open(p):
            try:
                r=json.loads(l); emap[r["id"]]=r["rw"]
            except Exception: pass
jobs=[]
rnd=random.Random(13)
for ds,dk in [("LongMemEval-S","longmemeval"),("LongMemEval-M","longmemeval_m")]:
    rows=[json.loads(l) for l in open(ROOT/f"results/longterm/kgrowth_glite_nano_2run/{dk}_perrow.jsonl")]
    ctx=NC.load_ctx_cache(ds); store,em,queries=NC.load_processed(ds)
    ok=[r for r in rows if r["final"]=="no_failure" and r["K"] in (20,50)
        and str(r["qid"]) in ctx and str(r["qid"]) in queries]
    rnd.shuffle(ok)
    for r in ok[:60]:
        qid=str(r["qid"])
        q=queries[qid].get("question") or queries[qid].get("question_text")
        g=str(queries[qid].get("answer") or queries[qid].get("gold"))
        jobs.append(dict(ds=dk,qid=qid,K=r["K"],q=q,gold=g,entries=[dict(e) for e in ctx[qid][:r["K"]]]))
log(f"=== healthy_collateral | jobs={len(jobs)} ===")
need={str(e["entry_id"]):(str(e.get("text","")),str(e.get("timestamp",""))) for j in jobs for e in j["entries"] if str(e["entry_id"]) not in emap}
log(f"enrich increments: {len(need)}")
if need:
    fx=open(EXTRA,"a")
    def workE(item):
        i,(t,ts)=item; return i,enrich_one(t,ts)
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as ex:
        for i,rw in ex.map(workE,sorted(need.items())):
            with _lk: fx.write(json.dumps({"id":i,"rw":rw},ensure_ascii=False)+"\n"); fx.flush()
            emap[i]=rw
    fx.close()
done=set()
if PER.exists():
    for l in open(PER):
        try:
            r=json.loads(l); done.add((r["ds"],r["qid"],r["K"],r["arm"]))
        except Exception: pass
fp=open(PER,"a")
def rec(j,arm,entries):
    if (j["ds"],j["qid"],j["K"],arm) in done: return
    ok=rj2(j["q"],j["gold"],entries)
    with _lk: fp.write(json.dumps(dict(ds=j["ds"],qid=j["qid"],K=j["K"],arm=arm,correct=bool(ok)))+"\n"); fp.flush()
def swap(entries): return [{**e,"text":emap.get(str(e["entry_id"]),e["text"])} for e in entries]
def work(j):
    rec(j,"no_edit",j["entries"])
    rec(j,"enrich_indep",swap(j["entries"]))
    if (j["ds"],j["qid"],j["K"],"qas_selector") not in done: rec(j,"qas_selector",select(j["q"],j["entries"]))
    if (j["ds"],j["qid"],j["K"],"cas") not in done: rec(j,"cas",select(j["q"],swap(j["entries"])))
t0=time.time(); nd=0
with concurrent.futures.ThreadPoolExecutor(WORKERS) as ex:
    futs=[ex.submit(work,j) for j in jobs]
    for f in concurrent.futures.as_completed(futs):
        try:
            f.result(); nd+=1
            if nd%20==0: log(f"  {nd}/{len(jobs)} ({(time.time()-t0)/60:.1f} min)")
        except Exception as e: log(f"ERR {str(e)[:120]}")
fp.close()
rs=[json.loads(l) for l in open(PER)]
by={}
for r in rs: by.setdefault(r["arm"],[]).append(r["correct"])
rep={a:{"n":len(v),"retention":round(sum(v)/len(v),4)} for a,v in sorted(by.items())}
rep["note"]="Retention on previously stable-correct (no_failure) natural rows, K in {20,50}; audit stack; 2-run."
json.dump(rep,open(OUT/"report.json","w"),indent=1)
log(json.dumps(rep,indent=1)); log(f"Outputs -> {OUT}")
