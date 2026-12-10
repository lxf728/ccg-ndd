#!/usr/bin/env python3
"""
R4 / critique #4: NATURAL PRESERVATION PROBES (solve the n=7 deletion-trap weakness).
For each of the 225 single-source natural confusers c, AUTO-GENERATE a preservation probe
q_C answerable from c alone, validate answerability, then measure whether deletion vs NDD-enrich
preserve q_C -- giving a POWERED natural deletion trap instead of the incidental n=7.

Pipeline (all same audit stack; protocol matches the K-growth audit):
 1. generate q_C + gold_C from c (gen=gpt-5.4-mini);
 2. validate: reader answers q_C correctly from {c} alone AND from {enrich(c)} alone (2-run) -> keep;
 3. for kept probes, in q_C's own retrieved context (top-K containing c): preserve under
    intact / deleted(c) / enriched(c), 2-run.
Reader=gemini-2.5-flash-lite, judge=gpt-5-nano. Reuses E1 enrich_map for enrich(c).
STATUS: ready-to-run (set OPENAI_API_KEY and OPENAI_BASE_URL). ~6-8K calls.
Output: results/longterm/natural_preservation_probe/{probes.jsonl,per_pair.jsonl,report.json}
"""
import os, sys, json, re, time, urllib.request, urllib.error, threading, concurrent.futures
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments import natural_v2_common as NC
OUT=ROOT/"results/longterm/natural_preservation_probe"; OUT.mkdir(parents=True,exist_ok=True)
PROBES=OUT/"probes.jsonl"; PER=OUT/"per_pair.jsonl"
KEY=os.environ.get("OPENAI_API_KEY",""); BASE=(os.environ.get("OPENAI_BASE_URL", "").rstrip("/") + "/chat/completions") if os.environ.get("OPENAI_BASE_URL") else ""
READER="gemini-2.5-flash-lite"; JUDGE="gpt-5-nano"; GEN="gpt-5.4-mini"; WORKERS=12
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
            with _op.open(req,timeout=180) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as e:
            b=e.read().decode()[:120]; last=f"HTTP {e.code}:{b}"
            if e.code==400 and "temperature" in b: payload.pop("temperature",None); continue
            if e.code==400 and "response_format" in b: payload.pop("response_format",None); continue
            time.sleep(2*(a+1))
        except Exception as e: last=str(e)[:100]; time.sleep(2*(a+1))
    raise RuntimeError(f"{model}: {last}")
RS=("You are a memory retrieval assistant. Answer questions based only on the provided "
    "conversation logs. Be concise and give the direct answer without preamble.")
JP=("Question: {question}\nGold answer: {gold}\nCandidate answer: {answer}\n\n"
    "Does the candidate correctly answer the question? A candidate is CORRECT if it conveys the same "
    "factual content as the gold. INCORRECT only if it states wrong facts or is off-topic.\n\n"
    "Respond with exactly: CORRECT or INCORRECT")
def fmt(entries):
    s=sorted(entries,key=lambda e:(str(e.get("timestamp","")),str(e.get("session_id","")),
                                   int(e.get("round_id",0) or 0),int(e.get("chunk_idx",0) or 0)))
    return "\n\n".join(f"[{i}]{(' ('+str(e.get('timestamp',''))+')') if e.get('timestamp') else ''} {str(e.get('text','')).strip()}"
                       for i,e in enumerate(s,1))
def rj2(q,g,entries):
    def once():
        a=chat([{"role":"system","content":RS},{"role":"user","content":f"Memory records:\n\n{fmt(entries)}\n\nQuestion: {q}"}],READER)
        jv=chat([{"role":"user","content":JP.replace('{question}',q).replace('{gold}',g).replace('{answer}',a)}],JUDGE)
        return set(re.findall(r"\b(CORRECT|INCORRECT)\b",jv.upper()))=={"CORRECT"}
    return once() and once()
def gen_probe(text,ts):
    usr=("Given ONE memory record, write a specific question that is answerable ONLY from this record "
         "(a concrete fact stated in it: a date, name, place, number, or event), plus its gold answer. "
         "The question must not be answerable without this record.\n\n"
         f"Record ({ts}): {text}\n\n"+'Output JSON: {"question":"...","gold":"..."}')
    try:
        raw=chat([{"role":"system","content":"You write probe questions. Output only JSON."},{"role":"user","content":usr}],GEN,json_mode=True)
        o=json.loads(re.search(r"\{.*\}",raw,re.DOTALL).group(0))
        if o.get("question") and o.get("gold"): return str(o["question"]),str(o["gold"])
    except Exception: pass
    return None,None

# enrich map for enrich(c)
emap={}
p=ROOT/"results/longterm/same_reader_natural_repair/enrich_map.jsonl"
if p.exists():
    for l in open(p):
        try:
            r=json.loads(l); emap[r["id"]]=r["rw"]
        except Exception: pass

# gather single-source confusers with their retrieved context per dataset
jobs=[]
for ds,dk in [("LongMemEval-S","longmemeval"),("LongMemEval-M","longmemeval_m"),("LoCoMo","locomo")]:
    rows=[json.loads(l) for l in open(ROOT/f"results/longterm/kgrowth_glite_nano_2run/{dk}_perrow.jsonl")]
    ctx=NC.load_ctx_cache(ds); store,em,queries=NC.load_processed(ds)
    for r in rows:
        if r["final"]!="confusion" or r["confusion_subtype"]!="single_source": continue
        c=r.get("confuser_a") or r.get("confuser_b")
        if not c or str(c) not in store: continue
        qid=str(r["qid"])
        if qid not in ctx: continue
        jobs.append(dict(ds=dk,confuser=str(c),ctx=[dict(e) for e in ctx[qid][:max(10,r["K"])]],
                         text=store[str(c)].get("text",""),ts=str(store[str(c)].get("timestamp",""))))
# dedup by confuser
seen=set(); uniq=[]
for j in jobs:
    if j["confuser"] in seen: continue
    seen.add(j["confuser"]); uniq.append(j)
log(f"=== natural_preservation_probe | unique single-source confusers={len(uniq)} ===")

# Phase 1: generate + validate probes (resumable)
done_probe={}
if PROBES.exists():
    for l in open(PROBES):
        try:
            o=json.loads(l); done_probe[o["confuser"]]=o
        except Exception: pass
fp=open(PROBES,"a")
def make_probe(j):
    if j["confuser"] in done_probe: return done_probe[j["confuser"]]
    q,g=gen_probe(j["text"],j["ts"])
    keep=False
    if q and g:
        c_ent=[{**{"entry_id":j["confuser"]},"text":j["text"],"timestamp":j["ts"]}]
        e_ent=[{**{"entry_id":j["confuser"]},"text":emap.get(j["confuser"],j["text"]),"timestamp":j["ts"]}]
        keep = rj2(q,g,c_ent) and rj2(q,g,e_ent)   # answerable from c alone AND from enrich(c) alone
    o=dict(ds=j["ds"],confuser=j["confuser"],q=q,gold=g,answerable=bool(keep))
    with _lk: fp.write(json.dumps(o,ensure_ascii=False)+"\n"); fp.flush()
    return o
with concurrent.futures.ThreadPoolExecutor(WORKERS) as ex:
    probes=list(ex.map(make_probe,uniq))
fp.close()
kept=[p for p in probes if p.get("answerable")]
log(f"probes generated={len(probes)} answerable-from-c={len(kept)}")

# Phase 2: preservation under intact/deleted/enriched
byc={j["confuser"]:j for j in uniq}
done=set()
if PER.exists():
    for l in open(PER):
        try:
            done.add(json.loads(l)["confuser"])
        except Exception: pass
fper=open(PER,"a")
def preserve(pr):
    c=pr["confuser"]
    if c in done: return
    j=byc[c]; q,g=pr["q"],pr["gold"]; ent=j["ctx"]
    intact=rj2(q,g,ent)
    deleted=rj2(q,g,[e for e in ent if str(e["entry_id"])!=c])
    enr=[{**e,"text":emap.get(c,e["text"])} if str(e["entry_id"])==c else e for e in ent]
    enriched=rj2(q,g,enr)
    with _lk: fper.write(json.dumps(dict(ds=pr["ds"],confuser=c,intact=intact,deleted=deleted,enriched=enriched))+"\n"); fper.flush()
with concurrent.futures.ThreadPoolExecutor(WORKERS) as ex:
    list(ex.map(preserve,kept))
fper.close()
rs=[json.loads(l) for l in open(PER)]
ok=[r for r in rs if r["intact"]]
rep={"n_confusers":len(uniq),"n_probes_answerable":len(kept),"n_intact_correct":len(ok),
     "preserve_after_DELETION":round(sum(r["deleted"] for r in ok)/len(ok),4) if ok else None,
     "preserve_after_ENRICH":round(sum(r["enriched"] for r in ok)/len(ok),4) if ok else None,
     "broken_by_deletion":f"{sum(1 for r in ok if not r['deleted'])}/{len(ok)}",
     "broken_by_enrich":f"{sum(1 for r in ok if not r['enriched'])}/{len(ok)}",
     "note":"Powered natural deletion trap via auto-generated preservation probes; reader/judge=audit stack."}
json.dump(rep,open(OUT/"report.json","w"),indent=1)
log(json.dumps(rep,indent=1)); log(f"Outputs -> {OUT}")
