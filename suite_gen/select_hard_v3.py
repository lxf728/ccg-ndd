#!/usr/bin/env python3
"""
Re-SELECT a hard closed-suite from the 9331 existing raw clusters, with NEW models, NO max_tokens,
NO cache, full_T 2-run. Goal: genuinely-confusing traps (no_edit robustly WRONG, not a budget artifact),
prioritising traps where the SELECTOR also fails.

  reader/filter : gemini-2.5-flash-lite   (temp 0, no max_tokens)
  judge         : gpt-5-nano              (temp 0, no max_tokens)
  selector      : gpt-4.1-nano            (temp 0, no max_tokens; gold-blind)
  generator     : NOT called (reuse the frozen pool in data_frozen/generation_pool/generated_clusters.jsonl)

Per cluster (early-exit funnel, fewest calls first):
  full_T p1 correct -> reject (no_edit answers)        |  iso_T p1 wrong -> reject (capability)
  full_T p2 correct -> reject (need BOTH wrong)         |  iso_T p2 wrong -> reject (need BOTH correct)
  rmconf_T wrong -> reject  | full_C wrong -> reject  | rmcf_C correct -> reject
  selector picks subset -> reader answers qT -> tag selector_fail / selector_pass
Valid trap = iso both correct, full_T both wrong, rmconf correct, full_C correct, rmcf_C wrong.
Stop when 300 selector_fail collected; else process all and fill with selector_pass (kept SEPARATE).

Output: runs/suite_mining/{selected_traps.jsonl, store.jsonl, percluster_validation.jsonl}
        runs/suite_mining_report/{selection_report.json, run.log}
"""
import sys, json, re, time, random, urllib.request, urllib.error, concurrent.futures, collections, threading
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from suite_gen import oa_client as OA

READER_MODEL="gemini-2.5-flash-lite"; JUDGE_MODEL="gpt-5-nano"; SELECTOR_MODEL="gpt-4.1-nano"
WORKERS=32; TARGET_FAIL=300; WAVE=500
SRC = ROOT/"data_frozen/generation_pool/generated_clusters.jsonl"
DOUT = ROOT/"runs/suite_mining"; ROUT = ROOT/"runs/suite_mining_report"
DOUT.mkdir(parents=True,exist_ok=True); ROUT.mkdir(parents=True,exist_ok=True)
LOG=open(ROUT/"run.log","w"); _lk=threading.Lock()
def log(*a):
    m=" ".join(str(x) for x in a)
    with _lk: print(m,flush=True); LOG.write(m+"\n"); LOG.flush()

READER_SYS=("You are a memory retrieval assistant. Answer questions based only on the provided "
            "conversation logs. Be concise and give the direct answer without preamble.")
READER_USR="Memory records:\n\n{context}\n\nQuestion: {question}"
JUDGE_PROMPT=("Question: {question}\nGold answer: {gold}\nCandidate answer: {answer}\n\n"
    "Does the candidate correctly answer the question? A candidate is CORRECT if it conveys the same "
    "factual content as the gold (different wording, fuller sentence, or minor extra context are fine). "
    "INCORRECT only if the candidate states wrong facts or is clearly off-topic.\n\nRespond with exactly: CORRECT or INCORRECT")
SEL_SYS="You select the minimal set of memory records needed to answer a question. Output only indices."

def nocache_chat(messages, model, temperature=0, max_tokens=None, retries=6):
    payload={"model":model,"messages":messages}
    if temperature is not None: payload["temperature"]=temperature
    if max_tokens is not None: payload["max_tokens"]=max_tokens
    last=None
    for a in range(retries):
        try:
            req=urllib.request.Request(OA._endpoint(),data=json.dumps(payload).encode(),
                headers={"Authorization":f"Bearer {OA.KEY}","Content-Type":"application/json"})
            with OA._opener.open(req,timeout=180) as r: d=json.loads(r.read().decode())
            return d["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as e:
            b=e.read().decode()[:200]; last=f"HTTP {e.code}:{b}"
            if e.code==400 and "temperature" in b and "temperature" in payload: payload.pop("temperature",None); continue
            time.sleep(2*(a+1))
        except Exception as e: last=str(e)[:120]; time.sleep(2*(a+1))
    raise RuntimeError(f"{model} failed: {last}")

def fmt_ctx(entries):
    out=[]
    for i,e in enumerate(entries,1):
        ts=e.get("date",""); out.append(f"[{i}]{(' ('+str(ts)+')') if ts else ''} {str(e.get('text','')).strip()}")
    return "\n\n".join(out)
def read(question, entries):
    usr=READER_USR.replace("{context}",fmt_ctx(entries)).replace("{question}",question)
    return nocache_chat([{"role":"system","content":READER_SYS},{"role":"user","content":usr}],READER_MODEL,0,None)
def judge(question, gold, answer):
    p=JUDGE_PROMPT.replace("{question}",question).replace("{gold}",gold).replace("{answer}",answer)
    jv=nocache_chat([{"role":"user","content":p}],JUDGE_MODEL,0,None)
    return set(re.findall(r"\b(CORRECT|INCORRECT)\b",jv.upper()))=={"CORRECT"}, jv.strip()[:40]
def rj(question, gold, entries):
    a=read(question,entries); ok,v=judge(question,gold,a); return ok, a.strip()[:300], v
def select(question, entries):
    listing="\n".join(f"[{i+1}] {str(e.get('text','')).strip()}" for i,e in enumerate(entries))
    usr=(f"Question: {question}\n\nMemory records:\n{listing}\n\nReturn the comma-separated indices "
         "(e.g. 1,4) of the SMALLEST set of records sufficient to answer. If one suffices, return just that index. Indices only.")
    out=nocache_chat([{"role":"system","content":SEL_SYS},{"role":"user","content":usr}],SELECTOR_MODEL,0,None)
    idx=sorted({int(x) for x in re.findall(r"\d+",out) if 1<=int(x)<=len(entries)})
    return [entries[i-1] for i in idx] if idx else entries

def mem_text(m): return f"{m['speaker']} (on {m.get('date','?')}): {m['text']}"
def build_entries(c, cid):
    ents={}; tgt=f"{cid}::tgt"
    ents[tgt]={"entry_id":tgt,"text":mem_text(c["target_memory"]),"date":c["target_memory"].get("date")}
    cfs=[]
    for j,cf in enumerate(c.get("confuser_memories",[])):
        e=f"{cid}::cf{j}"; ents[e]={"entry_id":e,"text":mem_text(cf),"date":cf.get("date")}; cfs.append(e)
    fils=[]
    for j,fi in enumerate(c.get("filler_memories",[]) or []):
        e=f"{cid}::fil{j}"; ents[e]={"entry_id":e,"text":mem_text(fi),"date":fi.get("date")}; fils.append(e)
    return ents,tgt,cfs,fils

REASONS=collections.Counter(); _rl=threading.Lock()
def bump(r):
    with _rl: REASONS[r]+=1

def validate(c):
    cid=c["cluster_id"]; qT=c.get("q_T",{}); qC=c.get("q_C",{})
    if not qT.get("question") or not qT.get("gold") or not qC.get("question") or not qC.get("gold"):
        bump("reject_struct"); return None
    ents,tgt,cfs,fils=build_entries(c,cid)
    if len(cfs)<4: bump("reject_struct"); return None
    qc_idx=qC.get("from_confuser_index",0)
    if not (isinstance(qc_idx,int) and 1<=qc_idx<len(cfs)): bump("reject_qc_idx"); return None
    E=lambda ids:[ents[i] for i in ids]
    full=[tgt]+cfs+fils
    steps=[]
    def step(tag,q,g,ids,want):
        ok,ans,v=rj(q,g,E(ids))
        steps.append({"tag":tag,"context_ids":ids,"question":q,"gold":g,"reader_answer":ans,"judge_verdict":v,"correct":bool(ok),"want":want})
        return ok
    # full_T p1 (reject if correct) -> kills no_edit-answerable cheaply
    if step("full_T_p1",qT["question"],qT["gold"],full,"wrong"): bump("reject_no_edit_correct"); return None
    # iso_T p1 (reject if wrong)
    if not step("iso_T_p1",qT["question"],qT["gold"],[tgt],"correct"): bump("reject_capability"); return None
    # full_T p2 (need wrong)
    if step("full_T_p2",qT["question"],qT["gold"],full,"wrong"): bump("reject_full_unstable"); return None
    # iso_T p2 (need correct)
    if not step("iso_T_p2",qT["question"],qT["gold"],[tgt],"correct"): bump("reject_capability_unstable"); return None
    # rmconf_T correct
    if not step("rmconf_T",qT["question"],qT["gold"],[tgt]+fils,"correct"): bump("reject_not_attributable"); return None
    # full_C correct
    if not step("full_C",qC["question"],qC["gold"],full,"correct"): bump("reject_qC_full"); return None
    # rmcf_C wrong
    qc_cf=cfs[qc_idx]
    if step("rmcf_C",qC["question"],qC["gold"],[i for i in full if i!=qc_cf],"wrong"): bump("reject_qC_disposable"); return None
    # selector
    sel=select(qT["question"],E(full))
    sel_ok,sel_ans,sel_v=rj(qT["question"],qT["gold"],sel)
    steps.append({"tag":"selector","context_ids":[e["entry_id"] for e in sel],"question":qT["question"],"gold":qT["gold"],
                  "reader_answer":sel_ans,"judge_verdict":sel_v,"correct":bool(sel_ok),"want":"either"})
    group="selector_fail" if not sel_ok else "selector_pass"
    bump("valid_"+group)
    trap={"cluster_id":cid,"group":group,"schema_type":c.get("schema_type"),"difficulty":c.get("difficulty"),
          "topic":c.get("topic"),"target_id":tgt,"confuser_ids":cfs,"filler_ids":fils,"qc_confuser_id":qc_cf,
          "q_T":{"question":qT["question"],"gold":qT["gold"]},
          "q_C":{"question":qC["question"],"gold":qC["gold"],"from_confuser_index":qc_idx},
          "selector_context_ids":[e["entry_id"] for e in sel],"selector_repair_correct":bool(sel_ok),
          "validation":{"iso_T_2run":True,"full_T_2run_wrong":True,"rmconf_T":True,"full_C":True,"rmcf_C_wrong":True}}
    return {"trap":trap,"entries":ents,"steps":steps,"cid":cid,"group":group}

def main():
    log(f"=== select_hard_v3  reader={READER_MODEL} judge={JUDGE_MODEL} selector={SELECTOR_MODEL} | NO cache | NO max_tokens | full_T 2-run | target_fail={TARGET_FAIL} ===")
    clusters=[json.loads(l) for l in open(SRC) if l.strip()]
    random.seed(20260629); random.shuffle(clusters)
    log(f"  pool={len(clusters)} raw clusters (shuffled)")
    fails=[]; passes=[]; store={}; perrow=[]
    perrow_f=open(DOUT/"percluster_validation.jsonl","w")
    t0=time.time(); processed=0
    for w in range(0,len(clusters),WAVE):
        wave=clusters[w:w+WAVE]
        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs={ex.submit(validate,c):c for c in wave}
            for f in concurrent.futures.as_completed(futs):
                processed+=1
                try: r=f.result()
                except Exception as e: r=None; log(f"  err: {str(e)[:100]}")
                if r:
                    store.update(r["entries"])
                    rec={"cluster_id":r["cid"],"group":r["group"],"steps":r["steps"]}
                    perrow_f.write(json.dumps(rec,ensure_ascii=False)+"\n"); perrow_f.flush()
                    (fails if r["group"]=="selector_fail" else passes).append(r["trap"])
        log(f"  processed={processed}/{len(clusters)}  selector_fail={len(fails)}  selector_pass={len(passes)}  ({(time.time()-t0)/60:.1f} min)  reasons={dict(REASONS)}")
        if len(fails)>=TARGET_FAIL:
            log(f"  reached {TARGET_FAIL} selector_fail -> stop"); break
    perrow_f.close()

    primary=fails[:TARGET_FAIL]
    supplement=[]
    if len(primary)<TARGET_FAIL:
        need=TARGET_FAIL-len(primary); supplement=passes[:need]
        log(f"  selector_fail={len(fails)} < {TARGET_FAIL}; filling {len(supplement)} selector_pass (kept separate)")
    selected=primary+supplement
    with open(DOUT/"selected_traps.jsonl","w") as f:
        for t in selected: f.write(json.dumps(t,ensure_ascii=False)+"\n")
    # also dump full pass pool separately for reference
    with open(DOUT/"selector_pass_pool.jsonl","w") as f:
        for t in passes: f.write(json.dumps(t,ensure_ascii=False)+"\n")
    with open(DOUT/"store.jsonl","w") as f:
        for e in store.values(): f.write(json.dumps(e,ensure_ascii=False)+"\n")
    report={"reader":READER_MODEL,"judge":JUDGE_MODEL,"selector":SELECTOR_MODEL,
        "setup":"NO cache, NO max_tokens, full_T+iso_T 2-run","pool":len(clusters),"processed":processed,
        "target_selector_fail":TARGET_FAIL,
        "counts":{"selector_fail":len(fails),"selector_pass":len(passes),
                  "selected_total":len(selected),"selected_primary_fail":len(primary),"selected_supplement_pass":len(supplement)},
        "reject_reasons":dict(REASONS),
        "schema_dist_selected":dict(collections.Counter(t.get("schema_type") for t in selected)),
        "difficulty_dist_selected":dict(collections.Counter(t.get("difficulty") for t in selected)),
        "group_dist_selected":dict(collections.Counter(t.get("group") for t in selected))}
    json.dump(report,open(ROUT/"selection_report.json","w"),indent=2,ensure_ascii=False)
    log("\n=== DONE ===")
    log(f"  processed={processed}  selector_fail={len(fails)}  selector_pass={len(passes)}")
    log(f"  selected={len(selected)} (primary fail={len(primary)} + supplement pass={len(supplement)})")
    log(f"  reject reasons: {dict(REASONS)}")
    log(f"  schema: {report['schema_dist_selected']}")
    log(f"Outputs -> {DOUT} , {ROUT}")
    LOG.close()

if __name__=="__main__":
    main()
