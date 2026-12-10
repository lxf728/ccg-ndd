#!/usr/bin/env python3
"""
DEEP DIVE Part B (GPU): what happens AT the decision step?
Earlier attention analysis (answer-END position) was ~random. Sharper hypothesis: at the
DECISION step (prefill gold[:lcp]), the model's attention and probability mass reveal a
two-record competition:
 B1 attention at the decision step: mass on confuser records vs the evidence record,
    raw store vs enriched store. Does enrichment shift attention from confuser to evidence?
 B2 probability decomposition at the decision position: P(gold token) vs P(wrong token)
    vs everything else -- a two-horse race? and how enrichment moves the two.
Model Qwen3-8B, eager attention, same shuffled contexts as the mechanism run; enriched texts
from the enrichment map shipped in data_frozen/enrichment (indep). Single GPU; exits when done.
Output: results/mechanism/decision_step_attention.json (+ per_trap jsonl)
"""
import os, sys, json, time, random
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pathlib import Path
ROOT=str(Path(__file__).resolve().parents[1])
OUTD=f"{ROOT}/results/mechanism"; os.makedirs(OUTD,exist_ok=True)
PER=f"{OUTD}/decision_step_per_trap.jsonl"
def log(*a): print(*a,flush=True)

traps={json.loads(l)["cluster_id"]:json.loads(l) for l in open(f"{ROOT}/data_frozen/constructed_suite/selected_traps.jsonl")}
store={e["entry_id"]:e for e in (json.loads(l) for l in open(f"{ROOT}/data_frozen/constructed_suite/store.jsonl"))}
mech={r["cluster_id"]:r for r in (json.loads(l) for l in open(f"{ROOT}/results/mechanism/shallow_confusion/per_trap.jsonl")) if not r.get("phase2")}
emaps={}
for l in open(f"{ROOT}/data_frozen/enrichment/enrich_maps.jsonl"):
    r=json.loads(l); emaps[r["cluster_id"]]=r["indep"]

tok=AutoTokenizer.from_pretrained(f"{ROOT}/models/hub/Qwen--Qwen3-8B")
model=AutoModelForCausalLM.from_pretrained(f"{ROOT}/models/hub/Qwen--Qwen3-8B",
        torch_dtype=torch.bfloat16, attn_implementation="eager", device_map="cuda:0"); model.eval()
NL=model.config.num_hidden_layers
SYS=("You are answering a question using a set of memory records. Each record has a date. "
     "Read all records and answer with the single most accurate value. Answer concisely.")
def build(mems,q):
    body="Memory records:\n"; spans=[]
    for k,(mid,role,text,date) in enumerate(mems):
        pre=f"[{k+1}] ({date}) "; seg=pre+text
        s=len(body); body+=seg+"\n"; spans.append((mid,role,s+len(pre),s+len(seg)))
    user=body+f"\nQuestion: {q}\nAnswer with the single value only.\nAnswer:"
    text=tok.apply_chat_template([{"role":"system","content":SYS},{"role":"user","content":user}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
    base=text.find(body); assert base>=0
    return text,[(m,r,base+a,base+b) for m,r,a,b in spans]
@torch.no_grad()
def decision_probe(ptext,spans,prefix_ids,gstar,wstar):
    enc=tok(ptext,return_tensors="pt",return_offsets_mapping=True)
    off=enc.pop("offset_mapping")[0].tolist()
    ids=enc["input_ids"]
    if prefix_ids: ids=torch.cat([ids,torch.tensor([prefix_ids])],1)
    ids=ids.to("cuda:0")
    out=model(ids,use_cache=False,output_attentions=True)
    # prob decomposition at decision step
    p=torch.softmax(out.logits[0,-1].float(),-1)
    pg=float(p[gstar]); pw=float(p[wstar]); rest=float(1-pg-pw)
    # attention from decision step over spans (late-layer band, where takeover happens)
    A=torch.stack([out.attentions[l][0,:,-1,:].mean(0) for l in range(2*NL//3,NL)],0).float().cpu().numpy().mean(0)
    res={"conf":0.0,"target":0.0,"filler":0.0}; cnt={"conf":0,"target":0,"filler":0}
    for mid,role,cs,ce in spans:
        idxs=[i for i,(a,b) in enumerate(off) if b>cs and a<ce and b>a]
        if not idxs: continue
        key="conf" if role=="confuser" else ("target" if role=="target" else "filler")
        res[key]+=float(A[idxs].mean()); cnt[key]+=1
    att={k:(res[k]/cnt[k] if cnt[k] else 0.0) for k in res}
    return pg,pw,rest,att

done=set()
if os.path.exists(PER):
    for l in open(PER):
        try: done.add(json.loads(l)["cluster_id"])
        except Exception: pass
fout=open(PER,"a"); t0=time.time(); n=0
for cid,r in mech.items():
    if cid in done or not r.get("confused") or "lcp" not in r: continue
    if cid not in traps or cid not in emaps: continue
    t=traps[cid]
    gt=tok(" "+str(r["gold"]).strip(),add_special_tokens=False).input_ids
    wt=tok(" "+str(r["answer"]).strip(),add_special_tokens=False).input_ids
    lcp=r["lcp"]
    if lcp>=len(gt) or lcp>=len(wt): continue
    gstar,wstar=gt[lcp],wt[lcp]
    ids_=[t["target_id"]]+t["confuser_ids"]+t.get("filler_ids",[])
    rnd=random.Random(hash(cid)&0xffff); order=ids_[:]; rnd.shuffle(order)
    mems_raw=[(i,("target" if i==t["target_id"] else ("confuser" if i in t["confuser_ids"] else "filler")),
               store[i]["text"],store[i].get("date","")) for i in order]
    im=emaps[cid]
    mems_enr=[(i,ro,im.get(i,tx),dt) for (i,ro,tx,dt) in mems_raw]
    try:
        pF,sF=build(mems_raw,t["q_T"]["question"])
        pg1,pw1,re1,att1=decision_probe(pF,sF,gt[:lcp],gstar,wstar)
        pE,sE=build(mems_enr,t["q_T"]["question"])
        pg2,pw2,re2,att2=decision_probe(pE,sE,gt[:lcp],gstar,wstar)
        fout.write(json.dumps(dict(cluster_id=cid,
            raw=dict(p_gold=pg1,p_wrong=pw1,p_rest=re1,att=att1),
            enr=dict(p_gold=pg2,p_wrong=pw2,p_rest=re2,att=att2)))+"\n"); fout.flush()
        n+=1
        if n%40==0: log(f"{n} ({(time.time()-t0)/60:.1f} min)")
    except Exception as e:
        log(f"ERR {cid} {type(e).__name__} {str(e)[:90]}")
fout.close()
rows=[json.loads(l) for l in open(PER)]
def agg(cond):
    pg=np.mean([r[cond]["p_gold"] for r in rows]); pw=np.mean([r[cond]["p_wrong"] for r in rows])
    two=np.mean([r[cond]["p_gold"]+r[cond]["p_wrong"] for r in rows])
    ac=np.mean([r[cond]["att"]["conf"] for r in rows]); at=np.mean([r[cond]["att"]["target"] for r in rows])
    pref=np.mean([1.0 if r[cond]["att"]["conf"]>r[cond]["att"]["target"] else 0.0 for r in rows])
    return dict(P_gold=round(float(pg),3),P_wrong=round(float(pw),3),two_horse_mass=round(float(two),3),
                att_per_token_confuser=round(float(ac),5),att_per_token_target=round(float(at),5),
                frac_attends_confuser_more=round(float(pref),3))
rep={"n":len(rows),"raw_store":agg("raw"),"enriched_store":agg("enr"),
     "note":"At the decision step (gold prefix prefilled): probability decomposition over {gold token, wrong token, rest} and late-layer attention per-token mass on confuser vs evidence records; raw vs per-record-enriched store. Qwen3-8B."}
json.dump(rep,open(f"{OUTD}/decision_step_attention.json","w"),indent=1)
log(json.dumps(rep,indent=1)); log("DONE")
