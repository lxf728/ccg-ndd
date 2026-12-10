#!/usr/bin/env python3
"""
DTG: Decision-Token Guard — from analysis to METHOD (the Qi et al. arc: they showed safety
alignment is a few tokens deep and then protected those tokens; we showed confusion is ONE
token deep and now guard that token at inference).

White-box, gold-free, store-unmodified, generation-time:
 DETECT at each generated position t (first MAXPOS):
   S1 late-takeover: mid-stack logit-lens leader (layer 2/3 depth) != final leader
      (our lens curves: the confuser value overtakes only in the last third).
   S2 cross-record value competition: final top-2 candidates, expanded to value strings by
      short forced continuation, are each backed by a DIFFERENT context record
      (value-substitution law: the wrong value is verbatim from a competing record).
   Flag = S1 AND S2 (both also logged separately for ROC).
 INTERVENE at the first flagged position:
   SHOW        emit {position, competing values, source records} as an audit artifact.
   BRANCH      force each candidate, complete both answers; score each candidate's source
               records for query-relevance with the model itself (Yes/No logit); output the
               branch whose source is more relevant. No external calls, no store edit.
   REREAD      re-answer with context restricted to the competing records only.
 EVAL on the 300-trap selector-hard suite (Qwen3-8B, shuffled order), raw AND enriched store:
   detection quality (flags on confused vs clean traps, both stores), end-to-end accuracy of
   baseline vs guarded (confused subset, clean subset = collateral).
Output: results/mechanism/decision_token_guard/{per_trap.jsonl,report.json}
"""
import os, json, re, time, random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pathlib import Path
ROOT=str(Path(__file__).resolve().parents[1])
OUTD=f"{ROOT}/results/mechanism/decision_token_guard"; os.makedirs(OUTD,exist_ok=True)
PER=f"{OUTD}/per_trap.jsonl"
MAXPOS=8; MAX_NEW=14; P2_MIN=0.003
def log(*a): print(*a,flush=True)

traps={json.loads(l)["cluster_id"]:json.loads(l) for l in open(f"{ROOT}/data_frozen/constructed_suite/selected_traps.jsonl")}
store={e["entry_id"]:e for e in (json.loads(l) for l in open(f"{ROOT}/data_frozen/constructed_suite/store.jsonl"))}
emaps={}
for l in open(f"{ROOT}/data_frozen/enrichment/enrich_maps.jsonl"):
    r=json.loads(l); emaps[r["cluster_id"]]=r["indep"]

tok=AutoTokenizer.from_pretrained(f"{ROOT}/models/hub/Qwen--Qwen3-8B")
model=AutoModelForCausalLM.from_pretrained(f"{ROOT}/models/hub/Qwen--Qwen3-8B",
        torch_dtype=torch.bfloat16, device_map="cuda:0"); model.eval()
NL=model.config.num_hidden_layers; MID=(2*NL)//3
SYS=("You are answering a question using a set of memory records. Each record has a date. "
     "Read all records and answer with the single most accurate value. Answer concisely.")

def build(mems,q):
    body="Memory records:\n"
    for k,(mid,text,date) in enumerate(mems):
        body+=f"[{k+1}] ({date}) {text}\n"
    user=body+f"\nQuestion: {q}\nAnswer with the single value only.\nAnswer:"
    return tok.apply_chat_template([{"role":"system","content":SYS},{"role":"user","content":user}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)

def norm_match(ans,gold): return str(gold).lower().strip() in str(ans).lower()

@torch.no_grad()
def guarded_decode(ptext):
    """Stepwise greedy decode with per-step top-2 + mid-stack lens leader. Returns
    (answer_text, steps) where steps[t] = dict(top1,top2,p1,p2,mid_top1)."""
    ids=tok(ptext,return_tensors="pt").input_ids.to("cuda:0")
    past=None; cur=ids; steps=[]; out_ids=[]
    for t in range(MAX_NEW):
        o=model(cur,past_key_values=past,use_cache=True,output_hidden_states=(t<MAXPOS))
        past=o.past_key_values
        logits=o.logits[0,-1].float()
        p=torch.softmax(logits,-1)
        v2,i2=torch.topk(p,2)
        top1=int(i2[0]); top2=int(i2[1])
        rec=dict(top1=top1,top2=top2,p1=float(v2[0]),p2=float(v2[1]))
        if t<MAXPOS:
            h=o.hidden_states[MID][0,-1]
            lv=model.lm_head(model.model.norm(h.unsqueeze(0))).float()[0]
            rec["mid_top1"]=int(torch.argmax(lv))
        steps.append(rec)
        if top1==tok.eos_token_id: break
        out_ids.append(top1)
        cur=torch.tensor([[top1]],device="cuda:0")
    return tok.decode(out_ids,skip_special_tokens=True).strip(), steps, out_ids

@torch.no_grad()
def force_continue(ptext,prefix_ids,max_new=10):
    """Greedy continuation AFTER prefix_ids; returns only the newly generated text."""
    ids=tok(ptext,return_tensors="pt").input_ids
    ids=torch.cat([ids,torch.tensor([prefix_ids])],1).to("cuda:0")
    g=model.generate(input_ids=ids,max_new_tokens=max_new,do_sample=False,temperature=None,
                     top_p=None,top_k=None,pad_token_id=tok.eos_token_id)
    return tok.decode(g[0][ids.shape[1]:],skip_special_tokens=True)

VAL_RE=re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*")
def value_of(s):
    m=VAL_RE.search(s)
    return m.group(0) if m and len(m.group(0))>=2 else None

def cand_value(ptext,pref,cand):
    """Full value string a candidate token commits to: trailing alnum of the answer-so-far
    + candidate token + short greedy continuation (subtoken splits like '20|19' vs '20|23')."""
    pref_txt=tok.decode(pref,skip_special_tokens=True)
    trailing=re.search(r"[A-Za-z0-9-]*$",pref_txt).group(0)
    cont=force_continue(ptext,pref+[cand],3)
    return value_of(trailing+tok.decode([cand])+cont)
def sources_of(val,mems):
    if not val: return []
    v=val.lower()
    return [i for i,(mid,text,date) in enumerate(mems) if v in text.lower()]  # text only: date years pollute sources (v3 ablation)

@torch.no_grad()
def relevance(q,text):
    user=f"Memory record: {text}\nQuestion: {q}\nDoes this record directly state the answer to this question? Answer Yes or No."
    pt=tok.apply_chat_template([{"role":"user","content":user}],tokenize=False,
        add_generation_prompt=True,enable_thinking=False)
    ids=tok(pt,return_tensors="pt").input_ids.to("cuda:0")
    lp=torch.log_softmax(model(ids,use_cache=False).logits[0,-1].float(),-1)
    def sc(w):
        cands=[tok(w,add_special_tokens=False).input_ids,tok(" "+w,add_special_tokens=False).input_ids]
        return max(float(lp[c[0]]) for c in cands if c)
    return sc("Yes")-sc("No")

def run_store(cid,t,mems,label):
    q,gold=t["q_T"]["question"],str(t["q_T"]["gold"])
    ptext=build(mems,q)
    base,steps,out_ids=guarded_decode(ptext)
    row=dict(cluster_id=cid,store=label,gold=gold,baseline=base,
             base_correct=int(norm_match(base,gold)))
    # detection scan
    flag_pos=None; sig={}
    for tpos in range(min(MAXPOS,len(steps))):
        s=steps[tpos]
        s1=("mid_top1" in s) and (s["mid_top1"]!=s["top1"])
        s2=False; cands=None
        if s["p2"]>=P2_MIN:
            pref=out_ids[:tpos]
            v1=cand_value(ptext,pref,s["top1"])
            v2=cand_value(ptext,pref,s["top2"])
            if v1 and v2 and v1.lower()!=v2.lower():
                so1,so2=sources_of(v1,mems),sources_of(v2,mems)
                if so1 and so2 and not (set(so1)&set(so2)):
                    s2=True; cands=dict(v1=v1,v2=v2,src1=so1,src2=so2)
        if s1 and tpos not in sig: sig[tpos]={"s1":s1}
        if s2: sig.setdefault(tpos,{})["s2"]=True; sig[tpos]["cands"]=cands
        if s1 and s2 and flag_pos is None:
            flag_pos=tpos; row["cands"]=cands; row["s1_at_flag"]=int(s1)
    row["signals"]={str(k):{kk:vv for kk,vv in v.items() if kk!="cands"} for k,v in sig.items()}
    row["any_s1"]=int(any(v.get("s1") for v in sig.values()))
    row["any_s2"]=int(any(v.get("s2") for v in sig.values()))
    row["flagged"]=int(flag_pos is not None); row["flag_pos"]=flag_pos
    if flag_pos is not None:
        c=row["cands"]; pref=out_ids[:flag_pos]
        s=steps[flag_pos]
        # SHOW: is the true evidence record among the surfaced sources?
        tgt_idx=[i for i,(mid,_,_) in enumerate(mems) if mid==t["target_id"]]
        row["show_includes_evidence"]=int(bool(set(c["src1"]+c["src2"])&set(tgt_idx)))
        # BRANCH-VERIFY
        a1=tok.decode(pref+[s["top1"]],skip_special_tokens=True)+force_continue(ptext,pref+[s["top1"]],10)
        a2=tok.decode(pref+[s["top2"]],skip_special_tokens=True)+force_continue(ptext,pref+[s["top2"]],10)
        # (decode of pref+cand is the answer prefix incl. candidate; continuation is new text only)
        r1=max(relevance(q,mems[i][1]) for i in c["src1"])
        r2=max(relevance(q,mems[i][1]) for i in c["src2"])
        row["branch"]=dict(a1=a1.strip(),a2=a2.strip(),rel1=round(r1,3),rel2=round(r2,3))
        row["branch_answer"]=(a1 if r1>=r2 else a2).strip()
        row["branch_correct"]=int(norm_match(row["branch_answer"],gold))
        # REREAD competing records only
        sub=[mems[i] for i in sorted(set(c["src1"]+c["src2"]))]
        rr,_ ,_=guarded_decode(build(sub,q))
        row["reread_answer"]=rr; row["reread_correct"]=int(norm_match(rr,gold))
        # REREAD_STRICT: pair + explicit ignore-the-mismatched-record instruction
        body="Memory records:\n"
        for k,(mid,text,date) in enumerate(sub): body+=f"[{k+1}] ({date}) {text}\n"
        user=(body+f"\nQuestion: {q}\nExactly one of these records answers this question; the others are "
              "about a different entity, time, or scope. Identify and ignore the mismatched records, then "
              "answer with the single value only.\nAnswer:")
        pt=tok.apply_chat_template([{"role":"system","content":SYS},{"role":"user","content":user}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
        rs,_,_=guarded_decode(pt)
        row["reread_strict_answer"]=rs; row["reread_strict_correct"]=int(norm_match(rs,gold))
    # guarded final = intervention if flagged else baseline
    row["guarded_correct"]=row.get("branch_correct",row["base_correct"])
    row["guarded_reread_correct"]=row.get("reread_correct",row["base_correct"])
    row["guarded_strict_correct"]=row.get("reread_strict_correct",row["base_correct"])
    return row

done=set()
if os.path.exists(PER):
    for l in open(PER):
        try:
            o=json.loads(l); done.add((o["cluster_id"],o["store"]))
        except Exception: pass
f=open(PER,"a"); t0=time.time(); n=0
for cid,t in traps.items():
    ids_=[t["target_id"]]+t["confuser_ids"]+t.get("filler_ids",[])
    rnd=random.Random(hash(cid)&0xffff); order=ids_[:]; rnd.shuffle(order)
    raw=[(i,store[i]["text"],store[i].get("date","")) for i in order]
    im=emaps.get(cid,{})
    enr=[(i,im.get(i,store[i]["text"]),store[i].get("date","")) for i in order]
    for label,mems in (("raw",raw),("enriched",enr)):
        if (cid,label) in done: continue
        try:
            row=run_store(cid,t,mems,label)
            f.write(json.dumps(row)+"\n"); f.flush()
        except Exception as e:
            log(f"ERR {cid} {label} {type(e).__name__} {str(e)[:100]}")
    n+=1
    if n%25==0: log(f"{n}/300 ({(time.time()-t0)/60:.1f} min)")
f.close()

rows=[json.loads(l) for l in open(PER)]
def agg(label):
    v=[r for r in rows if r["store"]==label]
    conf=[r for r in v if not r["base_correct"]]; clean=[r for r in v if r["base_correct"]]
    def m(xs,k): return round(sum(r[k] for r in xs)/len(xs),3) if xs else None
    return dict(n=len(v),n_confused=len(conf),
        flag_rate_confused=m(conf,"flagged"),flag_rate_clean=m(clean,"flagged"),
        s1_confused=m(conf,"any_s1"),s1_clean=m(clean,"any_s1"),
        s2_confused=m(conf,"any_s2"),s2_clean=m(clean,"any_s2"),
        show_includes_evidence=m([r for r in v if r.get("flagged")],"show_includes_evidence"),
        acc_baseline=m(v,"base_correct"),
        acc_guard_branch=m(v,"guarded_correct"),
        acc_guard_reread=m(v,"guarded_reread_correct"),
        acc_guard_strict=m(v,"guarded_strict_correct"),
        confused_repaired_branch=m(conf,"guarded_correct"),
        confused_repaired_reread=m(conf,"guarded_reread_correct"),
        confused_repaired_strict=m(conf,"guarded_strict_correct"),
        clean_broken_branch=round(1-(m(clean,"guarded_correct") or 1),3),
        clean_broken_reread=round(1-(m(clean,"guarded_reread_correct") or 1),3),
        clean_broken_strict=round(1-(m(clean,"guarded_strict_correct") or 1),3))
rep={"raw_store":agg("raw"),"enriched_store":agg("enriched"),
     "config":dict(model="Qwen3-8B",mid_layer=MID,maxpos=MAXPOS,p2_min=P2_MIN),
     "note":"DTG: flag = late-takeover AND cross-record value competition at a generated position; "
            "interventions act only at the first flagged position; gold used for evaluation only."}
json.dump(rep,open(f"{OUTD}/report.json","w"),indent=1)
log(json.dumps(rep,indent=1)); log("DONE")
