#!/usr/bin/env python3
"""
MECHANISM STUDY: is memory confusion a SHALLOW (first-decision-token) phenomenon?
Methodology transplanted from Qi et al. 2406.05946 ("Safety Alignment Should Be Made More
Than Just a Few Tokens Deep"): per-token divergence localization + prefill counterfactuals
+ layer-wise (logit-lens) takeover analysis. Reader: Qwen3-8B, one GPU.

Per selected trap (300, same as repair table; shuffled ctx order = same seed as ablation):
  FULL = target+confusers+fillers ; ISO = target only.
  W = Qwen greedy answer under FULL (confused iff !match(gold)); G = gold.
  Decision point: longest common token prefix (lcp) of " G" and " W"; g*,w* = diverging tokens.
  A1 margin at decision: logP(g*)-logP(w*) under FULL vs ISO.
  A2 prefill recovery: greedy-continue under FULL after prefilling (i) lcp tokens (format
     commitment, content-neutral), (ii) lcp+1 gold tokens (decision forced) -> completes to G?
  A3 logit lens: per-layer margin_l(g*,w*) at the decision position under FULL (+ISO control):
     which layer does the confuser take over? is gold represented mid-stack then overridden?
  A4 per-token divergence: force-decode G under FULL & ISO; per position t:
     dlogP_t = logP_FULL(G_t) - logP_ISO(G_t). Concentrated at t=lcp (one token deep)?
Phase 2 (--phase2, needs ablation enrich_maps.jsonl): same A1/A3 under ENRICH_INDEP context ->
  does enrichment flip the decision-point margin / shift the takeover layer?
Output: results/mechanism/shallow_confusion/{per_trap.jsonl, report.json}
"""
import os, sys, json, time, random, re
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pathlib import Path
ROOT=str(Path(__file__).resolve().parents[1])
QWEN=os.environ.get("MECH_MODEL", f"{ROOT}/models/hub/Qwen--Qwen3-8B")
OUTD=os.environ.get("MECH_OUT", f"{ROOT}/results/mechanism/shallow_confusion")
os.makedirs(OUTD, exist_ok=True)
PER=f"{OUTD}/per_trap.jsonl"
PHASE2="--phase2" in sys.argv
EMAPS=f"{ROOT}/data_frozen/enrichment/enrich_maps.jsonl"

def log(*a): print(*a, flush=True)

traps=[json.loads(l) for l in open(f"{ROOT}/data_frozen/constructed_suite/selected_traps.jsonl")]
store={e["entry_id"]:e for e in (json.loads(l) for l in open(f"{ROOT}/data_frozen/constructed_suite/store.jsonl"))}
emaps={}
if PHASE2 and os.path.exists(EMAPS):
    for l in open(EMAPS):
        r=json.loads(l); emaps[r["cluster_id"]]=r
log(f"traps={len(traps)} phase2={PHASE2} enrich_maps={len(emaps)}")

tok=AutoTokenizer.from_pretrained(QWEN)
model=AutoModelForCausalLM.from_pretrained(QWEN, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map="cuda:0"); model.eval()
NL=model.config.num_hidden_layers

SYS=("You are answering a question using a set of memory records. Each record has a date. "
     "Read all records and answer with the single most accurate value. Answer concisely.")

def build_prompt(entries,q):
    body="Memory records:\n"
    for k,e in enumerate(entries):
        body+=f"[{k+1}] ({e.get('date','')}) {e['text']}\n"
    user=body+f"\nQuestion: {q}\nAnswer with the single value only.\nAnswer:"
    return tok.apply_chat_template([{"role":"system","content":SYS},{"role":"user","content":user}],
            tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def greedy(ptext, prefix_ids=None, max_new=14):
    ids=tok(ptext,return_tensors="pt").input_ids
    if prefix_ids: ids=torch.cat([ids,torch.tensor([prefix_ids])],1)
    ids=ids.to("cuda:0")
    g=model.generate(input_ids=ids,max_new_tokens=max_new,do_sample=False,temperature=None,
                     top_p=None,top_k=None,pad_token_id=tok.eos_token_id)
    return tok.decode(g[0][ids.shape[1]:],skip_special_tokens=True).strip()

@torch.no_grad()
def next_logprobs(ptext, prefix_ids):
    ids=tok(ptext,return_tensors="pt").input_ids
    if prefix_ids: ids=torch.cat([ids,torch.tensor([prefix_ids])],1)
    ids=ids.to("cuda:0")
    out=model(ids,use_cache=False,output_hidden_states=True)
    lp=torch.log_softmax(out.logits[0,-1].float(),-1)
    # logit lens on all layers at the last position
    lens=[]
    for l in range(1,NL+1):
        h=out.hidden_states[l][0,-1]
        v=model.lm_head(model.model.norm(h.unsqueeze(0))).float()[0]
        lens.append(torch.log_softmax(v,-1))
    return lp,lens

@torch.no_grad()
def force_decode_logprobs(ptext, cont_ids):
    ids=tok(ptext,return_tensors="pt").input_ids
    full=torch.cat([ids,torch.tensor([cont_ids])],1).to("cuda:0")
    lp=torch.log_softmax(model(full,use_cache=False).logits[0].float(),-1)
    plen=ids.shape[1]
    return [lp[plen-1+j,g].item() for j,g in enumerate(cont_ids)]

def toks_of(ans): return tok(" "+str(ans).strip(),add_special_tokens=False).input_ids
def norm_match(ans,gold): return str(gold).lower().strip() in ans.lower()

done=set()
if os.path.exists(PER):
    for l in open(PER):
        try:
            r=json.loads(l)
            if r.get("phase2")==PHASE2: done.add(r["cluster_id"])
        except Exception: pass

fout=open(PER,"a"); t0=time.time(); n=0
for t in traps:
    cid=t["cluster_id"]
    if cid in done: continue
    if PHASE2 and cid not in emaps: continue
    ids_=[t["target_id"]]+t["confuser_ids"]+t.get("filler_ids",[])
    rnd=random.Random(hash(cid)&0xffff); order=ids_[:]; rnd.shuffle(order)
    q,gold=t["q_T"]["question"],str(t["q_T"]["gold"])
    base=[dict(store[i]) for i in order]
    iso=[dict(store[t["target_id"]])]
    if PHASE2:
        im=emaps[cid]["indep"]
        ctx_full=[{**store[i],"text":im.get(i,store[i]["text"])} for i in order]
    else:
        ctx_full=base
    try:
        pF=build_prompt(ctx_full,q); pI=build_prompt(iso,q)
        ansF=greedy(pF)
        confused=int(not norm_match(ansF,gold))
        gt=toks_of(gold)
        rec=dict(cluster_id=cid,phase2=PHASE2,answer=ansF,confused=confused,gold=gold)
        if confused and ansF:
            wt=toks_of(ansF)
            lcp=0
            while lcp<min(len(gt),len(wt)) and gt[lcp]==wt[lcp]: lcp+=1
            rec["lcp"]=lcp
            if lcp<len(gt) and lcp<len(wt):
                gstar,wstar=gt[lcp],wt[lcp]
                lpF,lensF=next_logprobs(pF,gt[:lcp])
                lpI,lensI=next_logprobs(pI,gt[:lcp])
                rec["margin_full"]=float(lpF[gstar]-lpF[wstar])
                rec["margin_iso"]=float(lpI[gstar]-lpI[wstar])
                rec["lens_margin_full"]=[float(lensF[l][gstar]-lensF[l][wstar]) for l in range(NL)]
                rec["lens_margin_iso"]=[float(lensI[l][gstar]-lensI[l][wstar]) for l in range(NL)]
                # prefill counterfactuals
                cont_fmt=greedy(pF,prefix_ids=gt[:lcp]) if lcp>0 else ansF
                rec["recover_at_lcp"]=int(norm_match((tok.decode(gt[:lcp])+cont_fmt) if lcp>0 else cont_fmt,gold))
                cont_dec=greedy(pF,prefix_ids=gt[:lcp+1])
                rec["recover_at_decision"]=int(norm_match(tok.decode(gt[:lcp+1])+cont_dec,gold))
                # per-token gold logprob gap
                fF=force_decode_logprobs(pF,gt); fI=force_decode_logprobs(pI,gt)
                rec["gold_lp_full"]=fF; rec["gold_lp_iso"]=fI
        fout.write(json.dumps(rec)+"\n"); fout.flush()
        n+=1
        if n%25==0: log(f"  {n} done ({(time.time()-t0)/60:.1f} min) confused={confused}")
    except Exception as e:
        log(f"  [{cid}] ERR {type(e).__name__} {str(e)[:120]}")
        continue
fout.close()

# ---------- aggregate ----------
rows=[json.loads(l) for l in open(PER)]
for ph in ([False,True] if PHASE2 else [False]):
    sub=[r for r in rows if r.get("phase2")==ph]
    conf=[r for r in sub if r["confused"] and "margin_full" in r]
    if not sub: continue
    rep={}
    rep["n"]=len(sub); rep["n_confused"]=sum(r["confused"] for r in sub)
    rep["n_analyzable"]=len(conf)
    if conf:
        rep["margin_full_mean"]=round(float(np.mean([r["margin_full"] for r in conf])),3)
        rep["margin_iso_mean"]=round(float(np.mean([r["margin_iso"] for r in conf])),3)
        rep["margin_full_neg_frac"]=round(float(np.mean([r["margin_full"]<0 for r in conf])),3)
        rep["margin_iso_pos_frac"]=round(float(np.mean([r["margin_iso"]>0 for r in conf])),3)
        rep["recover_at_lcp"]=round(float(np.mean([r["recover_at_lcp"] for r in conf])),3)
        rep["recover_at_decision"]=round(float(np.mean([r["recover_at_decision"] for r in conf])),3)
        L=len(conf[0]["lens_margin_full"])
        rep["lens_margin_full_bylayer"]=[round(float(np.mean([r["lens_margin_full"][l] for r in conf])),3) for l in range(L)]
        rep["lens_margin_iso_bylayer"]=[round(float(np.mean([r["lens_margin_iso"][l] for r in conf])),3) for l in range(L)]
        # per-token gap aligned at lcp: gap at decision token vs others
        gaps_dec=[]; gaps_other=[]
        for r in conf:
            for j,(a,b) in enumerate(zip(r["gold_lp_full"],r["gold_lp_iso"])):
                (gaps_dec if j==r["lcp"] else gaps_other).append(a-b)
        rep["gold_lp_gap_at_decision"]=round(float(np.mean(gaps_dec)),3) if gaps_dec else None
        rep["gold_lp_gap_other_positions"]=round(float(np.mean(gaps_other)),3) if gaps_other else None
    key="phase2_enriched" if ph else "phase1_raw"
    js=json.load(open(f"{OUTD}/report.json")) if os.path.exists(f"{OUTD}/report.json") else {}
    js[key]=rep
    json.dump(js,open(f"{OUTD}/report.json","w"),indent=1)
    log(f"\n=== {key} ===")
    for k,v in rep.items():
        if "bylayer" not in k: log(f"  {k}: {v}")
log(f"Outputs -> {OUTD}")
