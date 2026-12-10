#!/usr/bin/env python3
"""
D2: natural trap-level RISK prediction — can a CHEAP score flag which (query, retrieved-context)
pairs will confuse the reader, at natural base rates (~10-25%), BEFORE running the audit?
Rows: kgrowth S+M, K in {5,10,20}, final in {no_failure, confusion} (any subtype).
Features per row (all gold-free, ONE reader forward, NO LOO):
  surface aggregates over the K memories: emb_cos_q / pair_max / pair_top2mean / jac_q stats
  mechanism-grounded single-forward: first-answer-token entropy, top1-top2 logprob gap,
  logP(top1), plus answer length. (Decision-token margin is THE mechanistic signal.)
Reader: Qwen3-8B one GPU. NOTE label = gemini-flash-lite confusion (cross-reader; stated).
Also saves qwen_greedy answer for a same-reader label variant.
Output: results/predictor/natural_risk/{rows.jsonl}
"""
import os, sys, json, time, re
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel

ROOT=str(Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT)
if f"{ROOT}/experiments" not in sys.path:
    sys.path.append(f"{ROOT}/experiments")  # lets shared helpers resolve sibling imports
try:
    from experiments import natural_v2_common as NC
except ImportError:
    try:
        from mechanism import natural_v2_common as NC
    except ImportError:
        import natural_v2_common as NC
QWEN=os.environ.get("CCG_READER_MODEL_PATH","Qwen/Qwen3-8B")
BGE=os.environ.get("CCG_EMBED_MODEL_PATH","BAAI/bge-m3")
OUTD=f"{ROOT}/results/predictor/natural_risk"; os.makedirs(OUTD,exist_ok=True)
FEAT=f"{OUTD}/rows.jsonl"
NEG_CAP=int(os.environ.get("NEG_CAP","160"))
def log(*a): print(*a,flush=True)

jobs=[]
import random as _rnd
for ds,dskey in [("LongMemEval-S","longmemeval"),("LongMemEval-M","longmemeval_m")]:
    perrow=f"{ROOT}/results/longterm/kgrowth_glite_nano_2run/{dskey}_perrow.jsonl"
    rows=[json.loads(l) for l in open(perrow)]
    store,em,queries=NC.load_processed(ds); ctx=NC.load_ctx_cache(ds)
    pos=[r for r in rows if r["final"]=="confusion" and r["K"] in (5,10,20)]
    neg=[r for r in rows if r["final"]=="no_failure" and r["K"] in (5,10,20)]
    _rnd.Random(13).shuffle(neg); neg=neg[:NEG_CAP//2]
    for r in pos+neg:
        qid=str(r["qid"])
        if qid not in ctx or qid not in queries: continue
        q=queries[qid].get("question") or queries[qid].get("question_text")
        gold=queries[qid].get("answer") or queries[qid].get("gold")
        if not q or gold is None: continue
        jobs.append(dict(ds=dskey,qid=qid,K=r["K"],label=int(r["final"]=="confusion"),
                         subtype=r.get("confusion_subtype"),entries=ctx[qid][:r["K"]],q=q,gold=str(gold)))
log(f"jobs={len(jobs)} pos={sum(j['label'] for j in jobs)}")

done=set()
if os.path.exists(FEAT):
    for l in open(FEAT):
        try:
            r=json.loads(l); done.add((r["ds"],r["qid"],r["K"]))
        except Exception: pass

tok=AutoTokenizer.from_pretrained(QWEN)
model=AutoModelForCausalLM.from_pretrained(QWEN,torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",device_map="cuda:0"); model.eval()
btok=AutoTokenizer.from_pretrained(BGE)
bmodel=AutoModel.from_pretrained(BGE,torch_dtype=torch.float16,device_map="cuda:0"); bmodel.eval()

@torch.no_grad()
def emb(texts):
    out=[]
    for i in range(0,len(texts),16):
        enc=btok(texts[i:i+16],padding=True,truncation=True,max_length=512,return_tensors="pt").to("cuda:0")
        h=bmodel(**enc).last_hidden_state[:,0]
        out.append(torch.nn.functional.normalize(h,dim=-1).float().cpu().numpy())
    return np.concatenate(out,0)

SYS=("You are answering a question using a set of memory records. Each record has a date. "
     "Read all records and answer with the single most accurate value. Answer concisely.")
STOP=set("a an the is are was were of in on at to for and or i my me it that this".split())
def cw(s): return set(w for w in re.findall(r"[a-z0-9]+",s.lower()) if w not in STOP)
def jac(a,b): return len(a&b)/len(a|b) if a and b else 0.0

def build_prompt(mems,q):
    body="Memory records:\n"
    for k,(mid,text,date) in enumerate(mems):
        body+=f"[{k+1}] ({date}) {text}\n"
    user=body+f"\nQuestion: {q}\nAnswer with the single value only.\nAnswer:"
    return tok.apply_chat_template([{"role":"system","content":SYS},{"role":"user","content":user}],
            tokenize=False,add_generation_prompt=True,enable_thinking=False)

@torch.no_grad()
def forward_feats(ptext):
    enc=tok(ptext,return_tensors="pt").to("cuda:0")
    T=enc.input_ids.shape[1]
    out=model(**enc,use_cache=False)
    lp=torch.log_softmax(out.logits[0,-1].float(),-1)
    top=torch.topk(lp,5)
    p=torch.softmax(out.logits[0,-1].float(),-1)
    ent=float(-(p*torch.log(p+1e-12)).sum())
    g=model.generate(**enc,max_new_tokens=14,do_sample=False,temperature=None,top_p=None,top_k=None,
                     pad_token_id=tok.eos_token_id)
    ans=tok.decode(g[0][T:],skip_special_tokens=True).strip()
    return dict(first_tok_entropy=ent,
                top12_gap=float(top.values[0]-top.values[1]),
                top13_gap=float(top.values[0]-top.values[2]),
                logp_top1=float(top.values[0])), ans

fout=open(FEAT,"a"); t0=time.time(); n=0
for j in jobs:
    key=(j["ds"],j["qid"],j["K"])
    if key in done: continue
    mems=[(str(e["entry_id"]),str(e["text"])[:1200],str(e.get("timestamp",""))) for e in j["entries"]]
    try:
        E=emb([j["q"]]+[m[1] for m in mems]); qv=E[0]; M=E[1:]
        cos=M@qv; pair=M@M.T; np.fill_diagonal(pair,-1)
        qw=cw(j["q"]); jacs=[jac(qw,cw(m[1])) for m in mems]
        pf,ans=forward_feats(build_prompt(mems,j["q"]))
        row=dict(ds=j["ds"],qid=j["qid"],K=j["K"],label=j["label"],subtype=j["subtype"],
            emb_max=float(cos.max()),emb_mean=float(cos.mean()),emb_std=float(cos.std()),
            emb_top2gap=float(np.sort(cos)[-1]-np.sort(cos)[-2]) if len(cos)>1 else 0.0,
            pair_max=float(pair.max()),pair_mean=float(pair[pair>-1].mean()),
            jac_max=float(max(jacs)),jac_mean=float(np.mean(jacs)),
            n_mem=len(mems),qwen_answer=ans,
            qwen_wrong=int(str(j["gold"]).lower().strip() not in ans.lower()),
            **pf)
        fout.write(json.dumps(row,ensure_ascii=False)+"\n"); fout.flush(); n+=1
        if n%25==0: log(f"  {n} ({(time.time()-t0)/60:.1f} min)")
    except Exception as e:
        log(f"  ERR {key} {type(e).__name__} {str(e)[:100]}")
fout.close()
log(f"DONE risk rows={n} -> {OUTD}")
