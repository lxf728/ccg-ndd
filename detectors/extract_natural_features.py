#!/usr/bin/env python3
"""
Natural-edge feature extraction for the TRANSFER test (synthetic-trained predictor -> natural edges).
Data: kgrowth_glite_nano_2run S + M perrow rows with final==confusion, subtype==single_source, K in {5,10,20}.
Context: first-K entries from _ctx_cache_v2. Roles: confuser (recorded confuser_a/b), target (evidence ids), other.
Features: SURFACE + BEHAVIORAL LOO (ans_flip gold-free, dP_self gold-free, dP_gold upper bound)
          + pooled hidden states (last+mid) -> .bin. NO attention (shown ~random on synth; and K=20 ctx too long).
Reader: Qwen3-8B on one GPU. NOTE: edges were diagnosed with gemini-2.5-flash-lite -> this is a
cross-reader + cross-distribution transfer test (state in paper).
Output: results/predictor/natural_features/{features.jsonl,hidden_last.bin,hidden_mid.bin}
"""
import os, sys, json, time, random, re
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
OUTD=f"{ROOT}/results/predictor/natural_features"
os.makedirs(OUTD, exist_ok=True)
FEAT=f"{OUTD}/features.jsonl"; HID_LAST=f"{OUTD}/hidden_last.bin"; HID_MID=f"{OUTD}/hidden_mid.bin"
HDIM=4096
def log(*a): print(*a, flush=True)

jobs=[]
for ds,dskey in [("LongMemEval-S","longmemeval"),("LongMemEval-M","longmemeval_m")]:
    perrow=f"{ROOT}/results/longterm/kgrowth_glite_nano_2run/{dskey}_perrow.jsonl"
    rows=[json.loads(l) for l in open(perrow)]
    store,em,queries=NC.load_processed(ds)
    ctx=NC.load_ctx_cache(ds)
    for r in rows:
        if r["final"]!="confusion" or r["confusion_subtype"]!="single_source": continue
        if r["K"] not in (5,10,20): continue
        qid=str(r["qid"])
        if qid not in ctx or qid not in queries: continue
        entries=ctx[qid][:r["K"]]
        confs={c for c in [r.get("confuser_a"),r.get("confuser_b")] if c}
        ev=set(str(x) for x in em.get(qid,[]))
        q=queries[qid].get("question") or queries[qid].get("question_text")
        gold=queries[qid].get("answer") or queries[qid].get("gold")
        if not q or gold is None: continue
        jobs.append(dict(ds=ds,qid=qid,K=r["K"],entries=entries,confs=confs,ev=ev,q=q,gold=str(gold)))
log(f"natural jobs: {len(jobs)} (S+M, K<=20, single_source)")

done=set()
if os.path.exists(FEAT):
    for l in open(FEAT):
        try:
            rr=json.loads(l); done.add((rr["ds"],rr["qid"],rr["K"]))
        except Exception: pass
log(f"already done: {len(done)}")

log("loading Qwen3-8B ...")
tok=AutoTokenizer.from_pretrained(QWEN)
model=AutoModelForCausalLM.from_pretrained(QWEN, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map="cuda:0"); model.eval()
NL=model.config.num_hidden_layers
btok=AutoTokenizer.from_pretrained(BGE)
bmodel=AutoModel.from_pretrained(BGE, torch_dtype=torch.float16, device_map="cuda:0"); bmodel.eval()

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
def content_words(s): return set(w for w in re.findall(r"[a-z0-9]+",s.lower()) if w not in STOP)
def jac(a,b): return len(a&b)/len(a|b) if a and b else 0.0
YEAR=re.compile(r"\b(19|20)\d{2}\b")
RELT=re.compile(r"\b(ago|last year|last month|next year|later|earlier|recently|yesterday|tomorrow)\b",re.I)

def build_prompt(mems,q):
    body="Memory records:\n"; spans=[]
    for k,(mid,text,date) in enumerate(mems):
        pre=f"[{k+1}] ({date}) "; seg=pre+text
        s=len(body); body+=seg+"\n"; spans.append((s+len(pre),s+len(seg)))
    user=body+f"\nQuestion: {q}\nAnswer with the single value only.\nAnswer:"
    text=tok.apply_chat_template([{"role":"system","content":SYS},{"role":"user","content":user}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
    base=text.find(body); assert base>=0
    return text,[(base+a,base+b) for a,b in spans]

@torch.no_grad()
def gen_answer(ptext):
    enc=tok(ptext,return_tensors="pt").to("cuda:0")
    T=enc["input_ids"].shape[1]
    g=model.generate(**enc,max_new_tokens=16,do_sample=False,temperature=None,top_p=None,top_k=None,
                     pad_token_id=tok.eos_token_id)
    return tok.decode(g[0][T:],skip_special_tokens=True).strip()

@torch.no_grad()
def hidden_pool(ptext,spans):
    enc=tok(ptext,return_tensors="pt",return_offsets_mapping=True)
    off=enc.pop("offset_mapping")[0].tolist()
    enc={k:v.to("cuda:0") for k,v in enc.items()}
    out=model(**enc,output_hidden_states=True,use_cache=False)
    tsets=[[i for i,(a,b) in enumerate(off) if b>cs and a<ce and b>a] for cs,ce in spans]
    hl=out.hidden_states[-1][0].float().cpu().numpy(); hm=out.hidden_states[NL//2][0].float().cpu().numpy()
    return ([hl[i].mean(0) if i else np.zeros(HDIM) for i in tsets],
            [hm[i].mean(0) if i else np.zeros(HDIM) for i in tsets])

@torch.no_grad()
def seq_logprob(ptext,cont):
    ids=tok(ptext,return_tensors="pt").input_ids
    ct=tok(" "+cont.strip(),add_special_tokens=False).input_ids
    if not ct: return 0.0
    full=torch.cat([ids,torch.tensor([ct])],1).to("cuda:0")
    lp=torch.log_softmax(model(full,use_cache=False).logits[0].float(),-1)
    plen=ids.shape[1]
    return sum(lp[plen-1+j,g].item() for j,g in enumerate(ct))

def norm_ans(s): return re.sub(r"\s+"," ",s.lower().strip().rstrip("."))
def norm_match(ans,gold): return str(gold).lower().strip() in ans.lower()

fout=open(FEAT,"a"); fl=open(HID_LAST,"ab"); fm=open(HID_MID,"ab")
t0=time.time(); nerr=0; ndone0=len(done)
for j in jobs:
    key=(j["ds"],j["qid"],j["K"])
    if key in done: continue
    mems=[(str(e["entry_id"]), str(e["text"])[:1200], str(e.get("timestamp",""))) for e in j["entries"]]
    try:
        ptext,spans=build_prompt(mems,j["q"])
        hidl,hidm=hidden_pool(ptext,spans)
        full_ans=gen_answer(ptext)
        lp_gold=seq_logprob(ptext,j["gold"]); lp_self=seq_logprob(ptext,full_ans) if full_ans else 0.0
        E=emb([j["q"]]+[m[1] for m in mems]); qv=E[0]; M=E[1:]
        cos_q=M@qv; pair=M@M.T; np.fill_diagonal(pair,-1)
        qw=content_words(j["q"])
        rows_out=[]
        for k,(mid,text,date) in enumerate(mems):
            sub=[m for i2,m in enumerate(mems) if i2!=k]
            p2,_=build_prompt(sub,j["q"])
            a2=gen_answer(p2)
            dg=seq_logprob(p2,j["gold"])-lp_gold
            dsf=(seq_logprob(p2,full_ans)-lp_self) if full_ans else 0.0
            ws=content_words(text); nn=int(np.argmax(pair[k])); top2=np.sort(pair[k])[-2:]
            role="confuser" if mid in j["confs"] else ("target" if mid in j["ev"] else "other")
            rows_out.append(dict(ds=j["ds"],qid=j["qid"],K=j["K"],mid=mid,role=role,pos=k,
                emb_cos_q=float(cos_q[k]),pair_max=float(pair[k].max()),pair_top2mean=float(top2.mean()),
                jac_q=jac(qw,ws),jac_nn=jac(ws,content_words(mems[nn][1])),
                n_tok=len(text.split()),has_year=int(bool(YEAR.search(text))),has_reltime=int(bool(RELT.search(text))),
                ans_flip=int(norm_ans(a2)!=norm_ans(full_ans)),dP_self=dsf,dP_gold=dg,
                qwen_answer=full_ans,qwen_confused=int(not norm_match(full_ans,j["gold"])),gold=j["gold"]))
        for k,r in enumerate(rows_out):
            fout.write(json.dumps(r,ensure_ascii=False)+"\n")
            fl.write(hidl[k].astype(np.float16).tobytes()); fm.write(hidm[k].astype(np.float16).tobytes())
        fout.flush(); fl.flush(); fm.flush()
        done.add(key)
    except Exception as e:
        nerr+=1; log(f"  [{key}] ERR {type(e).__name__}: {str(e)[:120]}")
        if nerr>20: log("abort"); sys.exit(1)
        continue
    if len(done)%10==0:
        el=(time.time()-t0)/60
        log(f"  {len(done)}/{len(jobs)} ({el:.1f} min)")
fout.close(); fl.close(); fm.close()
log(f"DONE natural rows | jobs={len(done)} errors={nerr} -> {OUTD}")
