#!/usr/bin/env python3
"""
Feature extraction for the confusion PREDICTOR (Track B) + internal-feature study (Track C).
Data: ALL 1296 valid closed_hard_v3 clusters (store texts + v2 generated_clusters trap defs).
Reader model: Qwen3-8B (single GPU, eager attention). Embeddings: BGE-M3.

Per (trap, memory) row -- three feature families:
  SURFACE (deployable, no reader):
    emb_cos_q, pair_max, pair_top2mean, jac_q, jac_nn, n_tok, has_year, has_reltime
  INTERNAL (deployable, needs reader forward):
    attn_all/early/mid/late (per-token mean from last pos), attn_sum,
    pooled hidden states (last layer + mid layer) -> .bin sidecars (float16)
  BEHAVIORAL LOO:
    ans_flip   (gold-free: greedy answer changes when this memory removed)
    dP_self    (gold-free: LOO delta of logprob of model's OWN full-context answer)
    dP_gold    (gold-dependent UPPER BOUND)
Labels: role in {target, confuser, filler}; trap-level qwen_confused.
Resume by cluster_id. Process exits when done -> GPU freed.
"""
import os, sys, json, time, random, re, math
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel

ROOT=str(Path(__file__).resolve().parents[1])
QWEN=os.environ.get("CCG_READER_MODEL_PATH","Qwen/Qwen3-8B")
BGE=os.environ.get("CCG_EMBED_MODEL_PATH","BAAI/bge-m3")
OUTD=f"{ROOT}/results/predictor/synth_features"
os.makedirs(OUTD, exist_ok=True)
FEAT=f"{OUTD}/features.jsonl"
HID_LAST=f"{OUTD}/hidden_last.bin"   # float16, 4096 per row, row order == FEAT order
HID_MID=f"{OUTD}/hidden_mid.bin"
N_CAP=int(os.environ.get("N_CAP","1296"))
HDIM=4096

def log(*a): print(*a, flush=True)

# ---------- data ----------
store={}
for l in open(f"{ROOT}/data/suite_llm_closed_hard_v3/store.jsonl"):
    r=json.loads(l); store[r["entry_id"]]=r
valid=[]
for l in open(f"{ROOT}/data/suite_llm_closed_hard_v3/percluster_validation.jsonl"):
    r=json.loads(l); valid.append((r["cluster_id"], r["group"]))
gen={}
for l in open(f"{ROOT}/data/suite_llm_closed_hard_v2/generated_clusters.jsonl"):
    r=json.loads(l)
    if "cluster_id" in r: gen[r["cluster_id"]]=r
valid=[(c,g) for c,g in valid if c in gen]
random.Random(13).shuffle(valid)
valid=valid[:N_CAP]

done=set()
if os.path.exists(FEAT):
    for l in open(FEAT):
        try: done.add(json.loads(l)["cluster_id"])
        except Exception: pass
done_n=len(done)
log(f"clusters={len(valid)} | already done={done_n}")

# ---------- models ----------
log("loading Qwen3-8B (eager)...")
tok=AutoTokenizer.from_pretrained(QWEN)
model=AutoModelForCausalLM.from_pretrained(QWEN, torch_dtype=torch.bfloat16,
        attn_implementation="eager", device_map="cuda:0"); model.eval()
NL=model.config.num_hidden_layers
btok=AutoTokenizer.from_pretrained(BGE)
bmodel=AutoModel.from_pretrained(BGE, torch_dtype=torch.float16, device_map="cuda:0"); bmodel.eval()

@torch.no_grad()
def emb(texts):
    enc=btok(texts,padding=True,truncation=True,max_length=512,return_tensors="pt").to("cuda:0")
    h=bmodel(**enc).last_hidden_state[:,0]
    return torch.nn.functional.normalize(h,dim=-1).float().cpu().numpy()

SYS=("You are answering a question using a set of memory records. Each record has a date. "
     "Read all records and answer with the single most accurate value. Answer concisely.")
STOP=set("a an the is are was were of in on at to for and or i my me it that this".split())

def content_words(s): return set(w for w in re.findall(r"[a-z0-9]+",s.lower()) if w not in STOP)
def jac(a,b):
    if not a or not b: return 0.0
    return len(a&b)/len(a|b)

def build_prompt(mems,q):
    body="Memory records:\n"; spans=[]
    for k,(mid,role,text,date) in enumerate(mems):
        pre=f"[{k+1}] ({date}) "; seg=pre+text
        s=len(body); body+=seg+"\n"; spans.append((s+len(pre),s+len(seg)))
    user=body+f"\nQuestion: {q}\nAnswer with the single value only.\nAnswer:"
    text=tok.apply_chat_template([{"role":"system","content":SYS},{"role":"user","content":user}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
    base=text.find(body); assert base>=0
    return text,[(base+a,base+b) for a,b in spans]

@torch.no_grad()
def full_forward(ptext,spans):
    enc=tok(ptext,return_tensors="pt",return_offsets_mapping=True)
    off=enc.pop("offset_mapping")[0].tolist()
    enc={k:v.to("cuda:0") for k,v in enc.items()}
    out=model(**enc,output_attentions=True,output_hidden_states=True,use_cache=False)
    T=enc["input_ids"].shape[1]
    tsets=[[i for i,(a,b) in enumerate(off) if b>cs and a<ce and b>a] for cs,ce in spans]
    A=torch.stack([out.attentions[l][0,:,-1,:].mean(0) for l in range(NL)],0).float().cpu().numpy()
    bands={"all":range(NL),"early":range(0,NL//3),"mid":range(NL//3,2*NL//3),"late":range(2*NL//3,NL)}
    attn=[]
    for idxs in tsets:
        d={}
        if not idxs:
            for b in bands: d[b]=0.0
            d["sum"]=0.0
        else:
            for b,rng in bands.items(): d[b]=float(A[list(rng)][:,idxs].mean())
            d["sum"]=float(A[:,idxs].mean(0).sum())
        attn.append(d)
    # pooled hidden: last layer & mid layer over each span
    hl=out.hidden_states[-1][0].float().cpu().numpy()   # (T,H)
    hm=out.hidden_states[NL//2][0].float().cpu().numpy()
    hid_last=[hl[idxs].mean(0) if idxs else np.zeros(HDIM) for idxs in tsets]
    hid_mid=[hm[idxs].mean(0) if idxs else np.zeros(HDIM) for idxs in tsets]
    gen=model.generate(**enc,max_new_tokens=12,do_sample=False,temperature=None,top_p=None,top_k=None,
                       pad_token_id=tok.eos_token_id)
    ans=tok.decode(gen[0][T:],skip_special_tokens=True).strip()
    return attn,hid_last,hid_mid,ans

@torch.no_grad()
def gen_answer(ptext):
    enc=tok(ptext,return_tensors="pt").to("cuda:0")
    T=enc["input_ids"].shape[1]
    g=model.generate(**enc,max_new_tokens=12,do_sample=False,temperature=None,top_p=None,top_k=None,
                     pad_token_id=tok.eos_token_id)
    return tok.decode(g[0][T:],skip_special_tokens=True).strip()

@torch.no_grad()
def seq_logprob(ptext,cont):
    ids=tok(ptext,return_tensors="pt").input_ids
    ct=tok(" "+cont.strip(),add_special_tokens=False).input_ids
    if not ct: return 0.0
    full=torch.cat([ids,torch.tensor([ct])],1).to("cuda:0")
    lp=torch.log_softmax(model(full,use_cache=False).logits[0].float(),-1)
    plen=ids.shape[1]; tot=0.0
    for j,g in enumerate(ct): tot+=lp[plen-1+j,g].item()
    return tot

def norm_ans(s):
    s=s.lower().strip().rstrip(".")
    return re.sub(r"\s+"," ",s)

def norm_match(ans,gold):
    return str(gold).lower().strip() in ans.lower()

YEAR=re.compile(r"\b(19|20)\d{2}\b")
RELT=re.compile(r"\b(ago|last year|last month|next year|later|earlier|recently|yesterday|tomorrow)\b",re.I)

fout=open(FEAT,"a")
fl=open(HID_LAST,"ab"); fm=open(HID_MID,"ab")
t0=time.time(); nerr=0
for ci,(cid,group) in enumerate(valid):
    if cid in done: continue
    g=gen[cid]
    q=g["q_T"]["question"] if isinstance(g["q_T"],dict) else g["q_T"]
    gold=g["q_T"]["gold"] if isinstance(g["q_T"],dict) else g.get("gold_T")
    ids=[(f"{cid}::tgt","target")]+ \
        [(f"{cid}::cf{i}","confuser") for i in range(len(g["confuser_memories"]))]+ \
        [(f"{cid}::fil{i}","filler") for i in range(len(g["filler_memories"]))]
    mems=[]
    ok=True
    for mid,role in ids:
        s=store.get(mid)
        if s is None: ok=False; break
        mems.append((mid,role,s["text"],s.get("date","")))
    if not ok or gold is None: continue
    random.Random(hash(cid)&0xffff).shuffle(mems)
    try:
        ptext,spans=build_prompt(mems,q)
        attn,hidl,hidm,full_ans=full_forward(ptext,spans)
        lp_gold=seq_logprob(ptext,str(gold))
        lp_self=seq_logprob(ptext,full_ans) if full_ans else 0.0
        E=emb([q]+[m[2] for m in mems]); qv=E[0]; M=E[1:]
        cos_q=M@qv
        pair=M@M.T; np.fill_diagonal(pair,-1)
        qw=content_words(q)
        rows=[]
        for k,(mid,role,text,date) in enumerate(mems):
            sub=[m for j,m in enumerate(mems) if j!=k]
            p2,_=build_prompt(sub,q)
            a2=gen_answer(p2)
            dg=seq_logprob(p2,str(gold))-lp_gold
            dsf=(seq_logprob(p2,full_ans)-lp_self) if full_ans else 0.0
            ws=content_words(text)
            nn=int(np.argmax(pair[k]))
            top2=np.sort(pair[k])[-2:]
            rows.append(dict(
                cluster_id=cid, group=group, mid=mid, role=role, pos=k,
                schema=g.get("schema_type"),
                # surface
                emb_cos_q=float(cos_q[k]), pair_max=float(pair[k].max()),
                pair_top2mean=float(top2.mean()), jac_q=jac(qw,ws),
                jac_nn=jac(ws,content_words(mems[nn][2])),
                n_tok=len(text.split()), has_year=int(bool(YEAR.search(text))),
                has_reltime=int(bool(RELT.search(text))),
                # internal attention
                attn_all=attn[k]["all"], attn_early=attn[k]["early"],
                attn_mid=attn[k]["mid"], attn_late=attn[k]["late"], attn_sum=attn[k]["sum"],
                # behavioral LOO
                ans_flip=int(norm_ans(a2)!=norm_ans(full_ans)),
                dP_self=dsf, dP_gold=dg,
                # trap-level
                qwen_answer=full_ans, qwen_confused=int(not norm_match(full_ans,gold)),
                gold=str(gold),
            ))
        for k,r in enumerate(rows):
            fout.write(json.dumps(r,ensure_ascii=False)+"\n")
            fl.write(hidl[k].astype(np.float16).tobytes())
            fm.write(hidm[k].astype(np.float16).tobytes())
        fout.flush(); fl.flush(); fm.flush()
        done.add(cid)
    except Exception as e:
        nerr+=1; log(f"  [{cid}] ERR {type(e).__name__}: {str(e)[:120]}")
        if nerr>30: log("too many errors, abort"); sys.exit(1)
        continue
    if len(done)%25==0:
        el=(time.time()-t0)/60
        rate=(len(done)-done_n)/max(el,1e-9)
        log(f"  {len(done)}/{len(valid)} ({el:.1f} min, {rate:.1f}/min) confused={rows[0]['qwen_confused']}")
fout.close(); fl.close(); fm.close()
log(f"DONE clusters={len(done)} errors={nerr} -> {OUTD}")
