#!/usr/bin/env python3
"""
Attention / logit features for confuser localization on closed_hard_v3.

Premise: similarity (emb cosine) cannot localize the confuser among context
memories (similarity_diagnostic: AUC 0.67 / recall@1 0.11). Can the reader's
OWN internal signals -- attention to each memory, and the logit (LOO gold-logprob
delta) -- separate the confuser from the gold target / fillers?

Single GPU (CUDA_VISIBLE_DEVICES set by caller). Process exits when done -> GPU freed.
Reader: Qwen3-8B (eager attention, thinking off). Baseline emb: BGE-M3.

Per trap (full-flood context, question q_T):
  memories = target(gold) + confusers(designed distractors, one is qc shadow) + filler
  features per memory:
    attn_mean_{all,early,mid,late} : mean per-token attention from answer pos -> memory span
    attn_sum                       : total attention mass to memory span
    loo_dP_gold                    : logP(gold | full) - removed... = logP(gold|full\m)-logP(gold|full)
                                     (confuser removal raises gold logprob -> positive)
    emb_cos                        : cosine(q_T, memory)  [baseline]
Metrics (per-trap AUC, averaged): confuser-vs-(target+filler), target-vs-confuser.
Reported on ALL traps and on the CONFUSED subset (model answer wrong on full flood).
"""
import os, sys, json, time, random, re, zlib
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = str(Path(__file__).resolve().parents[1])
TRAPS = f"{ROOT}/data/suite_llm_closed_hard_v3/selected_traps.jsonl"
STORE = f"{ROOT}/data/suite_llm_closed_hard_v3/store.jsonl"
QWEN  = os.environ.get("CCG_READER_MODEL_PATH", "Qwen/Qwen3-8B")
BGE   = os.environ.get("CCG_EMBED_MODEL_PATH", "BAAI/bge-m3")
OUTD  = f"{ROOT}/results/longterm/attn_logit_confuser"
PERROW = f"{OUTD}/per_memory.jsonl"
REPORT = f"{OUTD}/report.json"

N_CAP = int(os.environ.get("N_CAP", "300"))
SEED  = 13
os.makedirs(OUTD, exist_ok=True)

def log(*a):
    print(*a, flush=True)

# ----------------- load data -----------------
store = {}
for l in open(STORE):
    r = json.loads(l); store[r["entry_id"]] = r
def mtext(i):
    r = store.get(i, {})
    t = r.get("text", "")
    return t

traps = [json.loads(l) for l in open(TRAPS)]
random.Random(SEED).shuffle(traps)
traps = traps[:N_CAP]

done = set()
if os.path.exists(PERROW):
    for l in open(PERROW):
        try: done.add(json.loads(l)["cluster_id"])
        except Exception: pass
log(f"traps={len(traps)} | already done={len(done)}")

# ----------------- load models -----------------
log("loading Qwen3-8B (eager) ...")
t0=time.time()
tok = AutoTokenizer.from_pretrained(QWEN)
model = AutoModelForCausalLM.from_pretrained(QWEN, torch_dtype=torch.bfloat16,
            attn_implementation="eager", device_map="cuda:0")
model.eval()
NL = model.config.num_hidden_layers
log(f"  loaded {time.time()-t0:.0f}s | layers={NL}")

log("loading BGE-M3 ...")
from transformers import AutoModel
btok = AutoTokenizer.from_pretrained(BGE)
bmodel = AutoModel.from_pretrained(BGE, torch_dtype=torch.float16, device_map="cuda:0")
bmodel.eval()

@torch.no_grad()
def emb(texts):
    enc = btok(texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda:0")
    out = bmodel(**enc)
    h = out.last_hidden_state[:,0]            # CLS
    h = torch.nn.functional.normalize(h, dim=-1)
    return h.float().cpu().numpy()

# ----------------- prompt build -----------------
SYS = ("You are answering a question using a set of memory records. "
       "Each record has a date. Read all records and answer with the single most "
       "accurate value. Answer concisely.")

def build_prompt(mems, question):
    """mems: list of (id, role, text, date). Returns (prompt_str, spans) where
    spans[k] = (char_start,char_end) of mem k's text inside prompt_str."""
    lines = []
    body = "Memory records:\n"
    spans_char = []
    for k,(mid,role,text,date) in enumerate(mems):
        prefix = f"[{k+1}] ({date}) "
        seg = prefix + text
        start = len(body) + len("")  # char offset where seg begins in body
        body += seg + "\n"
        spans_char.append((start + len(prefix), start + len(seg)))  # span over the text only
    user = body + f"\nQuestion: {question}\nAnswer with the single value only.\nAnswer:"
    msg = [{"role":"system","content":SYS},{"role":"user","content":user}]
    text = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    # locate where `user` content sits inside the templated text
    base = text.find(body)
    assert base >= 0, "memory body not found in templated prompt"
    spans = [(base+s, base+e) for (s,e) in spans_char]
    return text, spans

@torch.no_grad()
def gold_logprob(prompt_text, gold):
    """sum logprob of gold tokens as continuation of prompt_text."""
    gtoks = tok(" "+str(gold).strip(), add_special_tokens=False).input_ids
    full = tok(prompt_text, return_tensors="pt").to("cuda:0")
    plen = full.input_ids.shape[1]
    gid = torch.tensor([gtoks], device="cuda:0")
    ids = torch.cat([full.input_ids, gid], dim=1)
    out = model(ids, use_cache=False)
    logits = out.logits[0]                       # (T, V)
    lp = torch.log_softmax(logits.float(), dim=-1)
    tot = 0.0
    for j,g in enumerate(gtoks):
        pos = plen - 1 + j                       # logits at pos predict token pos+1
        tot += lp[pos, g].item()
    return tot

@torch.no_grad()
def forward_attn(prompt_text, spans):
    """returns (attn_mean[k,band], attn_sum[k], answer_str). bands: all/early/mid/late."""
    enc = tok(prompt_text, return_tensors="pt", return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    enc = {k:v.to("cuda:0") for k,v in enc.items()}
    out = model(**enc, output_attentions=True, use_cache=False)
    T = enc["input_ids"].shape[1]
    # map each memory char-span -> token index set
    tok_sets = []
    for (cs,ce) in spans:
        idxs = [i for i,(a,b) in enumerate(offsets) if b>cs and a<ce and b>a]
        tok_sets.append(idxs)
    # attention from last position over keys, per layer averaged over heads
    # out.attentions[l]: (1, H, T, T)
    A = torch.stack([out.attentions[l][0,:,-1,:].mean(0) for l in range(NL)], 0)  # (L, T)
    A = A.float().cpu().numpy()
    bands = {"all":range(NL), "early":range(0,NL//3), "mid":range(NL//3,2*NL//3), "late":range(2*NL//3,NL)}
    attn_mean = []; attn_sum = []
    for idxs in tok_sets:
        per_band = {}
        if not idxs:
            for b in bands: per_band[b]=0.0
            attn_mean.append(per_band); attn_sum.append(0.0); continue
        for b,rng in bands.items():
            sub = A[list(rng)][:, idxs]           # (Lband, |mem|)
            per_band[b] = float(sub.mean())       # per-token mean
        attn_mean.append(per_band)
        attn_sum.append(float(A[:, idxs].mean(0).sum()))  # total mass (layer-avg)
    # answer (greedy) to check confusion
    gen = model.generate(**enc, max_new_tokens=16, do_sample=False,
                         temperature=None, top_p=None, top_k=None,
                         pad_token_id=tok.eos_token_id)
    ans = tok.decode(gen[0][T:], skip_special_tokens=True).strip()
    return attn_mean, attn_sum, ans

def norm_match(ans, gold):
    a=ans.lower(); g=str(gold).lower().strip()
    return g in a

# ----------------- per-trap AUC -----------------
def auc(pos, neg):
    if not pos or not neg: return None
    c=0.0; n=0
    for p in pos:
        for q in neg:
            n+=1
            if p>q: c+=1
            elif p==q: c+=0.5
    return c/n

# ----------------- main loop -----------------
fout = open(PERROW, "a")
t_start=time.time()
for ti,r in enumerate(traps):
    cid = r["cluster_id"]
    if cid in done: continue
    tgt=r["target_id"]; confs=list(r["confuser_ids"]); fills=list(r.get("filler_ids",[]))
    qc=r.get("qc_confuser_id")
    mems=[]
    mems.append((tgt,"target",mtext(tgt),store.get(tgt,{}).get("date","")))
    for c in confs:
        role = "qc_confuser" if c==qc else "confuser"
        mems.append((c,role,mtext(c),store.get(c,{}).get("date","")))
    for f in fills:
        mems.append((f,"filler",mtext(f),store.get(f,{}).get("date","")))
    random.Random(zlib.crc32(cid.encode("utf-8"))&0xffff).shuffle(mems)
    q=r["q_T"]["question"]; gold=r["q_T"]["gold"]

    prompt, spans = build_prompt(mems, q)
    try:
        attn_mean, attn_sum, ans = forward_attn(prompt, spans)
        lp_full = gold_logprob(prompt, gold)
        # LOO gold logprob per memory
        dP=[]
        for k in range(len(mems)):
            sub=[m for j,m in enumerate(mems) if j!=k]
            p2,sp2 = build_prompt(sub, q)
            lp2 = gold_logprob(p2, gold)
            dP.append(lp2 - lp_full)             # removing mem k: + => gold helped
        # emb cosine baseline
        E = emb([q]+[m[2] for m in mems])
        qv=E[0]; cos=[float(np.dot(qv,E[i+1])) for i in range(len(mems))]
    except Exception as e:
        log(f"  [{cid}] ERROR {e}")
        continue

    confused = not norm_match(ans, gold)
    recs=[]
    for k,(mid,role,text,date) in enumerate(mems):
        recs.append(dict(idx=k, mid=mid, role=role,
                         attn_all=attn_mean[k]["all"], attn_early=attn_mean[k]["early"],
                         attn_mid=attn_mean[k]["mid"], attn_late=attn_mean[k]["late"],
                         attn_sum=attn_sum[k], dP_gold=dP[k], emb_cos=cos[k]))
    fout.write(json.dumps(dict(cluster_id=cid, group=r.get("group"), schema=r.get("schema_type"),
                               question=q, gold=gold, answer=ans, confused=confused,
                               mems=recs))+"\n")
    fout.flush()
    done.add(cid)
    if (len(done))%10==0:
        el=(time.time()-t_start)/60
        log(f"  {len(done)}/{len(traps)} ({el:.1f} min) | last confused={confused} ans={ans[:30]!r}")

fout.close()

# ----------------- aggregate -----------------
rows=[json.loads(l) for l in open(PERROW)]
FEATS=["attn_all","attn_early","attn_mid","attn_late","attn_sum","dP_gold","emb_cos"]
def agg(subset):
    out={}
    for feat in FEATS:
        a_cf=[]; a_tc=[]; top_t=0; n=0; top_qc=0; nqc=0
        for r in subset:
            mm=r["mems"]
            sc={m["idx"]:m[feat] for m in mm}
            tgt=[m["idx"] for m in mm if m["role"]=="target"]
            cfs=[m["idx"] for m in mm if m["role"] in ("confuser","qc_confuser")]
            fil=[m["idx"] for m in mm if m["role"]=="filler"]
            qci=[m["idx"] for m in mm if m["role"]=="qc_confuser"]
            # confuser vs (target+filler)
            v=auc([sc[i] for i in cfs],[sc[i] for i in tgt+fil])
            if v is not None: a_cf.append(v)
            # target vs confuser
            v=auc([sc[i] for i in tgt],[sc[i] for i in cfs])
            if v is not None: a_tc.append(v)
            # top1 == target?
            best=max(sc,key=sc.get); n+=1
            if best in tgt: top_t+=1
            # qc localization: is qc the top confuser?
            if qci:
                nqc+=1
                cfsc={i:sc[i] for i in cfs}
                if max(cfsc,key=cfsc.get)==qci[0]: top_qc+=1
        out[feat]=dict(
            AUC_conf_vs_TF=round(float(np.mean(a_cf)),3) if a_cf else None,
            AUC_target_vs_conf=round(float(np.mean(a_tc)),3) if a_tc else None,
            top1_is_target=round(top_t/n,3) if n else None,
            qc_is_top_confuser=round(top_qc/nqc,3) if nqc else None,
        )
    return out

confused=[r for r in rows if r["confused"]]
report=dict(
    n_total=len(rows), n_confused=len(confused),
    confusion_rate=round(len(confused)/len(rows),3) if rows else None,
    note="AUC per-trap then averaged. AUC_conf_vs_TF: can feature rank confusers above target+filler. "
         "AUC_target_vs_conf: can feature rank gold target above confusers. dP_gold=logit(LOO) feature, "
         "emb_cos=similarity baseline. reader=Qwen3-8B, emb=BGE-M3.",
    ALL=agg(rows),
    CONFUSED_ONLY=agg(confused),
)
json.dump(report, open(REPORT,"w"), indent=2)
log("\n=== confuser localization: attention/logit vs similarity ===")
log(f"n={len(rows)} confused={len(confused)} ({report['confusion_rate']})")
log(f"{'feature':<12}{'AUC_conf>TF':>13}{'AUC_tgt>conf':>14}{'top1=tgt':>10}{'qc_top_conf':>13}  [CONFUSED-ONLY]")
for feat in FEATS:
    a=report["CONFUSED_ONLY"][feat]
    log(f"{feat:<12}{str(a['AUC_conf_vs_TF']):>13}{str(a['AUC_target_vs_conf']):>14}{str(a['top1_is_target']):>10}{str(a['qc_is_top_confuser']):>13}")
log(f"Outputs -> {OUTD}")
