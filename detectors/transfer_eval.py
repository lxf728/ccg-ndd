#!/usr/bin/env python3
"""
TRANSFER evaluation: predictor trained on synthetic traps -> natural K-growth edges (S+M, K<=20).
Natural prior is much harder: 1-2 confusers among K=5..20 memories (vs 6/8 on synth).
Two eval subsets: ALL natural edge-rows, and QWEN-CONFUSED subset (Qwen3-8B also wrong on full ctx;
edges were diagnosed with gemini-2.5-flash-lite -> cross-reader transfer, stated).
Also: univariate feature AUCs directly on natural (Track C deliverable).
Output: results/predictor/transfer_report.json
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT=str(Path(__file__).resolve().parents[1])
SY=f"{ROOT}/results/predictor/synth_features"
NA=f"{ROOT}/results/predictor/natural_features"
syn=[json.loads(l) for l in open(f"{SY}/features.jsonl")]
nat=[json.loads(l) for l in open(f"{NA}/features.jsonl")]
Hs=np.fromfile(f"{SY}/hidden_last.bin",dtype=np.float16).reshape(len(syn),-1).astype(np.float32)
Hn=np.fromfile(f"{NA}/hidden_last.bin",dtype=np.float16).reshape(len(nat),-1).astype(np.float32)
print(f"synth rows={len(syn)} natural rows={len(nat)}")

FAMS={
 "SIM":["emb_cos_q"],
 "PAIR":["pair_max","pair_top2mean"],
 "SURF_FULL":["emb_cos_q","pair_max","pair_top2mean","jac_q","jac_nn","n_tok","has_year","has_reltime"],
 "SURF_NOTPL":["emb_cos_q","pair_max","pair_top2mean","jac_q","jac_nn","n_tok"],
 "BEHAV":["ans_flip","dP_self"],
 "DEPLOY(SURF_NOTPL+BEHAV)":["emb_cos_q","pair_max","pair_top2mean","jac_q","jac_nn","n_tok","ans_flip","dP_self"],
 "GOLD_ONLY":["dP_gold"],
}
ys=np.array([1 if r["role"]=="confuser" else 0 for r in syn])
yn=np.array([1 if r["role"]=="confuser" else 0 for r in nat])
gn=np.array([f"{r['ds']}|{r['qid']}|{r['K']}" for r in nat])
qw_conf=np.array([r["qwen_confused"] for r in nat])

def Xof(rows,feats): return np.array([[float(r[f]) for f in feats] for r in rows])

def group_metrics(scores, mask=None):
    aucs=[]; r1=[]; r3=[]; mrr=[]
    for g in sorted(set(gn)):
        idx=np.where(gn==g)[0]
        if mask is not None and not mask[idx[0]]: continue
        s=scores[idx]; yy=yn[idx]
        if yy.sum()==0 or yy.sum()==len(yy): continue
        aucs.append(roc_auc_score(yy,s))
        order=np.argsort(-s)
        r1.append(float(yy[order[0]]==1))
        r3.append(float(yy[order[:3]].max()==1))
        rank=1+int(np.where(yy[order]==1)[0][0])
        mrr.append(1.0/rank)
    if not aucs: return None
    return dict(n_edges=len(aucs), AUC=round(float(np.mean(aucs)),3),
                recall_at1=round(float(np.mean(r1)),3), recall_at3=round(float(np.mean(r3)),3),
                MRR=round(float(np.mean(mrr)),3))

report={"n_synth":len(syn),"n_natural_rows":len(nat),
        "n_natural_edges":len(set(gn)),
        "qwen_confused_edge_frac":round(float(np.mean([qw_conf[np.where(gn==g)[0][0]] for g in set(gn)])),3)}

print("\n=== transfer: synth-trained -> natural edges ===")
print(f"{'family':<26}{'ALL AUC':>8}{'r@1':>6}{'r@3':>6}{'MRR':>6}  |  {'QWEN-CONF AUC':>13}{'r@1':>6}{'r@3':>6}")
res={}
for fam,feats in FAMS.items():
    Xs=Xof(syn,feats); Xn=Xof(nat,feats)
    if len(feats)<=2:
        m=LogisticRegression(max_iter=2000).fit(Xs,ys)
    else:
        m=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.08,max_depth=4,random_state=13).fit(Xs,ys)
    sc=m.predict_proba(Xn)[:,1]
    a=group_metrics(sc); c=group_metrics(sc,mask=qw_conf)
    res[fam]={"all":a,"qwen_confused":c}
    pa=lambda d,k: (d or {}).get(k,"-")
    print(f"{fam:<26}{pa(a,'AUC'):>8}{pa(a,'recall_at1'):>6}{pa(a,'recall_at3'):>6}{pa(a,'MRR'):>6}  |  {pa(c,'AUC'):>13}{pa(c,'recall_at1'):>6}{pa(c,'recall_at3'):>6}")
# hidden probe transfer
mu=Hs.mean(0); sd=Hs.std(0)+1e-6
m=LogisticRegression(max_iter=1000,C=0.05).fit((Hs-mu)/sd,ys)
sc=m.predict_proba((Hn-mu)/sd)[:,1]
a=group_metrics(sc); c=group_metrics(sc,mask=qw_conf)
res["HID_last_probe"]={"all":a,"qwen_confused":c}
pa=lambda d,k: (d or {}).get(k,"-")
print(f"{'HID_last_probe':<26}{pa(a,'AUC'):>8}{pa(a,'recall_at1'):>6}{pa(a,'recall_at3'):>6}{pa(a,'MRR'):>6}  |  {pa(c,'AUC'):>13}{pa(c,'recall_at1'):>6}{pa(c,'recall_at3'):>6}")
report["transfer"]=res

# univariate directly on natural
print("\n=== univariate on NATURAL (per-edge AUC) ===")
uni={}
for f in ["emb_cos_q","pair_max","pair_top2mean","jac_q","jac_nn","n_tok","has_year","has_reltime","ans_flip","dP_self","dP_gold"]:
    sc=np.array([float(r[f]) for r in nat])
    a=group_metrics(sc); an=group_metrics(-sc)
    best=a if (a and an and a["AUC"]>=an["AUC"]) else an
    sign="+" if best is a else "-"
    c=group_metrics(sc if sign=="+" else -sc, mask=qw_conf)
    uni[f]={"sign":sign,"all":best,"qwen_confused":c}
    print(f"{sign}{f:<14} ALL AUC={pa(best,'AUC')} r@1={pa(best,'recall_at1')} | QWENCONF AUC={pa(c,'AUC')} r@1={pa(c,'recall_at1')}")
report["univariate_natural"]=uni
json.dump(report,open(f"{ROOT}/results/predictor/transfer_report.json","w"),indent=1)
print(f"\nDONE -> results/predictor/transfer_report.json")
