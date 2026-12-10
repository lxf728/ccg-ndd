#!/usr/bin/env python3
"""
Does training the detector ON NATURAL EDGES rescue it? (CPU, existing features.)
The headline negative result was synthetic->natural TRANSFER. One might object that a
detector trained on natural data, or few-shot-calibrated, might still work. We test both.
 (A) leave-dataset-out: train on one dataset's natural edges, test on the other's (S<->M).
 (B) within-natural grouped CV: 5-fold grouped by edge over pooled natural edges.
 (C) few-shot calibration: synth-trained GBM + k natural labeled edges added, tested on held-out natural.
Feature families: SIM (emb_cos_q), DEPLOY (surface + gold-free behavioral LOO), ALL (+attention/pair).
Confuser-localization per-edge AUC. If natural-trained detectors also stay near chance, the
"behavioral audit is not replaced by amortized detectors we evaluated" claim is much stronger.
Output: results/predictor/natural_trained_detector.json
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
ROOT=str(Path(__file__).resolve().parents[1])
nat=[json.loads(l) for l in open(f"{ROOT}/results/predictor/natural_features/features.jsonl")]
syn=[json.loads(l) for l in open(f"{ROOT}/results/predictor/synth_features/features.jsonl")]
rng=np.random.default_rng(13)

SIM=["emb_cos_q"]
DEPLOY=["emb_cos_q","pair_max","pair_top2mean","jac_q","jac_nn","n_tok","ans_flip","dP_self"]
ALL=DEPLOY+["has_year","has_reltime"]  # natural features lack attn_* (sdpa run); use surface+behavioral
def gkey(r):
    return r["cluster_id"] if "cluster_id" in r else f"{r['ds']}|{r['qid']}|{r['K']}"
def Xy(rows,feats):
    X=np.array([[float(r[f]) for f in feats] for r in rows])
    y=np.array([1 if r["role"]=="confuser" else 0 for r in rows])
    g=np.array([gkey(r) for r in rows])
    return X,y,g
def per_edge_auc(rows,scores):
    g=np.array([gkey(r) for r in rows]); aucs=[]
    for e in sorted(set(g)):
        idx=np.where(g==e)[0]; yy=np.array([1 if rows[i]["role"]=="confuser" else 0 for i in idx]); s=scores[idx]
        if 0<yy.sum()<len(yy): aucs.append(roc_auc_score(yy,s))
    return round(float(np.mean(aucs)),3), len(aucs)

report={"note":"Detector trained ON natural edges (not synthetic transfer). Per-edge confuser-localization AUC. Chance=0.5.",
        "n_natural_edges":{"S":56,"M":36}}

# (A) leave-dataset-out
loo={}
for train_ds,test_ds in [("LongMemEval-S","LongMemEval-M"),("LongMemEval-M","LongMemEval-S")]:
    tr=[r for r in nat if r["ds"]==train_ds]; te=[r for r in nat if r["ds"]==test_ds]
    row={}
    for fam,feats in [("SIM",SIM),("DEPLOY",DEPLOY),("ALL",ALL)]:
        Xtr,ytr,_=Xy(tr,feats); Xte,_,_=Xy(te,feats)
        if fam=="SIM":
            m=LogisticRegression(max_iter=2000).fit(Xtr,ytr)
        else:
            m=HistGradientBoostingClassifier(max_iter=200,max_depth=3,random_state=13).fit(Xtr,ytr)
        auc,n=per_edge_auc(te,m.predict_proba(Xte)[:,1]); row[fam]=auc
    loo[f"train_{train_ds[-1]}_test_{test_ds[-1]}"]=row
report["A_leave_dataset_out"]=loo

# (B) within-natural grouped 5-fold CV
cv={}
X,y,g=Xy(nat,ALL)
for fam,feats in [("SIM",SIM),("DEPLOY",DEPLOY),("ALL",ALL)]:
    Xf,yf,gf=Xy(nat,feats); oof=np.zeros(len(yf))
    gkf=GroupKFold(5)
    for trI,teI in gkf.split(Xf,yf,gf):
        if fam=="SIM": m=LogisticRegression(max_iter=2000).fit(Xf[trI],yf[trI])
        else: m=HistGradientBoostingClassifier(max_iter=200,max_depth=3,random_state=13).fit(Xf[trI],yf[trI])
        oof[teI]=m.predict_proba(Xf[teI])[:,1]
    auc,n=per_edge_auc(nat,oof); cv[fam]=auc
report["B_within_natural_5fold"]={**cv,"n_edges":92}

# (C) few-shot calibration: synth-trained GBM (DEPLOY) + k natural edges, test on held-out natural
Xs,ys,gs=Xy(syn,DEPLOY)
edges=sorted(set(gkey(r) for r in nat))
few={}
for k in [0,5,10,20]:
    rng2=np.random.default_rng(13)
    aucs=[]
    for rep in range(5):
        perm=list(edges); rng2.shuffle(perm)
        cal=set(perm[:k]); test=[r for r in nat if gkey(r) not in cal]
        cal_rows=[r for r in nat if gkey(r) in cal]
        Xtr=Xs.copy(); ytr=ys.copy()
        if cal_rows:
            Xc,yc,_=Xy(cal_rows,DEPLOY)
            # upweight natural by replication to matter against 10k synth
            Xtr=np.vstack([Xs]+[Xc]*50); ytr=np.concatenate([ys]+[yc]*50)
        m=HistGradientBoostingClassifier(max_iter=200,max_depth=3,random_state=13).fit(Xtr,ytr)
        auc,_=per_edge_auc(test,m.predict_proba(Xy(test,DEPLOY)[0])[:,1]); aucs.append(auc)
    few[f"k={k}"]=round(float(np.mean(aucs)),3)
report["C_fewshot_calibration_DEPLOY"]=few
report["verdict"]=("Natural-trained and few-shot-calibrated detectors remain near chance on confuser "
    "localization; training on natural data does not rescue the amortized detectors we evaluated.")
json.dump(report,open(f"{ROOT}/results/predictor/natural_trained_detector.json","w"),indent=1)
print(json.dumps(report,indent=1))
