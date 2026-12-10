#!/usr/bin/env python3
"""
Train the confusion predictor (Track B) + internal-feature study (Track C) on synth features.
CPU only. Inputs: results/predictor/synth_features/{features.jsonl,hidden_last.bin,hidden_mid.bin}

Tasks:
  T1 confuser localization (memory-level): rank confusers within each trap.
     Feature families (all GOLD-FREE unless noted):
       SIM    : emb_cos_q                       (the similarity baseline that "fails")
       SURF   : + pair_max,pair_top2mean,jac_q,jac_nn,n_tok,has_year,has_reltime
       ATTN   : attention stats
       BEHAV  : ans_flip, dP_self               (LOO behavioral, gold-free)
       HID    : linear probe on pooled hidden states (last & mid layer)
       ALL    : SURF+ATTN+BEHAV
       +GOLD  : dP_gold reference upper bound
     Eval: grouped 5-fold CV by cluster; per-trap AUC(conf vs target+filler) mean, recall@1/@2,
           and target-identification AUC.
  T2 trap-level confusion prediction: predict qwen_confused from trap-aggregate features
     (max/mean/std of memory features). Grouped CV AUC.
Output: results/predictor/train_report.json + printed table.
"""
import json, os
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

ROOT=str(Path(__file__).resolve().parents[1])
FD=f"{ROOT}/results/predictor/synth_features"
OUT=f"{ROOT}/results/predictor"
rows=[json.loads(l) for l in open(f"{FD}/features.jsonl")]
N=len(rows)
hid_last=np.fromfile(f"{FD}/hidden_last.bin",dtype=np.float16).reshape(N,-1).astype(np.float32)
hid_mid=np.fromfile(f"{FD}/hidden_mid.bin",dtype=np.float16).reshape(N,-1).astype(np.float32)
print(f"rows={N} hidden={hid_last.shape}")

SCALAR={
 "SIM":["emb_cos_q"],
 "SURF":["emb_cos_q","pair_max","pair_top2mean","jac_q","jac_nn","n_tok","has_year","has_reltime"],
 "ATTN":["attn_all","attn_early","attn_mid","attn_late","attn_sum"],
 "BEHAV":["ans_flip","dP_self"],
 "ALL":["emb_cos_q","pair_max","pair_top2mean","jac_q","jac_nn","n_tok","has_year","has_reltime",
        "attn_all","attn_early","attn_mid","attn_late","attn_sum","ans_flip","dP_self"],
 "ALL+GOLD":["emb_cos_q","pair_max","pair_top2mean","jac_q","jac_nn","n_tok","has_year","has_reltime",
        "attn_all","attn_early","attn_mid","attn_late","attn_sum","ans_flip","dP_self","dP_gold"],
 "GOLD_ONLY":["dP_gold"],
}
y=np.array([1 if r["role"]=="confuser" else 0 for r in rows])
is_t=np.array([1 if r["role"]=="target" else 0 for r in rows])
groups=np.array([r["cluster_id"] for r in rows])
conf_trap=np.array([r["qwen_confused"] for r in rows])
def X_of(feats): return np.array([[float(r[f]) for f in feats] for r in rows])

def per_trap_metrics(scores):
    """AUC(conf vs rest) per trap; recall@1/@2 for confusers; AUC(target vs conf) via -score? no: report separately"""
    aucs=[]; r1=[]; r2=[]; taucs=[]
    byc={}
    for i,c in enumerate(groups): byc.setdefault(c,[]).append(i)
    for c,idx in byc.items():
        s=np.array([scores[i] for i in idx]); yy=np.array([y[i] for i in idx]); tt=np.array([is_t[i] for i in idx])
        if yy.sum()>0 and (1-yy).sum()>0:
            aucs.append(roc_auc_score(yy,s))
            top=np.argsort(-s)
            r1.append(float(yy[top[0]]==1))
            r2.append(float(yy[top[:2]].max()==1))
        if tt.sum()>0 and yy.sum()>0:
            m=(tt==1)|(yy==1)
            taucs.append(roc_auc_score(tt[m], -s[m]))  # low confuser-score should mark target
    return dict(AUC_conf=round(float(np.mean(aucs)),3), recall_at1=round(float(np.mean(r1)),3),
                recall_at2=round(float(np.mean(r2)),3), AUC_target_by_lowscore=round(float(np.mean(taucs)),3))

def cv_scores(X, model_kind="gbm"):
    """grouped 5-fold CV; returns oof scores"""
    oof=np.zeros(len(y))
    gkf=GroupKFold(n_splits=5)
    for tr,te in gkf.split(X,y,groups):
        if model_kind=="gbm":
            m=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.08,max_depth=4,random_state=13)
        else:
            m=LogisticRegression(max_iter=2000,C=1.0)
        m.fit(X[tr],y[tr])
        oof[te]=m.predict_proba(X[te])[:,1]
    return oof

report={"n_rows":N,"n_traps":len(set(groups)),"qwen_confused_rate":round(float(np.mean([r['qwen_confused'] for r in rows if r['role']=='target'])),3)}
res={}
print(f"\n=== T1 confuser localization (grouped 5-fold CV, {len(set(groups))} traps) ===")
print(f"{'family':<12}{'model':<6}{'AUC_conf':>9}{'rec@1':>7}{'rec@2':>7}{'tgtAUC':>8}")
for fam,feats in SCALAR.items():
    X=X_of(feats)
    kind="lr" if fam in ("SIM","GOLD_ONLY") else "gbm"
    oof=cv_scores(X,kind)
    m=per_trap_metrics(oof)
    res[fam]={**m,"model":kind}
    print(f"{fam:<12}{kind:<6}{m['AUC_conf']:>9}{m['recall_at1']:>7}{m['recall_at2']:>7}{m['AUC_target_by_lowscore']:>8}")
# hidden probes
for nm,H in [("HID_last",hid_last),("HID_mid",hid_mid)]:
    # PCA-free linear probe with normalization
    mu=H.mean(0); sd=H.std(0)+1e-6; Hn=(H-mu)/sd
    oof=np.zeros(len(y)); gkf=GroupKFold(5)
    for tr,te in gkf.split(Hn,y,groups):
        m=LogisticRegression(max_iter=1000,C=0.05)
        m.fit(Hn[tr],y[tr]); oof[te]=m.predict_proba(Hn[te])[:,1]
    m=per_trap_metrics(oof); res[nm]={**m,"model":"linear_probe"}
    print(f"{nm:<12}{'lp':<6}{m['AUC_conf']:>9}{m['recall_at1']:>7}{m['recall_at2']:>7}{m['AUC_target_by_lowscore']:>8}")
# ALL + hidden(last, PCA64)
from sklearn.decomposition import PCA
pca=PCA(n_components=64,random_state=13).fit(hid_last)
Hp=pca.transform(hid_last)
Xall=np.concatenate([X_of(SCALAR["ALL"]),Hp],1)
oof=cv_scores(Xall,"gbm"); m=per_trap_metrics(oof)
res["ALL+HID64"]={**m,"model":"gbm"}
print(f"{'ALL+HID64':<12}{'gbm':<6}{m['AUC_conf']:>9}{m['recall_at1']:>7}{m['recall_at2']:>7}{m['AUC_target_by_lowscore']:>8}")
report["T1_confuser_localization"]=res

# T2 trap-level
print("\n=== T2 trap-level confusion prediction (does the reader get confused?) ===")
tids=sorted(set(groups))
trap_rows={c:[] for c in tids}
for i,c in enumerate(groups): trap_rows[c].append(i)
feats2=["emb_cos_q","pair_max","pair_top2mean","jac_q","attn_late","ans_flip","dP_self"]
XT=[]; yT=[]; gT=[]
for c in tids:
    idx=trap_rows[c]
    v=[]
    for f in feats2:
        col=np.array([float(rows[i][f]) for i in idx])
        v+= [col.max(),col.mean(),col.std()]
    XT.append(v); yT.append(rows[idx[0]]["qwen_confused"]); gT.append(c)
XT=np.array(XT); yT=np.array(yT)
if 0<yT.mean()<1:
    gkf=GroupKFold(5); oofT=np.zeros(len(yT))
    for tr,te in gkf.split(XT,yT,np.array(gT)):
        m=HistGradientBoostingClassifier(max_iter=200,random_state=13).fit(XT[tr],yT[tr])
        oofT[te]=m.predict_proba(XT[te])[:,1]
    auc=roc_auc_score(yT,oofT)
    report["T2_trap_level"]={"AUC":round(float(auc),3),"pos_rate":round(float(yT.mean()),3),"n":len(yT)}
    print(f"AUC={auc:.3f} (pos_rate={yT.mean():.2f}, n={len(yT)}) NOTE: all traps confuse the SELECTION reader; label here is Qwen3-8B confusion")
else:
    report["T2_trap_level"]={"note":"degenerate labels","pos_rate":float(yT.mean())}
    print("degenerate labels; skip")

json.dump(report,open(f"{OUT}/train_report.json","w"),indent=1)
print(f"\nDONE -> {OUT}/train_report.json")
