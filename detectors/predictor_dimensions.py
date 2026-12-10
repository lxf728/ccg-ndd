#!/usr/bin/env python3
"""
Predictor role, multi-dimensional. CPU only, uses existing features.
 D3a AUDIT TRIAGE (trap-level): rank contexts by predicted confusion risk -> lift curve:
     of the audits run first, what fraction of true confusions are discovered vs random order.
     (synth: label = Qwen confused; features = trap-aggregates, grouped 5-fold OOF scores)
 D3b LOO ORDERING (memory-level): within a trap, LOO in predictor-score order vs random/
     similarity order -> mean #LOO calls until the true confuser is hit.
     Reported on synth (in-dist; leakage-inflated, labeled) AND natural (transfer; honest).
 D4  CROSS-SCHEMA GENERALIZATION: leave-one-schema-out CV on synth confuser localization ->
     does in-dist skill generalize across trap schema types (vs memorizing templates)?
Output: results/predictor/dimensions_report.json
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

ROOT=str(Path(__file__).resolve().parents[1])
syn=[json.loads(l) for l in open(f"{ROOT}/results/predictor/synth_features/features.jsonl")]
nat=[json.loads(l) for l in open(f"{ROOT}/results/predictor/natural_features/features.jsonl")]
rng=np.random.default_rng(13)
report={}

SURF=["emb_cos_q","pair_max","pair_top2mean","jac_q","jac_nn","n_tok","has_year","has_reltime"]
ALL=SURF+["attn_all","attn_early","attn_mid","attn_late","attn_sum","ans_flip","dP_self"]
DEPLOY=["emb_cos_q","pair_max","pair_top2mean","jac_q","jac_nn","n_tok","ans_flip","dP_self"]

# ---------- D3a: trap-level triage ----------
gids=sorted(set(r["cluster_id"] for r in syn))
byc={c:[] for c in gids}
for r in syn: byc[r["cluster_id"]].append(r)
feats2=["emb_cos_q","pair_max","pair_top2mean","jac_q","attn_late","ans_flip","dP_self"]
XT=[]; yT=[]
for c in gids:
    rows=byc[c]; v=[]
    for f in feats2:
        col=np.array([float(x[f]) for x in rows])
        v+=[col.max(),col.mean(),col.std()]
    XT.append(v); yT.append(rows[0]["qwen_confused"])
XT=np.array(XT); yT=np.array(yT)
gkf=GroupKFold(5); oof=np.zeros(len(yT))
for tr,te in gkf.split(XT,yT,np.array(gids)):
    m=HistGradientBoostingClassifier(max_iter=200,random_state=13).fit(XT[tr],yT[tr])
    oof[te]=m.predict_proba(XT[te])[:,1]
order=np.argsort(-oof); tot=yT.sum()
lift={}
for frac in [0.1,0.2,0.3,0.5]:
    k=int(len(yT)*frac)
    lift[f"audit_top_{int(frac*100)}pct"]={
        "found_frac":round(float(yT[order[:k]].sum()/tot),3),
        "precision":round(float(yT[order[:k]].mean()),3),
        "random_baseline_found":frac}
report["D3a_triage_synth"]={"AUC":round(float(roc_auc_score(yT,oof)),3),"pos_rate":round(float(yT.mean()),3),"lift":lift,
    "note":"OOF grouped-CV scores; label=Qwen3-8B confused on full ctx"}

# ---------- D3b: LOO ordering savings ----------
def loo_cost(rows, scores):
    """#LOO calls until first true confuser probed, probing in score-desc order"""
    idx=np.argsort(-np.asarray(scores))
    roles=[rows[i]["role"] for i in idx]
    for k,role in enumerate(roles):
        if role=="confuser": return k+1
    return len(rows)
def eval_order(dataset, score_fn, only_conf=True):
    costs=[]
    byg={}
    for r in dataset: byg.setdefault((r.get("cluster_id") or (r["ds"],r["qid"],r["K"])),[]).append(r)
    for g,rows in byg.items():
        if only_conf and not rows[0].get("qwen_confused",1): continue
        if not any(r["role"]=="confuser" for r in rows): continue
        costs.append(loo_cost(rows,[score_fn(r) for r in rows]))
    return round(float(np.mean(costs)),2), len(costs)
# synth model scores (OOF, ALL features) for memory-level
ys=np.array([1 if r["role"]=="confuser" else 0 for r in syn])
gs=np.array([r["cluster_id"] for r in syn])
Xs=np.array([[float(r[f]) for f in ALL] for r in syn])
oofm=np.zeros(len(ys))
for tr,te in gkf.split(Xs,ys,gs):
    m=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.08,max_depth=4,random_state=13).fit(Xs[tr],ys[tr])
    oofm[te]=m.predict_proba(Xs[te])[:,1]
smap={id(r):oofm[i] for i,r in enumerate(syn)}
d3b={}
d3b["synth_model_order"],n1=eval_order(syn,lambda r:smap[id(r)])
d3b["synth_random_order"],_=eval_order(syn,lambda r:rng.random())
d3b["synth_simq_order"],_=eval_order(syn,lambda r:r["emb_cos_q"])
# natural: deploy-feature model trained on synth
Xs2=np.array([[float(r[f]) for f in DEPLOY] for r in syn])
mdl=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.08,max_depth=4,random_state=13).fit(Xs2,ys)
Xn=np.array([[float(r[f]) for f in DEPLOY] for r in nat])
scn=mdl.predict_proba(Xn)[:,1]
nmap={id(r):scn[i] for i,r in enumerate(nat)}
d3b["natural_model_order"],n2=eval_order(nat,lambda r:nmap[id(r)],only_conf=False)
d3b["natural_random_order"],_=eval_order(nat,lambda r:rng.random(),only_conf=False)
d3b["natural_simq_order"],_=eval_order(nat,lambda r:r["emb_cos_q"],only_conf=False)
d3b["n_synth_traps"]=n1; d3b["n_natural_edges"]=n2
report["D3b_loo_ordering"]=d3b

# ---------- D4: leave-one-schema-out ----------
schemas=sorted(set(r["schema"] for r in syn if r.get("schema")))
d4={}
for sc in schemas:
    tr=[i for i,r in enumerate(syn) if r.get("schema")!=sc]
    te=[i for i,r in enumerate(syn) if r.get("schema")==sc]
    if len(te)<50: continue
    m=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.08,max_depth=4,random_state=13).fit(Xs[tr],ys[tr])
    sc_scores=m.predict_proba(Xs[te])[:,1]
    # per-trap AUC within held-out schema
    aucs=[]
    byg={}
    for j,i in enumerate(te): byg.setdefault(syn[i]["cluster_id"],[]).append((i,sc_scores[j]))
    for c,items in byg.items():
        yy=np.array([ys[i] for i,_ in items]); ss=np.array([s for _,s in items])
        if 0<yy.sum()<len(yy): aucs.append(roc_auc_score(yy,ss))
    d4[sc]={"n_traps":len(byg),"per_trap_AUC":round(float(np.mean(aucs)),3)}
report["D4_leave_one_schema_out"]=d4

json.dump(report,open(f"{ROOT}/results/predictor/dimensions_report.json","w"),indent=1)
print(json.dumps(report,indent=1))
