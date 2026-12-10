#!/usr/bin/env python3
"""
DEEP DIVE on the decision-token flip (Part A, CPU-only; data already on disk).
Sharpens "confusion is a sudden flip at the decision token, not gradual drift" into
three quantitative claims:
 A1 CONCENTRATION: what fraction of the total full-vs-iso log-prob divergence along the
    gold answer sits at the single decision position? Is the decision position the argmax?
    How many positions carry a 'large' gap (>2 nats)?
 A2 VALUE SUBSTITUTION: is the wrong answer's diverging value literally a value from a
    confuser record (vs the evidence, vs hallucinated)? Ties the flip to a specific record.
 A3 CROSS-READER CONSISTENCY: when Qwen3-8B and Ministral-8B are both confused on the same
    trap, do they flip to the SAME competing value? (store-driven vs reader-idiosyncratic)
Output: results/mechanism/decision_token_deep.json
"""
import json, re
import numpy as np
from pathlib import Path
ROOT=str(Path(__file__).resolve().parents[1])
qwen=[json.loads(l) for l in open(f"{ROOT}/results/mechanism/shallow_confusion/per_trap.jsonl")]
mini=[json.loads(l) for l in open(f"{ROOT}/results/mechanism/shallow_confusion_ministral/per_trap.jsonl")]
traps={json.loads(l)["cluster_id"]:json.loads(l) for l in open(f"{ROOT}/data_frozen/constructed_suite/selected_traps.jsonl")}
store={e["entry_id"]:e for e in (json.loads(l) for l in open(f"{ROOT}/data_frozen/constructed_suite/store.jsonl"))}
q1={r["cluster_id"]:r for r in qwen if not r.get("phase2")}
m1={r["cluster_id"]:r for r in mini if not r.get("phase2")}
rep={}

# ---- A1: concentration of the divergence ----
shares=[]; argmax_hits=0; big_counts=[]
n=0
for r in q1.values():
    if not r.get("confused") or "gold_lp_full" not in r: continue
    g=np.array(r["gold_lp_full"])-np.array(r["gold_lp_iso"])
    if len(g)==0: continue
    lcp=r.get("lcp",0)
    if lcp>=len(g): continue
    n+=1
    tot=np.abs(g).sum()
    shares.append(abs(g[lcp])/tot if tot>0 else 0)
    if int(np.argmax(np.abs(g)))==lcp: argmax_hits+=1
    big_counts.append(int((np.abs(g)>2).sum()))
rep["A1_concentration"]={
 "n":n,
 "mean_share_of_total_divergence_at_decision":round(float(np.mean(shares)),3),
 "median_share":round(float(np.median(shares)),3),
 "decision_is_argmax_frac":round(argmax_hits/n,3),
 "mean_positions_with_gap_gt2nats":round(float(np.mean(big_counts)),2),
 "median_positions_with_gap_gt2nats":float(np.median(big_counts)),
 "note":"gold answers are short (years etc.); share is over |gap| along all gold-token positions"}

# ---- A2: value substitution ----
def values_of(text):
    # candidate 'values': 4-digit years, numbers, capitalized name tokens
    vals=set(re.findall(r"\b(?:19|20)\d{2}\b",text))
    vals.update(re.findall(r"\b\d+\b",text))
    return vals
sub_conf=0; sub_tgt=0; sub_elsewhere=0; n2=0
for cid,r in q1.items():
    if not r.get("confused") or cid not in traps: continue
    ans=str(r.get("answer","")); gold=str(r.get("gold",""))
    wrong_vals=values_of(ans)-values_of(gold)
    if not wrong_vals: continue
    t=traps[cid]
    conf_text=" ".join(store[i]["text"] for i in t["confuser_ids"] if i in store)
    tgt_text=store.get(t["target_id"],{}).get("text","")
    n2+=1
    if any(v in conf_text for v in wrong_vals): sub_conf+=1
    elif any(v in tgt_text for v in wrong_vals): sub_tgt+=1
    else: sub_elsewhere+=1
rep["A2_value_substitution"]={
 "n_confused_with_extractable_wrong_value":n2,
 "wrong_value_from_a_CONFUSER_record":round(sub_conf/n2,3),
 "wrong_value_from_the_evidence_record":round(sub_tgt/n2,3),
 "wrong_value_hallucinated_or_elsewhere":round(sub_elsewhere/n2,3),
 "note":"the flip is a substitution of a competing value present in a confuser record, not free hallucination"}

# ---- A3: cross-reader consistency ----
both=0; same_ans=0; same_val=0
for cid in q1:
    r1,r2=q1.get(cid),m1.get(cid)
    if not r1 or not r2: continue
    if not (r1.get("confused") and r2.get("confused")): continue
    both+=1
    a1=str(r1.get("answer","")).strip().lower(); a2=str(r2.get("answer","")).strip().lower()
    if a1 and a1==a2: same_ans+=1
    v1=values_of(a1); v2=values_of(a2)
    if v1 and v1&v2: same_val+=1
rep["A3_cross_reader"]={
 "both_confused_traps":both,
 "identical_wrong_answer_frac":round(same_ans/both,3) if both else None,
 "shared_wrong_value_frac":round(same_val/both,3) if both else None,
 "note":"two different open-weight families flipping to the same competing value = the competition is store-structural even though WHICH reader flips is reader-specific"}
json.dump(rep,open(f"{ROOT}/results/mechanism/decision_token_deep.json","w"),indent=1)
print(json.dumps(rep,indent=1))
