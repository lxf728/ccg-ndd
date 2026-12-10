"""Fixed-cohort Cochran-Armitage trend for the 6,124-job LoCoMo audit.

This script computes the reported fixed-cohort result from the final per-row
file using the same code path as the stats-pack builder (fixed cohort = qids
with final in
{no_failure, confusion} at ALL K), writing a separate artifact so the rest of
the stats pack is untouched. S and M are recomputed as a code-path validation
against the values already in the paper (z=1.425/p=0.077, z=2.127/p=0.017).

Usage: python3 analysis/locomo_fixed_cohort.py
Output: results/paper_stats/locomo_fixed_cohort.json
"""
import json, math, os
import numpy as np
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ca_trend(tab):
    scores = np.array([t[0] for t in tab], float)
    pos = np.array([t[1] for t in tab], float)
    tot = np.array([t[2] for t in tab], float)
    N = tot.sum(); pbar = pos.sum() / N
    num = (pos - tot * pbar) @ scores
    den = math.sqrt(pbar * (1 - pbar) * ((tot * scores ** 2).sum() - ((tot * scores).sum() ** 2) / N))
    if den == 0:
        return None
    z = num / den
    return {"z": round(float(z), 3), "p_one_sided": round(float(1 - norm.cdf(z)), 6)}


out = {"method": "identical to the stats-pack fixed-cohort path; "
                 "cohort = qids with final in {no_failure, confusion} at all K",
       "source": "results/longterm/kgrowth_glite_nano_2run/<ds>_perrow.jsonl (completed runs)"}
for ds in ["longmemeval", "longmemeval_m", "locomo"]:
    p = f"{ROOT}/results/longterm/kgrowth_glite_nano_2run/{ds}_perrow.jsonl"
    rows = [json.loads(l) for l in open(p)]
    Ks = sorted(set(r["K"] for r in rows))
    byq = {}
    for r in rows:
        byq.setdefault(r["qid"], {})[r["K"]] = r
    cohort = [q for q, m in byq.items()
              if all(K in m and m[K]["final"] in ("no_failure", "confusion") for K in Ks)]
    per_K, tab = {}, []
    for K in Ks:
        conf = sum(1 for q in cohort if byq[q][K]["final"] == "confusion")
        per_K[K] = {"n_confusion": conf, "rate": round(conf / len(cohort), 4)}
        tab.append((K, conf, len(cohort)))
    out[ds] = {"n_rows": len(rows), "cohort_n": len(cohort), "per_K": per_K,
               "trend_test_CA": ca_trend(tab)}

dst = f"{ROOT}/results/paper_stats/locomo_fixed_cohort.json"
json.dump(out, open(dst, "w"), indent=1)
print(json.dumps(out, indent=1))
print("written:", dst)
