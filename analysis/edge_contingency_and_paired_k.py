"""Two additional reanalyses, both local and API-free.

1. Edge-level reproduction contingency table (n=225 single-source edges):
   crosses full-context confusion reproduction with delete-recovery on the
   independent re-run (results/longterm/natural_neutral_replacement_newkg/
   neutral_eval.jsonl). Separates confusion-STATE reproduction (80.4%) from
   strict EDGE reproduction (still confused AND same deletion recovers).

2. Fully paired within-query K-contrast: exact McNemar of confused@K=50 vs
   confused@K=5 on the fixed cohorts (queries capability-ok at all K), the
   independence-clean complement to the Cochran-Armitage trend tests.

Usage: python3 analysis/edge_contingency_and_paired_k.py
Output: results/paper_stats/edge_contingency_and_paired_k.json
"""
import json, os
from scipy.stats import binomtest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = {}

rows = [json.loads(l) for l in open(
    f"{ROOT}/results/longterm/natural_neutral_replacement_newkg/neutral_eval.jsonl")]
n = len(rows)
a = sum(1 for r in rows if not r["full_correct"] and r["delete_correct"])
b = sum(1 for r in rows if not r["full_correct"] and not r["delete_correct"])
c = sum(1 for r in rows if r["full_correct"] and r["delete_correct"])
d = sum(1 for r in rows if r["full_correct"] and not r["delete_correct"])
out["edge_contingency"] = {
    "n": n,
    "still_confused_and_delete_recovers": a,
    "still_confused_no_recovery": b,
    "not_confused_delete_correct": c,
    "not_confused_delete_incorrect": d,
    "confusion_state_reproduction": round((a + b) / n, 4),
    "delete_recovery_marginal": round((a + c) / n, 4),
    "strict_edge_reproduction_conditional": round(a / (a + b), 4),
    "note": "re-run evaluates every edge in the qid's cached K=50 context; "
            "both-pass rule throughout",
}

out["paired_k_contrast"] = {}
for ds in ["longmemeval", "longmemeval_m", "locomo"]:
    rr = [json.loads(l) for l in open(
        f"{ROOT}/results/longterm/kgrowth_glite_nano_2run/{ds}_perrow.jsonl")]
    Ks = sorted(set(r["K"] for r in rr))
    byq = {}
    for r in rr:
        byq.setdefault(r["qid"], {})[r["K"]] = r
    cohort = [q for q, m in byq.items()
              if all(K in m and m[K]["final"] in ("no_failure", "confusion") for K in Ks)]
    n10 = sum(1 for q in cohort
              if byq[q][50]["final"] == "confusion" and byq[q][5]["final"] != "confusion")
    n01 = sum(1 for q in cohort
              if byq[q][5]["final"] == "confusion" and byq[q][50]["final"] != "confusion")
    out["paired_k_contrast"][ds] = {
        "cohort_n": len(cohort), "n10_confused_only_K50": n10,
        "n01_confused_only_K5": n01,
        "p_two_sided": round(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue, 4),
        "p_one_sided": round(binomtest(n01, n10 + n01, 0.5, alternative="less").pvalue, 4),
    }

dst = f"{ROOT}/results/paper_stats/edge_contingency_and_paired_k.json"
json.dump(out, open(dst, "w"), indent=1)
print(json.dumps(out, indent=1))
print("written:", dst)
