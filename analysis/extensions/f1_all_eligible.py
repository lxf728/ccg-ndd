"""Recompute the F1 result on all 639 eligible queries from the released labels.

Labels: when the chain judge and GPT-5.4 agree, keep their label; otherwise use
the arm-blind third-model verdict (correct iff it conveys the reference and makes
no false claim); a disagreement without a verdict falls back to GPT-5.4.

Tests: exact two-sided query-cluster sign-flip test on per-query sums over the
four orders, Holm over the three contrasts of a reader, then x3 for the looks
at 96, 496 and 639 queries.

    python analysis/extensions/f1_all_eligible.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "results" / "extensions" / "f1_all_eligible"
CONTRASTS = [("0", "8"), ("0", "noncompeting_8"), ("noncompeting_8", "8")]


def load_labels():
    labels = {}
    with open(D / "census_labels.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["reader"], r["case_id"], int(r["permutation"]), r["condition"], int(r["pass"]))
            labels[key] = (r["native"] == "1", r["gpt54"] == "1")
    verdict = {}
    with open(D / "verdicts.jsonl", encoding="utf-8") as f:
        for line in f:
            v = json.loads(line)
            verdict[v["unit_id"]] = v["label"]
    adjudicated = {}
    with open(D / "units.jsonl", encoding="utf-8") as f:
        for line in f:
            u = json.loads(line)
            if u["set"] != "disagreement" or u["unit_id"] not in verdict:
                continue
            for reader, perm, cond, ps, _, _ in u["occurrences"]:
                adjudicated[(reader, u["case_id"], perm, cond, ps)] = verdict[u["unit_id"]]
    final = {}
    for key, (nat, gpt) in labels.items():
        final[key] = nat if nat == gpt else adjudicated.get(key, gpt)
    return final


def sign_flip_p(d):
    """Exact two-sided p for sum(s_q * d_q) with independent random signs."""
    dist = {0: 1}
    for x in d:
        if x == 0:
            continue
        new = defaultdict(int)
        for s, c in dist.items():
            new[s + x] += c
            new[s - x] += c
        dist = new
    obs = abs(sum(d))
    total = sum(dist.values())
    return sum(c for s, c in dist.items() if abs(s) >= obs) / total


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def main():
    final = load_labels()
    stable = defaultdict(lambda: defaultdict(int))  # (reader, case) -> cond -> stable blocks
    for (reader, case, perm, cond, ps), ok in final.items():
        if ps == 1 and ok and final[(reader, case, perm, cond, 2)]:
            stable[(reader, case)][cond] += 1
    report = json.load(open(D / "report.json", encoding="utf-8"))["primary"]
    for reader in ["gemini", "gpt4omini", "qwen3_8b"]:
        cases = sorted({k[1] for k in final if k[0] == reader})
        n = len(cases)
        rows = []
        for a, b in CONTRASTS:
            d = [stable[(reader, c)][a] - stable[(reader, c)][b] for c in cases]
            rows.append((f"{a} - {b}", 100 * sum(d) / (4 * n), sign_flip_p(d)))
        adj = holm([p for _, _, p in rows])
        print(f"{reader} (n={n})")
        for (name, diff, p), h in zip(rows, adj):
            ref = report[reader]["census"][name]
            print(f"  {name:20s} diff {diff:6.3f}  p {p:.6f}  Holm {h:.6f}  x3 looks {min(1, 3 * h):.4f}"
                  f"   [report: {ref['diff_pts']}, {ref['p_exact']:.6f}, {ref['holm_x3_looks']:.4f}]")


if __name__ == "__main__":
    main()
