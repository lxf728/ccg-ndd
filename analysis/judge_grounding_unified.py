#!/usr/bin/env python3
"""Judge grounding on the unified random-order run. No model calls.

Two deterministic recomputations from released artifacts:

(1) Per-arm pass-level confusion matrices between the run judge (gpt-5-nano)
    and the second judge (gpt-4.1-mini) for all 7,200 stored unified passes,
    so the re-scored arm accuracies are arithmetically reconcilable with the
    reported 97.7% pass-level agreement.

(2) Deterministic year-scoring of every stored unified pass (every gold --
    target and probe -- is a four-digit year; a pass is det-correct when the
    last four-digit year stated in the reader answer equals the gold, the
    same rule as the historical random-order sensitivity). Reports per-arm
    judge-vs-deterministic agreement and error rates, and the arm-level
    stable rates under deterministic scoring, grounding the load-bearing
    deletion-trap and arm-ordering verdicts in a non-LLM reference
    (the pre-registered human packet
    remains the definitive remedy).
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/experiments/unified_random_order_suite_gpt5nano"
MANIFEST = ROOT / "data_frozen/unified_suite/frozen_manifest.jsonl"
J2 = ROOT / "results/experiments/unified_second_judge/per_pass.jsonl"
OUT = ROOT / "results/experiments/judge_grounding_unified.json"
ARMS = ("no_edit", "deletion", "selection", "append", "enrich", "cas")
KINDS = ("q_T", "q_C")


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def det_correct(answer: str, gold: str) -> bool:
    years = re.findall(r"\b(\d{4})\b", answer or "")
    return bool(years) and years[-1] == str(gold).strip()


def wilson(k, n):
    import math
    if n == 0:
        return (float("nan"), float("nan"))
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (100 * (c - half) / d, 100 * (c + half) / d)


def main() -> int:
    manifest = {r["cluster_id"]: r for r in read_jsonl(MANIFEST)}
    cases = read_jsonl(RUN / "per_case.jsonl")
    j2 = {(r["cluster_id"], r["arm"], r["kind"], r["pass"]): r for r in read_jsonl(J2)}

    # ---- (1) per-arm confusion matrices judge1 x judge2 -------------------
    conf = defaultdict(lambda: {"bb": 0, "j1_only": 0, "j2_only": 0, "nn": 0})
    total = {"agree": 0, "n": 0}
    for r in j2.values():
        cell = conf[(r["arm"], r["kind"])]
        a, b = bool(r["orig_correct"]), bool(r["judge2_correct"])
        if a and b:
            cell["bb"] += 1
        elif a and not b:
            cell["j1_only"] += 1
        elif b and not a:
            cell["j2_only"] += 1
        else:
            cell["nn"] += 1
        total["agree"] += int(a == b)
        total["n"] += 1

    # ---- (2) deterministic year scoring -----------------------------------
    det = defaultdict(lambda: defaultdict(int))
    stable = defaultdict(lambda: {"j1": 0, "det": 0, "n": 0})
    for case in cases:
        m = manifest[case["cluster_id"]]
        for arm in ARMS:
            for kind in KINDS:
                rec = case["arms"].get(arm, {}).get(kind)
                if not rec or rec.get("status") != "ok":
                    continue
                gold = m[kind]["gold"]
                d_all, j_all = [], []
                for p in rec["passes"]:
                    if p.get("status") != "ok" or p.get("correct") is None:
                        continue
                    d = det_correct(p.get("reader_answer", ""), gold)
                    j = bool(p["correct"])
                    d_all.append(d)
                    j_all.append(j)
                    cell = det[(arm, kind)]
                    cell["n"] += 1
                    cell["agree"] += int(d == j)
                    cell["judge_pos_det_neg"] += int(j and not d)   # judge says correct, year wrong
                    cell["judge_neg_det_pos"] += int(d and not j)   # judge says incorrect, year right
                    key2 = (case["cluster_id"], arm, kind, p["pass"])
                    if key2 in j2:
                        cell["n_j2"] += 1
                        cell["agree_j2"] += int(bool(j2[key2]["judge2_correct"]) == d)
                if len(d_all) == 2:
                    s = stable[(arm, kind)]
                    s["n"] += 1
                    s["j1"] += int(all(j_all))
                    s["det"] += int(all(d_all))

    def fmt_conf():
        out = {}
        for (arm, kind), c in sorted(conf.items()):
            n = sum(c.values())
            out[f"{arm}|{kind}"] = {**c, "n": n, "agreement_pct": 100 * (c["bb"] + c["nn"]) / n}
        return out

    def fmt_det():
        out = {}
        for (arm, kind), c in sorted(det.items()):
            out[f"{arm}|{kind}"] = {
                **{k: c[k] for k in ("n", "agree", "judge_pos_det_neg", "judge_neg_det_pos")},
                "agreement_pct": 100 * c["agree"] / c["n"] if c["n"] else None,
                "agreement_wilson": wilson(c["agree"], c["n"]),
                "judge2_agreement_pct": (100 * c["agree_j2"] / c["n_j2"]) if c["n_j2"] else None,
            }
        return out

    def fmt_stable():
        out = {}
        for (arm, kind), s in sorted(stable.items()):
            out[f"{arm}|{kind}"] = {
                "n": s["n"],
                "stable_rate_judge_pct": 100 * s["j1"] / s["n"],
                "stable_rate_det_pct": 100 * s["det"] / s["n"],
            }
        return out

    report = {
        "protocol": "judge-grounding-unified-v1 (deterministic; no model calls)",
        "judge2_pass_agreement_overall": {"agree": total["agree"], "n": total["n"],
                                          "pct": 100 * total["agree"] / total["n"]},
        "judge1_x_judge2_per_arm": fmt_conf(),
        "deterministic_year_scoring": {
            "rule": "pass det-correct iff last four-digit year in the reader answer equals the gold "
                    "(all unified golds, target and probe, are four-digit years)",
            "per_arm": fmt_det(),
            "stable_rates": fmt_stable(),
        },
    }
    OUT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report["judge2_pass_agreement_overall"], indent=1))
    for k, v in report["judge1_x_judge2_per_arm"].items():
        print(f"{k:18s} bb={v['bb']:4d} j1only={v['j1_only']:3d} j2only={v['j2_only']:3d} nn={v['nn']:4d} agree={v['agreement_pct']:.1f}%")
    print("--- deterministic year scoring (judge1 vs det) ---")
    for k, v in report["deterministic_year_scoring"]["per_arm"].items():
        print(f"{k:18s} n={v['n']:4d} agree={v['agreement_pct']:.1f}% jPOSdNEG={v['judge_pos_det_neg']:3d} jNEGdPOS={v['judge_neg_det_pos']:3d} (judge2 agree {v['judge2_agreement_pct']:.1f}%)")
    print("--- stable rates (judge vs det) ---")
    for k, v in report["deterministic_year_scoring"]["stable_rates"].items():
        print(f"{k:18s} n={v['n']:4d} judge={v['stable_rate_judge_pct']:.1f}% det={v['stable_rate_det_pct']:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
