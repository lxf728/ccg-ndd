#!/usr/bin/env python3
"""Pre-registered analysis for the prospective adjudication packet.

Consumes the filled annotator sheets of
results/experiments/prospective_adjudication_packet_v1 and emits the PREREG.md
statistics: inter-annotator agreement, human-vs-judge agreement (per stratum
and stratum-weighted), per-arm judge error rates, and the enrich-vs-no_edit
differential-error Fisher tests.  Exits 2 while sheets are blank.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    if not a:
        return None
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = Counter(a), Counter(b)
    pe = sum((pa[l] / n) * (pb[l] / n) for l in labels)
    return (po - pe) / (1 - pe) if pe < 1 else None


def fisher(a, b, c, d) -> float:
    n, r1, c1 = a + b + c + d, a + b, a + c
    def p_of(x):
        return comb(c1, x) * comb(n - c1, r1 - x) / comb(n, r1)
    lo, hi = max(0, r1 + c1 - n), min(r1, c1)
    p_obs = p_of(a)
    return min(1.0, sum(p_of(x) for x in range(lo, hi + 1) if p_of(x) <= p_obs * (1 + 1e-9)))


def read_sheet(path: Path) -> dict[str, str]:
    out = {}
    if not path.exists():
        return out
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lab = (row.get("human_correct") or "").strip().lower()
            if lab:
                out[row["item_id"]] = lab
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packet", type=Path,
                    default=ROOT / "results/experiments/prospective_adjudication_packet_v1")
    args = ap.parse_args(argv)
    pk = args.packet

    manifest = json.loads((pk / "manifest.json").read_text())
    key = {json.loads(l)["item_id"]: json.loads(l)
           for l in (pk / "KEY_provenance_do_not_open.jsonl").read_text().splitlines() if l.strip()}
    A = read_sheet(pk / "sheet_annotator_A.csv")
    B = read_sheet(pk / "sheet_annotator_B.csv")
    ADJ = read_sheet(pk / "sheet_annotator_adjudicator.csv")

    labeled = [i for i in key if i in A and i in B]
    if not labeled:
        print("sheets blank; nothing to analyze", file=sys.stderr)
        return 2

    human = {}
    for i in labeled:
        if A[i] == B[i]:
            human[i] = A[i]
        elif i in ADJ:
            lab, k = Counter([A[i], B[i], ADJ[i]]).most_common(1)[0]
            human[i] = lab if k >= 2 else "unclear"
    resolved = [i for i in human if human[i] in ("correct", "incorrect")]

    def agree_stats(ids):
        h = [human[i] for i in ids]
        j = ["correct" if key[i]["judge_correct"] else "incorrect" for i in ids]
        return {
            "n": len(ids),
            "raw_agreement": sum(x == y for x, y in zip(h, j)) / len(ids) if ids else None,
            "kappa": cohen_kappa(h, j),
        }

    strata = {}
    weights_num, weights_den = 0.0, 0.0
    sizes = manifest["strata_population_sizes"]
    for arm in ("no_edit", "selection", "enrich", "cas"):
        for verdict in ("correct", "incorrect"):
            ids = [i for i in resolved
                   if key[i]["arm"] == arm and
                   ("correct" if key[i]["judge_correct"] else "incorrect") == verdict]
            st = agree_stats(ids)
            strata[f"{arm}|{verdict}"] = st
            w = sizes.get(f"{arm}|{verdict}", 0)
            if st["raw_agreement"] is not None:
                weights_num += w * st["raw_agreement"]
                weights_den += w

    per_arm_errors = {}
    for arm in ("no_edit", "selection", "enrich", "cas"):
        ids = [i for i in resolved if key[i]["arm"] == arm]
        fc = sum(1 for i in ids if key[i]["judge_correct"] and human[i] == "incorrect")
        nc = sum(1 for i in ids if key[i]["judge_correct"])
        fi = sum(1 for i in ids if not key[i]["judge_correct"] and human[i] == "correct")
        ni = sum(1 for i in ids if not key[i]["judge_correct"])
        per_arm_errors[arm] = {
            "judge_correct_but_human_incorrect": [fc, nc],
            "judge_incorrect_but_human_correct": [fi, ni],
        }
    e, n0 = per_arm_errors.get("enrich", {}), per_arm_errors.get("no_edit", {})
    diff_tests = {}
    for direction in ("judge_correct_but_human_incorrect", "judge_incorrect_but_human_correct"):
        (a, na), (c, nc_) = e[direction], n0[direction]
        diff_tests[direction] = {
            "enrich": [a, na], "no_edit": [c, nc_],
            "fisher_p": fisher(a, na - a, c, nc_ - c) if na and nc_ else None,
        }

    ha = [A[i] for i in labeled]
    hb = [B[i] for i in labeled]
    report = {
        "protocol": "prospective-adjudication-v1 (pre-registered)",
        "n_labeled_by_both": len(labeled),
        "n_resolved": len(resolved),
        "inter_annotator": {
            "raw_agreement": sum(x == y for x, y in zip(ha, hb)) / len(labeled),
            "kappa": cohen_kappa(ha, hb),
        },
        "human_vs_judge_pooled_unweighted": agree_stats(resolved),
        "human_vs_judge_stratum_weighted_raw_agreement": (
            weights_num / weights_den if weights_den else None),
        "per_stratum": strata,
        "per_arm_judge_error_rates": per_arm_errors,
        "enrich_vs_no_edit_differential_error": diff_tests,
    }
    (pk / "adjudication_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
