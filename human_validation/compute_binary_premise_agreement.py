#!/usr/bin/env python3
"""Pre-registered analysis for the human binary-premise packet.

Consumes the filled annotator sheets of results/experiments/human_binary_packet_v1
and emits every statistic fixed in that packet's PREREG.md:

  1. inter-annotator raw agreement + Cohen's kappa ({yes,no,unclear} and
     binarized yes-vs-not-yes);
  2. adjudicated human label per item (majority of three where A and B
     disagree; adjudicator sheet may be sparse -- only disagreements needed);
  3. human-vs-panel-majority concordance (raw agreement + kappa);
  4. human yes-share with Wilson 95% CI;
  5. Rogan-Gladen misclassification-corrected population yes-share for the
     panel's 225-item estimate, using panel sensitivity/specificity measured
     against the adjudicated human labels.

Usage:
  python3 human_validation/compute_binary_premise_agreement.py \
      [--packet results/experiments/human_binary_packet_v1]
Exits 2 (without writing a report) while sheets are still blank.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    z = 1.959963984540054
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    if not a:
        return None
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = Counter(a), Counter(b)
    pe = sum((pa[l] / n) * (pb[l] / n) for l in labels)
    return (po - pe) / (1 - pe) if pe < 1 else None


def read_sheet(path: Path) -> dict[str, str]:
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lab = (row.get("both_can_be_true") or "").strip().lower()
            if lab:
                out[row["item_id"]] = lab
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packet", type=Path,
                    default=ROOT / "results/experiments/human_binary_packet_v1")
    args = ap.parse_args(argv)
    pk = args.packet

    manifest = json.loads((pk / "manifest.json").read_text())
    sample = manifest["sample_item_ids"]
    A = read_sheet(pk / "sheet_annotator_A.csv")
    B = read_sheet(pk / "sheet_annotator_B.csv")
    ADJ = read_sheet(pk / "sheet_annotator_adjudicator.csv") if (
        pk / "sheet_annotator_adjudicator.csv").exists() else {}

    labeled = [i for i in sample if i in A and i in B]
    if len(labeled) < len(sample):
        print(f"sheets incomplete: {len(labeled)}/{len(sample)} items labeled by both annotators",
              file=sys.stderr)
        if not labeled:
            return 2

    a = [A[i] for i in labeled]
    b = [B[i] for i in labeled]
    binz = lambda xs: ["yes" if x == "yes" else "not_yes" for x in xs]

    disagreements = [i for i in labeled if A[i] != B[i]]
    human = {}
    unadjudicated = []
    for i in labeled:
        if A[i] == B[i]:
            human[i] = A[i]
        elif i in ADJ:
            votes = Counter([A[i], B[i], ADJ[i]])
            lab, k = votes.most_common(1)[0]
            human[i] = lab if k >= 2 else "unclear"
        else:
            unadjudicated.append(i)

    key = {json.loads(l)["item_id"]: json.loads(l)["panel_majority"]
           for l in (pk / "KEY_panel_majority_do_not_open.jsonl").read_text().splitlines() if l.strip()}
    both = [i for i in human if i in key and key[i] != "missing"]
    h = [("yes" if human[i] == "yes" else "not_yes") for i in both]
    p = [("yes" if key[i] == "yes" else "not_yes") for i in both]

    yes_k = sum(1 for i in human.values() if i == "yes")
    # Rogan-Gladen: correct the panel's population rate with panel sens/spec vs human
    tp = sum(1 for x, y in zip(h, p) if x == "yes" and y == "yes")
    fn = sum(1 for x, y in zip(h, p) if x == "yes" and y != "yes")
    fp = sum(1 for x, y in zip(h, p) if x != "yes" and y == "yes")
    tn = sum(1 for x, y in zip(h, p) if x != "yes" and y != "yes")
    sens = tp / (tp + fn) if tp + fn else None
    spec = tn / (tn + fp) if tn + fp else None
    pop_panel_yes = manifest["panel_majority_yes_on_population"] / manifest["n_population"]
    rg = None
    if sens is not None and spec is not None and (sens + spec) > 1:
        rg = max(0.0, min(1.0, (pop_panel_yes + spec - 1) / (sens + spec - 1)))

    report = {
        "protocol": "binary-premise-agreement-v1 (pre-registered)",
        "n_sample": len(sample),
        "n_labeled_by_both": len(labeled),
        "n_disagreements_A_vs_B": len(disagreements),
        "n_unadjudicated_disagreements": len(unadjudicated),
        "inter_annotator": {
            "raw_agreement_3class": sum(x == y for x, y in zip(a, b)) / len(labeled) if labeled else None,
            "kappa_3class": cohen_kappa(a, b),
            "raw_agreement_binary": sum(x == y for x, y in zip(binz(a), binz(b))) / len(labeled) if labeled else None,
            "kappa_binary": cohen_kappa(binz(a), binz(b)),
        },
        "human_vs_panel_majority": {
            "n": len(both),
            "raw_agreement_binary": sum(x == y for x, y in zip(h, p)) / len(both) if both else None,
            "kappa_binary": cohen_kappa(h, p),
            "panel_sensitivity_vs_human": sens,
            "panel_specificity_vs_human": spec,
        },
        "human_yes_share": {
            "k": yes_k, "n": len(human),
            "rate": yes_k / len(human) if human else None,
            "wilson95": wilson(yes_k, len(human)),
        },
        "panel_population_yes_rate": pop_panel_yes,
        "rogan_gladen_corrected_population_yes_rate": rg,
        "labels": {i: {"A": A[i], "B": B[i], "adjudicator": ADJ.get(i, ""),
                       "human": human.get(i, "UNRESOLVED"), "panel": key.get(i)}
                   for i in labeled},
    }
    out = pk / "agreement_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in report if k != "labels"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
