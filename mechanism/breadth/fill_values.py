"""Print the placeholder->value map for the paper from the result reports."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def pct(x, d=1):
    return f"{100*x:.{d}f}"


def main() -> None:
    out = {}

    # --- broad mechanism ---
    p = ROOT / "runs/broad_mechanism/report.json"
    if os.path.exists(p):
        r = json.load(open(p))
        short = {"year_baseline": "YR", "name": "NA", "location": "LO", "phrase": "PH", "multihop": "MH", "zh": "ZH"}
        for fam, s in short.items():
            d = r.get(fam)
            if not d:
                continue
            conf = d["confused"]
            cap = d["capability_ok"]
            # main table: Confused a/b, Subst %, Dec share %, Forced rec %
            out[f"BM{s}a"] = f"{conf}/{cap}"
            out[f"BM{s}b"] = pct(d["substitution"]["rate"], 0) if d["substitution"]["rate"] is not None else "--"
            out[f"BM{s}c"] = pct(d["decision_share_mean"], 0) if d["decision_share_mean"] is not None else "--"
            out[f"BM{s}d"] = pct(d["forced_recovery"]["rate"], 0) if d["forced_recovery"]["rate"] is not None else "--"
            # appendix full table
            out[f"BF{s}cap"] = f"{cap}/{d['n_generated']}"
            out[f"BF{s}con"] = f"{conf} ({pct(d['confusion_rate'],1)}\\%)" if d["confusion_rate"] is not None else str(conf)
            out[f"BF{s}sub"] = pct(d["substitution"]["rate"], 1) if d["substitution"]["rate"] is not None else "--"
            out[f"BF{s}ds"] = pct(d["decision_share_mean"], 1) if d["decision_share_mean"] is not None else "--"
            out[f"BF{s}am"] = pct(d["decision_argmax_rate"], 1) if d["decision_argmax_rate"] is not None else "--"
            out[f"BF{s}fr"] = pct(d["forced_recovery"]["rate"], 1) if d["forced_recovery"]["rate"] is not None else "--"
            out[f"BF{s}th"] = f"{d['two_horse_mass_mean']:.3f}" if d["two_horse_mass_mean"] is not None else "--"
            out[f"BF{s}gl"] = f"{d['gold_len_tokens_mean']:.1f}" if d["gold_len_tokens_mean"] is not None else "--"

    # --- relation panel ---
    p = ROOT / "runs/relation_panel/report.json"
    if os.path.exists(p):
        r = json.load(open(p))
        if len(r.get("panel_models", [])) == 3:
            part = r["partition"]
            mis = part["mis_binding (different_subject+different_event)"]
            slot = part["same_slot_competition (direct_conflict+temporal_update)"]
            dc = part["direct_conflict_only"]
            ks = r["pairwise_cohen_kappa"]
            out["PANELSUMMARY"] = (
                f"majority labels assign {pct(mis['rate'],1)}\\% of cases to cross-entity or cross-event "
                f"mis-binding, {pct(slot['rate'],1)}\\% to same-slot competition (direct conflict "
                f"{pct(dc['rate'],1)}\\%, the rest temporal updates), with {pct(r['unanimity_rate'],1)}\\% "
                f"unanimity and pairwise $\\kappa$ of {min(ks.values()):.2f}--{max(ks.values()):.2f}"
            )
            esc = lambda s: s.replace("_", "\\_")  # noqa: E731
            dist_parts = ", ".join(f"{esc(k)} {v}" for k, v in sorted(r["majority_distribution"].items(), key=lambda kv: -kv[1]))
            kap_parts = ", ".join(f"{esc(k)} {v:.2f}" for k, v in ks.items())
            out["PANELAPPENDIX"] = (
                "All 225 items received all three annotations. Majority distribution: "
                + dist_parts
                + f"; items with no majority: {len(r['no_majority_items'])}. Unanimity {pct(r['unanimity_rate'],1)}\\%; pairwise Cohen's $\\kappa$: "
                + kap_parts
                + f". Majority both-can-be-true: {r['both_can_be_true_majority']}."
            )

    # --- prospective ---
    p = ROOT / "runs/prospective_evaluation/final_report.json"
    if os.path.exists(p):
        r = json.load(open(p))
        arms = r["arms"]
        if all(arms[a]["n"] >= 875 for a in ("no_edit", "selection", "enrich", "cas")):
            out["TBDENR"] = pct(arms["enrich"]["rate"], 1)
            out["TBDCAS"] = pct(arms["cas"]["rate"], 1)
            tr = r["transitions_vs_no_edit"]
            out["TBDENRT"] = f"{tr['enrich']['rescued (no_edit wrong -> arm correct)']}/{tr['enrich']['broken (no_edit correct -> arm wrong)']}"
            out["TBDCAST"] = f"{tr['cas']['rescued (no_edit wrong -> arm correct)']}/{tr['cas']['broken (no_edit correct -> arm wrong)']}"
            cons = {f"{c['left']}|{c['right']}": c for c in r["declared_contrasts"]}
            usage = r["logged_resource_usage"]["token_usage"].get("total_tokens", 0)
            out["TBDTOK"] = f"{usage/1e6:.1f}M"
            out["_contrasts"] = {k: (v["n10_left_only"], v["n01_right_only"], v["p_exact"]) for k, v in cons.items()}
            out["_arm_rates"] = {a: (arms[a]["correct"], arms[a]["n"], arms[a]["rate"]) for a in arms}
            out["_per_dataset"] = r["per_dataset"]

    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
