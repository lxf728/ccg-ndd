"""Aggregate broad-mechanism per-trap probes into per-family statistics."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

FAMS = ["year_baseline", "name", "location", "phrase", "multihop", "zh"]


def main() -> None:
    src = ROOT / "runs/broad_mechanism/per_trap.jsonl"
    if not src.exists():
        src = ROOT / "results/experiments/broad_mechanism/per_trap.jsonl"
    rows = [json.loads(l) for l in open(src)]
    seen = {}
    for r in rows:  # keep last occurrence per cluster
        seen[r["cluster_id"]] = r
    by = defaultdict(list)
    for r in seen.values():
        by[r["family"]].append(r)
        if r["family"] != "year_baseline":
            wave = "v2" if r["cluster_id"].startswith("broad2_") else "v1"
            by[f"{r['family']}_{wave}"].append(r)
    report = {}
    for fam in FAMS + [f"{f}_{w}" for f in FAMS[1:] for w in ("v1", "v2")]:
        rs = by.get(fam, [])
        if not rs:
            continue
        cap = [r for r in rs if r.get("iso_correct")]
        conf = [r for r in cap if r.get("full_correct") is False]
        subst = [r for r in conf if r.get("substituted_confuser") is not None]
        mech = [r for r in conf if "decision_share" in r]
        forced = [r for r in mech if r.get("forced_decision_recovers") is not None]
        rec = {
            "n_generated": len(rs),
            "capability_ok": len(cap),
            "confused": len(conf),
            "confusion_rate": round(len(conf) / len(cap), 4) if cap else None,
            "substitution": {"k": len(subst), "n": len(conf), "rate": round(len(subst) / len(conf), 4) if conf else None},
            "decision_share_mean": round(sum(r["decision_share"] for r in mech) / len(mech), 4) if mech else None,
            "decision_argmax_rate": round(sum(r["decision_is_argmax"] for r in mech) / len(mech), 4) if mech else None,
            "gold_len_tokens_mean": round(sum(r["gold_len_tokens"] for r in mech) / len(mech), 2) if mech else None,
            "forced_recovery": {
                "k": sum(1 for r in forced if r["forced_decision_recovers"]),
                "n": len(forced),
                "rate": round(sum(1 for r in forced if r["forced_decision_recovers"]) / len(forced), 4) if forced else None,
            },
            "two_horse_mass_mean": round(
                sum(r["p_gold_tok"] + r["p_wrong_tok"] for r in mech) / len(mech), 4
            ) if mech else None,
        }
        report[fam] = rec
    with open(ROOT / "runs/broad_mechanism/report.json", "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
