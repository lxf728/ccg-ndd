#!/usr/bin/env python3
"""Compare the selector-replay rerun of the open prospective replication
against the shipped run: arm rates, the five paired Holm contrasts, and
verdict-level agreement. Pure recompute; no model calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OLD = ROOT / "results/experiments/prospective_evaluation_qwen_v1"
DEFAULT_NEW = ROOT / "results/experiments/prospective_evaluation_qwen_replay_v1"
OLD = DEFAULT_OLD
NEW = DEFAULT_NEW


def main() -> int:
    global OLD, NEW
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, default=DEFAULT_OLD)
    parser.add_argument("--new", type=Path, default=DEFAULT_NEW)
    args = parser.parse_args()
    OLD, NEW = args.old, args.new
    old = json.loads((OLD / "report.json").read_text())
    new = json.loads((NEW / "report.json").read_text())
    out: dict = {"arms": {}, "paired": [], "verdict_agreement": {}}
    for arm in ("no_edit", "selection", "enrich", "cas"):
        out["arms"][arm] = {
            "old_rate": round(100 * old["arms"][arm]["rate"], 1),
            "new_rate": round(100 * new["arms"][arm]["rate"], 1),
        }
    for o, n in zip(old["paired"], new["paired"]):
        assert (o["left"], o["right"]) == (n["left"], n["right"])
        out["paired"].append({
            "contrast": f'{o["left"]} vs {o["right"]}',
            "old": f'{o["n10"]}:{o["n01"]} pH={o["p_holm"]:.3g}',
            "new": f'{n["n10"]}:{n["n01"]} pH={n["p_holm"]:.3g}',
        })
    same = 0
    diff = 0
    old_rows = {json.loads(l)["case_id"]: json.loads(l) for l in (OLD / "per_case.jsonl").open()}
    for line in (NEW / "per_case.jsonl").open():
        row = json.loads(line)
        orow = old_rows[row["case_id"]]
        for arm in ("no_edit", "selection", "enrich", "cas"):
            a = row["arms"].get(arm, {})
            b = orow["arms"].get(arm, {})
            if a.get("status") == "ok" and b.get("status") == "ok":
                if bool(a.get("correct")) == bool(b.get("correct")):
                    same += 1
                else:
                    diff += 1
    out["verdict_agreement"] = {
        "identical": same, "flipped": diff,
        "pct": round(100 * same / max(1, same + diff), 1),
    }
    out["new_fallback"] = new.get("selector_fallback_full")
    (NEW / "replay_comparison.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
