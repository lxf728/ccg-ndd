#!/usr/bin/env python3
"""Derive the calibrated screen-and-veto operating point for one reader.

Inputs are frozen artifacts only (no model calls):
  --per-edge             per-edge 10-run outcomes (full / delete_conf /
                         delete_random lists of booleans), e.g. the legacy
                         results/experiments/edge_calibration_10run/per_edge_10run.jsonl
                         or a run_screen_chain.py output.
  --preservation-per-case  per_case.jsonl of a preservation-probe run keyed by
                         confuser_id with two-pass arms including "deletion",
                         "enrich", and "no_edit".

The frozen rule: SCREEN selects records with >=4/5 full-context failures AND
>=4/5 diagnosed-deletion recoveries on the first five runs; the fresh second
five runs validate the same rule (split-half precision).  The VETO joins the
screened records to the frozen 180-case preservation cohort: delete only when
the record's preservation probe survives its deletion; otherwise enrich.

When the screen per-edge file and the preservation per-case file come from the
same reader, the emitted operating point is single-reader end to end.

Usage (legacy reproduction, cross-stack):
  python3 experiments/f3_removal/derive_calibrated_screen.py \
    --per-edge results/experiments/edge_calibration_10run/per_edge_10run.jsonl \
    --preservation-per-case results/experiments/natural_preservation_selection_cas_gemini25flash_v1/per_case.jsonl \
    --screen-reader gemini-2.5-flash-lite --veto-reader gemini-2.5-flash \
    --out results/experiments/calibrated_screen/report_derived.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core

PER_PAIR = ROOT / "results/longterm/natural_preservation_probe/per_pair.jsonl"


def wilson_interval(k: int, n: int) -> list[float]:
    z = 1.959963984540054
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-edge", type=Path, required=True)
    parser.add_argument("--preservation-per-case", type=Path, required=True)
    parser.add_argument("--screen-reader", required=True)
    parser.add_argument("--veto-reader", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    edges = core.read_jsonl(args.per_edge)
    complete = [row for row in edges if all(len(row.get(arm) or []) == 10 for arm in ("full", "delete_conf", "delete_random"))]
    first = {row["key"]: (sum(row["full"][:5]) <= 1 and sum(row["delete_conf"][:5]) >= 4) for row in complete}
    second = {row["key"]: (sum(row["full"][5:]) <= 1 and sum(row["delete_conf"][5:]) >= 4) for row in complete}
    ten = [row for row in complete if sum(row["full"]) <= 2 and sum(row["delete_conf"]) >= 8]
    selected = [row for row in complete if first[row["key"]]]
    unselected = [row for row in complete if not first[row["key"]]]
    selected_replicating = [row for row in selected if second[row["key"]]]
    false_alarm = [row for row in unselected if second[row["key"]]]
    ten_keys = {row["key"] for row in ten}
    selected_in_ten = [row for row in selected if row["key"] in ten_keys]

    per_case = core.read_jsonl(args.preservation_per_case)
    by_confuser = {str(row["confuser_id"]): row for row in per_case}
    pair_ids = {str(json.loads(line)["confuser"]) for line in PER_PAIR.read_text(encoding="utf-8").splitlines() if line.strip()}

    def arm_correct(row: dict[str, Any], arm: str) -> bool | None:
        value = row.get("arms", {}).get(arm, {})
        if value.get("status") != "ok":
            return None
        return bool(value.get("correct"))

    selected_ids = [str(row["confuser_id"]) for row in selected]
    with_pair_row = [cid for cid in selected_ids if cid in pair_ids]
    evaluable = [cid for cid in selected_ids if cid in by_confuser]
    veto_known = [cid for cid in evaluable if arm_correct(by_confuser[cid], "deletion") is not None]
    delete_allowed = [cid for cid in veto_known if arm_correct(by_confuser[cid], "deletion")]
    vetoed = [cid for cid in veto_known if not arm_correct(by_confuser[cid], "deletion")]
    enrich_known = [cid for cid in vetoed if arm_correct(by_confuser[cid], "enrich") is not None]
    enrich_preserves = [cid for cid in enrich_known if arm_correct(by_confuser[cid], "enrich")]

    by_key_selected = {str(row["confuser_id"]): row for row in selected}
    held_out_selected = (
        float(np.mean([sum(row["delete_conf"][5:]) / 5 for row in selected])) if selected else None
    )
    held_out_delete_allowed = (
        float(np.mean([sum(by_key_selected[cid]["delete_conf"][5:]) / 5 for cid in delete_allowed]))
        if delete_allowed
        else None
    )

    report = {
        "protocol": "calibrated-screen-v2 (scripted derivation from frozen per-edge runs + preservation probes)",
        "screen_rule": ">=4/5 full-context failures AND >=4/5 diagnosed-deletion recoveries in five paired runs",
        "action_rule": "delete only when the record's preservation probe survives its deletion; otherwise enrich",
        "screen_reader": args.screen_reader,
        "veto_reader": args.veto_reader,
        "single_reader_pipeline": args.screen_reader == args.veto_reader,
        "inputs": {
            "per_edge": str(args.per_edge),
            "per_edge_sha256": core.sha256_text(args.per_edge.read_text(encoding="utf-8")),
            "preservation_per_case": str(args.preservation_per_case),
            "preservation_per_case_sha256": core.sha256_text(args.preservation_per_case.read_text(encoding="utf-8")),
        },
        "n_records": len(complete),
        "selected": len(selected),
        "selection_rate": len(selected) / len(complete) if complete else None,
        "replication_precision_second_five": {
            "k": len(selected_replicating),
            "n": len(selected),
            "rate": len(selected_replicating) / len(selected) if selected else None,
            "wilson95": wilson_interval(len(selected_replicating), len(selected)) if selected else None,
        },
        "recall_vs_ten_run_criterion": {
            "ten_run_positives": len(ten),
            "selected_among_them": len(selected_in_ten),
            "recall": len(selected_in_ten) / len(ten) if ten else None,
            "wilson95": wilson_interval(len(selected_in_ten), len(ten)) if ten else None,
        },
        "false_alarm_rate_unselected_replicating": {"k": len(false_alarm), "n": len(unselected)},
        "preservation_veto": {
            "selected_with_probe_row": len(with_pair_row),
            "probe_intact_evaluable": len(evaluable),
            "veto_arm_known": len(veto_known),
            "delete_allowed": len(delete_allowed),
            "vetoed_to_enrich": len(vetoed),
            "veto_rate_among_evaluable": len(vetoed) / len(veto_known) if veto_known else None,
            "enrich_preserves_probe_among_vetoed": {"k": len(enrich_preserves), "n": len(enrich_known)},
        },
        "held_out_recovery_if_deleted": {
            "selected_mean_second5": held_out_selected,
            "delete_allowed_mean_second5": held_out_delete_allowed,
        },
        "caveats": [
            "Conditional on the audited (reader, context, question); not a store-wide policy.",
            "Preservation probes measure conditional risk when the record is needed, not future-traffic frequency.",
            "The screen costs 10 paired reader/judge calls per candidate record (5 discovery + 5 confirmation).",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    core.atomic_write_json(args.out, report)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
