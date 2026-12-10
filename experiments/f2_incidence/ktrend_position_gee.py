#!/usr/bin/env python3
"""Displayed-position sensitivity for the primary-reader breadth contrast.

Refits the pooled breadth GEE with the displayed position of the first
evidence record (normalized by context length) as an additional covariate.
Breadth and displayed position co-vary by construction, so the adjusted
coefficient bounds rather than separates their contributions.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PER_ROW = ROOT / "results/experiments/flash_ktrend/per_row.jsonl"
OUT = ROOT / "results/experiments/flash_ktrend_position_gee.json"
CAPABLE = ("confusion", "no_failure", "other_failure")


def main() -> int:
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    rows = [json.loads(line) for line in PER_ROW.read_text().splitlines() if line.strip()]
    records = []
    k_values = set()
    for row in rows:
        for name, cell in row["cells"].items():
            if cell.get("final") not in CAPABLE:
                continue
            k = int(cell["K"])
            k_values.add(k)
            positions = cell.get("evidence_positions_displayed") or []
            if not positions:
                continue
            records.append(
                {
                    "case_id": row["case_id"],
                    "dataset": row["dataset"],
                    "confused": int(cell["final"] == "confusion"),
                    "k": k,
                    "first_pos_norm": min(positions) / k,
                    "mean_pos_norm": (sum(positions) / len(positions)) / k,
                }
            )
    frame = pd.DataFrame(records)
    lo, hi = min(k_values), max(k_values)
    frame["logk"] = (np.log(frame["k"]) - math.log(lo)) / (math.log(hi) - math.log(lo))

    def fit(formula):
        model = smf.gee(
            formula,
            groups="case_id",
            data=frame,
            family=sm.families.Binomial(),
            cov_struct=sm.cov_struct.Exchangeable(),
        ).fit()
        ci = model.conf_int().loc["logk"]
        return {
            "formula": formula,
            "n_observations": int(model.nobs),
            "logk_or": float(np.exp(model.params["logk"])),
            "logk_or_ci": [float(np.exp(ci[0])), float(np.exp(ci[1]))],
            "logk_p": float(model.pvalues["logk"]),
            "params": {k: float(v) for k, v in model.params.items()},
            "pvalues": {k: float(v) for k, v in model.pvalues.items()},
        }

    base = fit("confused ~ logk + C(dataset)")
    adjusted = fit("confused ~ logk + first_pos_norm + mean_pos_norm + C(dataset)")
    report = {
        "protocol": "flash-ktrend-position-gee-v1",
        "base": base,
        "adjusted": adjusted,
        "logk_or_adjusted": adjusted["logk_or"],
        "logk_or_ci_adjusted": adjusted["logk_or_ci"],
        "logk_p_adjusted": adjusted["logk_p"],
        "note": (
            "first/mean displayed evidence positions are normalized by K; breadth and "
            "position co-vary by construction, so the adjusted coefficient bounds "
            "rather than separates their contributions."
        ),
    }
    OUT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
