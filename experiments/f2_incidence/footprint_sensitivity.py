#!/usr/bin/env python3
"""Sensitivity analysis for the deployment-footprint composite. No model calls.

The footprint composes three measured factors:
    P(stable confusion at K=50 | capability-ok)      [primary-chain cells]
  x P(content-driven | confused)                     [pooled 4-family share]
  x P(diagnosed record reused)                       [LoCoMo evidence join]

This script reports the LoCoMo footprint over a grid of alternative
content-driven-share and reuse assumptions (the two factors measured with the
least data), holding the measured confusion-rate posterior fixed (Jeffreys MC),
plus the structural ceiling (share = reuse = 1, i.e. the composite cannot
exceed the stable-confusion rate itself) and the tipping point at which the
"small footprint" (<5% of capability-ok queries) conclusion would change.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results/experiments/footprint_uncertainty.json"
OUT = ROOT / "results/experiments/footprint_sensitivity.json"
SEED = 20260716
N_DRAWS = 200_000
SMALL_THRESHOLD_PCT = 5.0


def main() -> int:
    src = json.loads(SRC.read_text(encoding="utf-8"))
    rate = src["factors"]["stable_confusion_rate_K50_primary_chain"]["locomo"]
    share = src["factors"]["content_driven_share_enlarged_pooled876"]
    reuse = src["factors"]["benchmark_reuse_locomo"] if "benchmark_reuse_locomo" in src["factors"] else None
    if reuse is None:
        # factor key as written by footprint_uncertainty.py
        for key, value in src["factors"].items():
            if "reuse" in key:
                reuse = value
                break
    measured_share = share["share"]
    measured_reuse = reuse["share"] if isinstance(reuse, dict) and "share" in reuse else 47 / 91

    rng = np.random.default_rng(SEED)
    rate_draws = rng.beta(rate["k"] + 0.5, rate["n"] - rate["k"] + 0.5, size=N_DRAWS)

    share_grid = {
        "panel239 (28.6%)": 0.286,
        "pooled876 LoCoMo-only (27.0%)": 10 / 37,
        "pooled876 (34.7%, used)": measured_share,
        "pooled876 upper Wilson (48.7%)": share["wilson95"][1],
        "worst case (100%)": 1.0,
    }
    reuse_grid = {
        "half measured (25.8%)": measured_reuse / 2,
        "measured benchmark join (51.6%, used)": measured_reuse,
        "1.5x measured (77.5%)": min(1.0, measured_reuse * 1.5),
        "worst case (100%)": 1.0,
    }

    def cell(s: float, r: float):
        draws = rate_draws * s * r
        return {
            "median_pct": float(np.median(draws) * 100),
            "ci95_pct": [float(np.quantile(draws, 0.025) * 100), float(np.quantile(draws, 0.975) * 100)],
            "point_pct": rate["rate"] * s * r * 100,
        }

    grid = {}
    for s_label, s in share_grid.items():
        for r_label, r in reuse_grid.items():
            grid[f"{s_label} x {r_label}"] = cell(s, r)

    ceiling = cell(1.0, 1.0)
    # tipping point: smallest share*reuse product that pushes the upper 95%
    # bound of the composite above the small-footprint threshold
    hi_rate = float(np.quantile(rate_draws, 0.975))
    tipping_product = SMALL_THRESHOLD_PCT / 100 / hi_rate
    report = {
        "protocol": "footprint-sensitivity-v1 (grid over share and reuse; Jeffreys MC on the rate)",
        "seed": SEED,
        "inputs": {
            "rate_locomo": rate,
            "content_share_measured": measured_share,
            "reuse_measured": measured_reuse,
        },
        "grid_locomo_pct": grid,
        "structural_ceiling_share1_reuse1": ceiling,
        "small_footprint_threshold_pct": SMALL_THRESHOLD_PCT,
        "tipping_point": {
            "rate_upper95": hi_rate,
            "required_share_x_reuse_product": tipping_product,
            "measured_product": measured_share * measured_reuse,
            "note": (
                f"the composite's upper 95% bound reaches {SMALL_THRESHOLD_PCT}% only if "
                f"share x reuse >= {tipping_product:.2f}; the measured product is "
                f"{measured_share * measured_reuse:.2f}, and even share = reuse = 1 caps the "
                f"footprint at the stable-confusion rate itself "
                f"({ceiling['median_pct']:.1f}% [{ceiling['ci95_pct'][0]:.1f}, {ceiling['ci95_pct'][1]:.1f}])"
            ),
        },
    }
    OUT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("structural_ceiling_share1_reuse1", "tipping_point")}, indent=1))
    for k, v in grid.items():
        print(f"{k:70s} {v['median_pct']:.2f}% [{v['ci95_pct'][0]:.2f}, {v['ci95_pct'][1]:.2f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
