#!/usr/bin/env python3
"""Power / minimum-detectable-effect analysis for the prospective null.

For each paired McNemar contrast in the given prospective reports, compute
(conditional on the observed discordant count n_D = n10 + n01):

  * the exact two-sided McNemar p-value (sanity check against the report);
  * the 95% CI on the accuracy difference in percentage points, obtained by
    a Wilson interval on the discordant split pi = n10 / n_D mapped through
    delta = p_D * (2*pi - 1), where p_D = n_D / n;
  * the minimum detectable effect (MDE) at 80% power and two-sided
    alpha = .05: the smallest |delta| such that the exact conditional
    binomial test on n_D discordants rejects with probability >= .8.

The MDE statement quantifies what "no significant improvement" does and does
not rule out.  No model calls; inputs are frozen report.json files.
"""

from __future__ import annotations

import argparse
import json
import math
from math import comb
from pathlib import Path


def wilson(k: int, n: int) -> tuple[float, float]:
    z = 1.959963984540054
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def exact_two_sided_p(k: int, n: int) -> float:
    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def rejection_threshold(n_d: int, alpha: float = 0.05) -> int:
    """Smallest c with P(K >= c | pi=.5) <= alpha/2."""
    tail = 0.0
    for c in range(n_d, -1, -1):
        tail += comb(n_d, c) / 2 ** n_d
        if tail > alpha / 2:
            return c + 1
    return n_d + 1


def power(pi: float, n_d: int, c: int) -> float:
    hi = sum(comb(n_d, i) * pi ** i * (1 - pi) ** (n_d - i) for i in range(c, n_d + 1))
    lo = sum(comb(n_d, i) * pi ** i * (1 - pi) ** (n_d - i) for i in range(0, n_d - c + 1))
    return hi + lo


def mde(n_pairs: int, n_d: int, target: float = 0.8) -> float:
    """Smallest accuracy difference (points) detectable with `target` power."""
    c = rejection_threshold(n_d)
    lo_pi, hi_pi = 0.5, 1.0
    for _ in range(60):
        mid = (lo_pi + hi_pi) / 2
        if power(mid, n_d, c) >= target:
            hi_pi = mid
        else:
            lo_pi = mid
    p_d = n_d / n_pairs
    return p_d * (2 * hi_pi - 1) * 100


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", action="append", required=True,
                    help="label=path/to/report.json (repeatable)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    out: dict[str, list[dict]] = {}
    for spec in args.report:
        label, _, path = spec.partition("=")
        rep = json.load(open(path))
        rows = []
        for pc in rep.get("paired", []):
            n10, n01, n = pc["n10"], pc["n01"], pc["n"]
            n_d = n10 + n01
            if n_d == 0:
                continue
            pi_lo, pi_hi = wilson(n10, n_d)
            p_d = n_d / n
            rows.append({
                "contrast": f"{pc['left']} vs {pc['right']}",
                "n_pairs": n,
                "n10": n10,
                "n01": n01,
                "observed_delta_points": (n10 - n01) / n * 100,
                "delta_ci95_points": [p_d * (2 * pi_lo - 1) * 100, p_d * (2 * pi_hi - 1) * 100],
                "p_exact_recomputed": exact_two_sided_p(min(n10, n01), n_d),
                "mde_80pct_power_points": mde(n, n_d),
            })
        out[label] = rows
        for r in rows:
            print(f"[{label}] {r['contrast']}: delta {r['observed_delta_points']:+.2f} "
                  f"CI [{r['delta_ci95_points'][0]:+.2f}, {r['delta_ci95_points'][1]:+.2f}] "
                  f"MDE(80%) {r['mde_80pct_power_points']:.2f} pts")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
