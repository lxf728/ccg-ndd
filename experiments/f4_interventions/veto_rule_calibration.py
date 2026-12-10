#!/usr/bin/env python3
"""Powered split-pass calibration of the preservation VETO rule.

The screen-and-veto operating point tests the veto only on screened records,
and screened yield off the diagnosing stack is tiny (1 evaluable probe on the
open-weight chain).  This script therefore tests the veto RULE itself at the
full probe-cohort scale, from frozen per-case files only (no model calls):

  decision pass:    a record is DELETE-LICENSED iff its preservation probe is
                    answered correctly after deleting the record in pass 1;
                    otherwise it is VETOED to enrichment.
  validation pass:  the held-out pass 2 scores the licensed action
                    (deletion pass 2 for licensed rows, enrichment pass 2 for
                    vetoed rows) against the counterfactual policies
                    always-delete and always-enrich.

Both passes are independent calls (hosted: two uncached calls; open-weight:
two seeded sampled decodes), so pass 2 is a held-out outcome for a decision
made on pass 1.  The reverse direction (decide on pass 2, validate on pass 1)
is reported as a sensitivity.

Rows enter the calibration only if the no-edit, deletion, and enrichment arms
all completed two passes and the probe is answerable with the record intact
(both no-edit passes correct) for the evaluated reader.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    z = 1.959963984540054
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def exact_binom_two_sided(k: int, n: int) -> float:
    """Two-sided exact binomial test against p=0.5 (min(1, 2*tail))."""
    if n == 0:
        return 1.0
    from math import comb
    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def pass_correct(arm: dict[str, Any], idx: int) -> bool | None:
    passes = arm.get("passes") or []
    if len(passes) <= idx:
        return None
    p = passes[idx]
    if p.get("status") not in (None, "ok"):
        return None
    return bool(p.get("correct"))


def direction(rows: list[dict[str, Any]], decide: int, validate: int) -> dict[str, Any]:
    licensed, vetoed = [], []
    for r in rows:
        dec = pass_correct(r["arms"]["deletion"], decide)
        (licensed if dec else vetoed).append(r)

    def val(r: dict[str, Any], arm: str) -> bool:
        return bool(pass_correct(r["arms"][arm], validate))

    policy = [val(r, "deletion") for r in licensed] + [val(r, "enrich") for r in vetoed]
    always_delete = [val(r, "deletion") for r in licensed + vetoed]
    always_enrich = [val(r, "enrich") for r in licensed + vetoed]

    # Paired policy-vs-always-delete: policies differ only on vetoed rows.
    n10 = sum(1 for r in vetoed if val(r, "enrich") and not val(r, "deletion"))
    n01 = sum(1 for r in vetoed if val(r, "deletion") and not val(r, "enrich"))

    n = len(rows)
    k_pol, k_del, k_enr = sum(policy), sum(always_delete), sum(always_enrich)
    cal_lic = [val(r, "deletion") for r in licensed]
    cal_vet = [val(r, "deletion") for r in vetoed]
    return {
        "decide_pass": decide + 1,
        "validate_pass": validate + 1,
        "n": n,
        "licensed": len(licensed),
        "vetoed": len(vetoed),
        "veto_rate": len(vetoed) / n if n else None,
        "policy_preserved": {"k": k_pol, "n": n, "rate": k_pol / n, "wilson_95": wilson(k_pol, n)},
        "always_delete_preserved": {"k": k_del, "n": n, "rate": k_del / n, "wilson_95": wilson(k_del, n)},
        "always_enrich_preserved": {"k": k_enr, "n": n, "rate": k_enr / n, "wilson_95": wilson(k_enr, n)},
        "policy_vs_always_delete": {
            "n10_policy_only": n10,
            "n01_delete_only": n01,
            "p_exact": exact_binom_two_sided(min(n10, n01), n10 + n01),
        },
        "veto_calibration": {
            "heldout_deletion_survival_given_licensed": {
                "k": sum(cal_lic), "n": len(cal_lic),
                "rate": (sum(cal_lic) / len(cal_lic)) if cal_lic else None,
                "wilson_95": wilson(sum(cal_lic), len(cal_lic)) if cal_lic else None,
            },
            "heldout_deletion_survival_given_vetoed": {
                "k": sum(cal_vet), "n": len(cal_vet),
                "rate": (sum(cal_vet) / len(cal_vet)) if cal_vet else None,
                "wilson_95": wilson(sum(cal_vet), len(cal_vet)) if cal_vet else None,
            },
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-case", type=Path, required=True)
    ap.add_argument("--reader", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    raw = [json.loads(line) for line in args.per_case.read_text(encoding="utf-8").splitlines() if line.strip()]
    complete, incomplete, unusable = [], 0, 0
    for r in raw:
        arms = r.get("arms", {})
        if not all(
            arms.get(a, {}).get("status") == "ok"
            and pass_correct(arms[a], 0) is not None
            and pass_correct(arms[a], 1) is not None
            for a in ("no_edit", "deletion", "enrich")
        ):
            incomplete += 1
            continue
        if not (pass_correct(arms["no_edit"], 0) and pass_correct(arms["no_edit"], 1)):
            unusable += 1
            continue
        complete.append(r)

    report = {
        "protocol": "veto-rule-calibration-v1 (split-pass, frozen per-case files only)",
        "reader": args.reader,
        "decision_rule": "delete only when the probe survives deletion in the decision pass; otherwise enrich",
        "input": str(args.per_case),
        "n_rows": len(raw),
        "n_incomplete_arms": incomplete,
        "n_no_edit_failed": unusable,
        "n_eligible": len(complete),
        "primary": direction(complete, 0, 1),
        "reverse_sensitivity": direction(complete, 1, 0),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pr = report["primary"]
    print(f"[{args.reader}] eligible {pr['n']}: policy {pr['policy_preserved']['rate']:.3f} "
          f"vs always-delete {pr['always_delete_preserved']['rate']:.3f} "
          f"(discordant {pr['policy_vs_always_delete']['n10_policy_only']}:"
          f"{pr['policy_vs_always_delete']['n01_delete_only']}, "
          f"p={pr['policy_vs_always_delete']['p_exact']:.2e}); "
          f"licensed {pr['licensed']} / vetoed {pr['vetoed']}")
    cal = pr["veto_calibration"]
    print(f"  held-out deletion survival: licensed {cal['heldout_deletion_survival_given_licensed']['rate']:.3f} "
          f"vs vetoed {cal['heldout_deletion_survival_given_vetoed']['rate']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
