#!/usr/bin/env python3
"""Bootstrap CI on the veto-policy minus always-delete preservation gap.

veto_rule_calibration.py reports both rates with Wilson intervals and the
exact discordant-pair test; the review's M2 table additionally needs a 95%
interval on the PAIRED DIFFERENCE itself.  This utility recomputes the
split-pass primary direction (decide on pass 1, validate on pass 2) from the
frozen per-case files and bootstraps rows (10k resamples, fixed seed).

Usage: python3 experiments/f4_interventions/veto_gap_ci.py  (writes veto_gap_ci.json)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.f4_interventions.veto_rule_calibration import pass_correct

SOURCES = {
    "gemini-2.5-flash": "results/experiments/natural_preservation_selection_cas_gemini25flash_v1/per_case.jsonl",
    "qwen3-8b": "results/experiments/preservation_probes_qwen_v1/per_case.jsonl",
    "llama-3.1-8b": "results/experiments/preservation_probes_llama_v1/per_case.jsonl",
    "ministral-8b": "results/experiments/preservation_probes_ministral_v1/per_case.jsonl",
    "gpt-4o-mini": "results/experiments/natural_preservation_gpt4omini_v1/per_case.jsonl",
}
SEED = 20260716
N_BOOT = 10_000


def eligible_rows(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        arms = r.get("arms", {})
        if not all(
            arms.get(a, {}).get("status") == "ok"
            and pass_correct(arms[a], 0) is not None
            and pass_correct(arms[a], 1) is not None
            for a in ("no_edit", "deletion", "enrich")
        ):
            continue
        if not (pass_correct(arms["no_edit"], 0) and pass_correct(arms["no_edit"], 1)):
            continue
        rows.append(r)
    return rows


def main() -> int:
    rng = np.random.default_rng(SEED)
    out = {}
    for reader, rel in SOURCES.items():
        path = ROOT / rel
        if not path.exists():
            print(f"skip {reader}: {rel} missing")
            continue
        rows = eligible_rows(path)
        pol = np.array([
            bool(pass_correct(r["arms"]["deletion"], 1)) if pass_correct(r["arms"]["deletion"], 0)
            else bool(pass_correct(r["arms"]["enrich"], 1))
            for r in rows
        ])
        dele = np.array([bool(pass_correct(r["arms"]["deletion"], 1)) for r in rows])
        n = len(rows)
        diffs = []
        idx_all = np.arange(n)
        for _ in range(N_BOOT):
            idx = rng.choice(idx_all, size=n, replace=True)
            diffs.append(pol[idx].mean() - dele[idx].mean())
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        out[reader] = {
            "n_eligible": n,
            "policy_rate": float(pol.mean()),
            "always_delete_rate": float(dele.mean()),
            "gap_points": float(100 * (pol.mean() - dele.mean())),
            "gap_bootstrap95_points": [float(100 * lo), float(100 * hi)],
        }
        print(reader, out[reader])
    (ROOT / "results/experiments/veto_gap_ci.json").write_text(
        json.dumps({"protocol": "veto-gap-bootstrap-v1", "seed": SEED,
                    "n_boot": N_BOOT, "per_reader": out}, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
