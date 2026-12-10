#!/usr/bin/env python3
"""Quantify how often a *dependent preservation probe* exists for a store record.

The split-pass veto (main paper F4) is actionable only where a held-out
question answerable from the record under deletion exists.  Two sources:

(1) NATURAL availability: another benchmark question that lists the record as
    evidence.  Computed store-wide per corpus by inverting evidence_map.json
    over the full store (store.jsonl), i.e. the fraction of store records that
    are mapped evidence for >=1 (and >=2) benchmark questions.

(2) GENERATED availability: where no dependent question exists, a probe can be
    generated from the record alone.  The natural preservation-probe pipeline
    measured this coverage on the audit cohort: 216 generated, 204 (94.4%)
    validated two-pass by the audit reader against the record alone, 180 also
    correct in the diagnosis context.  Those constants are recorded here with
    their provenance (results of the frozen natural-preservation-probes run)
    so the paper macro derives from one file.

Deterministic; no model calls.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "results/experiments/probe_availability.json"
PROCESSED = {
    "LongMemEval-S": ROOT / "data/longmemeval/processed",
    "LongMemEval-M": ROOT / "data/longmemeval_m/processed",
    "LoCoMo": ROOT / "data/locomo/processed",
}

# Frozen constants from the natural preservation-probe pipeline (appendix
# section "Natural Preservation Probes"): generation coverage on the 216
# single-source natural confusers.
GENERATED = {"attempted": 216, "validated_two_pass": 204, "valid_in_diagnosis_context": 180}


def count_store_records(processed: Path) -> int:
    n = 0
    with (processed / "store.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                n += 1
    return n


def main() -> int:
    per_dataset = {}
    for name, processed in PROCESSED.items():
        evidence_map = json.loads((processed / "evidence_map.json").read_text(encoding="utf-8"))
        counts: Counter = Counter()
        for _qid, records in evidence_map.items():
            for record in set(str(r) for r in records):
                counts[record] += 1
        n_store = count_store_records(processed)
        ge1 = sum(1 for c in counts.values() if c >= 1)
        ge2 = sum(1 for c in counts.values() if c >= 2)
        per_dataset[name] = {
            "store_records": n_store,
            "records_evidence_for_ge1_question": ge1,
            "records_evidence_for_ge2_questions": ge2,
            "share_ge1": ge1 / n_store,
            "share_ge2": ge2 / n_store,
            "n_questions_mapped": len(evidence_map),
        }

    report = {
        "protocol": "probe-availability-v1 (deterministic; evidence_map.json inverted over the full store)",
        "definition": (
            "natural probe available for record r = at least one benchmark question lists r as mapped "
            "evidence; a record under exogenous deletion additionally needs a question OTHER than the "
            "one triggering the deletion, so share_ge2 lower-bounds availability in that case and "
            "share_ge1 upper-bounds it"
        ),
        "per_dataset": per_dataset,
        "generated_probe_coverage": {
            **GENERATED,
            "validated_share": GENERATED["validated_two_pass"] / GENERATED["attempted"],
            "provenance": "natural preservation probes (frozen run; appendix 'Natural Preservation Probes')",
        },
        "note": (
            "Benchmark question sets sample future traffic sparsely, so natural availability is a lower "
            "bound on deployment-time dependent questions; generated probes cover the remainder at the "
            "measured validation rate."
        ),
    }
    OUT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
