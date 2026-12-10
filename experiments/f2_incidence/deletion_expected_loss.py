#!/usr/bin/env python3
"""Convert the conditional deletion trap into benchmark-anchored expected loss.

For every record targeted by a diagnosed singleton deletion (225 ten-run
audit entries), count how many *other* benchmark questions list that record
among their evidence in the same dataset's full question set (all splits).
Combined with the preservation extension's conditional breakage rate, this
bounds the expected number of collateral benchmark questions per deletion.
No model calls; pure recomputation from released artifacts.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EDGES = ROOT / "results/experiments/edge_calibration_10run/per_edge_10run.jsonl"
OUT = ROOT / "results/experiments/deletion_expected_loss.json"
PROCESSED = {
    "LongMemEval-S": ROOT / "data/longmemeval/processed",
    "LongMemEval-M": ROOT / "data/longmemeval_m/processed",
    "LoCoMo": ROOT / "data/locomo/processed",
}


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    edges = read_jsonl(EDGES)
    if len(edges) != 225:
        raise RuntimeError(f"expected 225 edges, got {len(edges)}")

    evidence_maps = {}
    n_questions = {}
    for name, processed in PROCESSED.items():
        evidence_maps[name] = json.loads((processed / "evidence_map.json").read_text(encoding="utf-8"))
        n_questions[name] = len(evidence_maps[name])

    # invert: record -> set of question ids that need it
    inverted = {name: {} for name in PROCESSED}
    for name, mapping in evidence_maps.items():
        for qid, records in mapping.items():
            for record in records:
                inverted[name].setdefault(str(record), set()).add(str(qid))

    def screen_first5(edge) -> bool:
        # full[i] is a correctness indicator: at most one correct full-context
        # run (>=4/5 failures) and at least four diagnosed-deletion recoveries.
        return sum(edge["full"][:5]) <= 1 and sum(edge["delete_conf"][:5]) >= 4

    def reuse(edge) -> int:
        users = inverted[edge["dataset"]].get(str(edge["confuser_id"]), set())
        return len(users - {str(edge["qid"])})

    def summarize(subset, label):
        counts = [reuse(edge) for edge in subset]
        histogram = Counter(counts)
        return {
            "label": label,
            "n_records": len(subset),
            "reused_by_at_least_one_other_question": sum(count > 0 for count in counts),
            "reuse_share": (sum(count > 0 for count in counts) / len(subset)) if subset else None,
            "reuse_histogram": {str(k): v for k, v in sorted(histogram.items())},
            "mean_other_questions_per_record": (sum(counts) / len(subset)) if subset else None,
            "max_other_questions": max(counts) if counts else None,
        }

    selected = [edge for edge in edges if screen_first5(edge)]
    report = {
        "protocol": "deletion-expected-loss-v1 (deterministic; evidence_map.json over full per-dataset question sets)",
        "question_set_sizes": n_questions,
        "all_225_audit_entries": summarize(edges, "all diagnosed singleton removals"),
        "screen_selected_44": summarize(selected, ">=4/5 + >=4/5 first-five screen"),
        "per_dataset": {
            name: summarize([edge for edge in edges if edge["dataset"] == name], name)
            for name in PROCESSED
        },
        "note": (
            "Reuse counts are lower bounds on future need: benchmark question sets are a "
            "finite sample of the queries a store must keep serving. The preservation "
            "extension estimates the conditional damage when a deleted record is needed "
            "(deletion preserves 26.7% of probes); expected benchmark loss per deletion = "
            "reuse count x (1 - 0.267) under that conditional estimate."
        ),
    }
    OUT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
