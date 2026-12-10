#!/usr/bin/env python3
"""Audit constructed-suite verdicts with a deterministic year scorer.

Every constructed gold answer is a four-digit year. The deterministic scorer
marks a pass correct when the last four-digit year in the answer is the gold
year, then applies the paper's conjunction rule across the two passes. This
rule allows a short derivation to mention a record year before its final answer.

The evidence-first run provides a protocol-consistent reference for checking
agreement with the LLM judge. The scorer is then applied to stored answers from
the random-order targeting run, where the original judge shows false negatives.

Output: results/paper_stats/constructed_year_rejudge.json
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from scipy.stats import binomtest


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results" / "suite_llm_closed_hard_v3" / "method_comparison" / "per_case.jsonl"
RANDOM_ORDER = ROOT / "results" / "suite_llm_closed_hard_v3" / "ablation_targeting_v3stack" / "per_case.jsonl"
OUT = ROOT / "results" / "paper_stats" / "constructed_year_rejudge.json"
YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def score(row: dict) -> bool:
    gold = str(row["gold"]).strip()
    pass_scores = []
    for answer in row["answers"]:
        years = YEAR.findall(str(answer))
        pass_scores.append(bool(years) and years[-1] == gold)
    return bool(pass_scores) and all(pass_scores)


def agreement(rows: list[dict]) -> dict:
    pairs = [(bool(row["correct"]), score(row)) for row in rows]
    return {
        "n": len(pairs),
        "agreement": round(sum(old == new for old, new in pairs) / len(pairs), 4),
        "llm_correct_year_incorrect": sum(old and not new for old, new in pairs),
        "llm_incorrect_year_correct": sum(not old and new for old, new in pairs),
    }


def by_arm(rows: list[dict]) -> dict:
    output = {}
    for arm in sorted({row["strategy"] for row in rows}):
        output[arm] = {}
        for kind in sorted({row["q_kind"] for row in rows if row["strategy"] == arm}):
            subset = [row for row in rows if row["strategy"] == arm and row["q_kind"] == kind]
            successes = sum(score(row) for row in subset)
            output[arm][kind] = {
                "n": len(subset),
                "correct": successes,
                "rate": round(successes / len(subset), 4),
            }
    return output


def paired(rows: list[dict], first: str, second: str, kind: str = "qT") -> dict:
    maps = {}
    for arm in (first, second):
        maps[arm] = {
            str(row["cluster_id"]): score(row)
            for row in rows
            if row["strategy"] == arm and row["q_kind"] == kind
        }
    common = sorted(set(maps[first]) & set(maps[second]))
    first_only = sum(maps[first][cid] and not maps[second][cid] for cid in common)
    second_only = sum(not maps[first][cid] and maps[second][cid] for cid in common)
    discordant = first_only + second_only
    p_value = binomtest(min(first_only, second_only), discordant, 0.5).pvalue if discordant else 1.0
    return {
        "comparison": f"{first} vs {second}",
        "n": len(common),
        "first_only": first_only,
        "second_only": second_only,
        "p_two_sided": float(p_value),
    }


def main() -> None:
    reference_rows = read_jsonl(REFERENCE)
    random_rows = read_jsonl(RANDOM_ORDER)
    report = {
        "scorer": "both passes have the gold as the last four-digit year",
        "reference_evidence_first_agreement": agreement(reference_rows),
        "random_order_original_judge_agreement": agreement(random_rows),
        "random_order_rates": by_arm(random_rows),
        "random_order_paired_contrasts": [
            paired(random_rows, "enrich_target_only", "enrich_targeted_conf"),
            paired(random_rows, "enrich_indep", "enrich_joint"),
            paired(random_rows, "enrich_joint+selector", "enrich_indep"),
            paired(random_rows, "enrich_indep", "qas_selector"),
            paired(random_rows, "prompt_careful", "no_edit"),
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
