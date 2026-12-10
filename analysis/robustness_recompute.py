#!/usr/bin/env python3
"""Recompute the paper-facing robustness checks without new model calls.

The script reports two analyses:

1. A binomial GEE for confusion growth, with repeated observations clustered
   by query. The slope compares K=50 with K=5 on a log-K scale.
2. Descriptive checks on edges that are confused in at least four of five
   full-context runs and recover in at least four of five confuser-deletion
   runs.

Output: results/paper_stats/robustness_recompute.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.genmod.cov_struct import Exchangeable


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "paper_stats" / "robustness_recompute.json"
KGROWTH = ROOT / "results" / "longterm" / "kgrowth_glite_nano_2run"

DATASETS = {
    "LongMemEval-S": KGROWTH / "longmemeval_perrow.jsonl",
    "LongMemEval-M": KGROWTH / "longmemeval_m_perrow.jsonl",
    "LoCoMo": KGROWTH / "locomo_perrow.jsonl",
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    rate = successes / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return [round(center - radius, 4), round(center + radius, 4)]


def gee_fit(rows: list[dict], fixed_cohort: bool) -> dict:
    ks = sorted({int(row["K"]) for row in rows})
    valid = {"no_failure", "confusion"}
    if fixed_cohort:
        by_query: dict[str, dict[int, dict]] = {}
        for row in rows:
            by_query.setdefault(str(row["qid"]), {})[int(row["K"])] = row
        eligible = {
            qid
            for qid, observations in by_query.items()
            if all(k in observations and observations[k]["final"] in valid for k in ks)
        }
        analysis_rows = [row for row in rows if str(row["qid"]) in eligible]
    else:
        analysis_rows = [row for row in rows if row["final"] in valid]

    frame = pd.DataFrame(
        {
            "qid": [str(row["qid"]) for row in analysis_rows],
            "confusion": [int(row["final"] == "confusion") for row in analysis_rows],
            "log_k": [math.log10(int(row["K"]) / 5) for row in analysis_rows],
        }
    )
    exog = sm.add_constant(frame[["log_k"]], has_constant="add")
    fit = sm.GEE(
        frame["confusion"],
        exog,
        groups=frame["qid"],
        family=sm.families.Binomial(),
        cov_struct=Exchangeable(),
    ).fit()
    beta = float(fit.params["log_k"])
    low, high = map(float, fit.conf_int().loc["log_k"])
    return {
        "n_observations": int(len(frame)),
        "n_queries": int(frame["qid"].nunique()),
        "odds_ratio_K50_vs_K5": round(math.exp(beta), 3),
        "CI95": [round(math.exp(low), 3), round(math.exp(high), 3)],
        "p_two_sided": float(fit.pvalues["log_k"]),
        "working_correlation": "exchangeable",
    }


def key(row: dict) -> tuple[str, str, str]:
    return str(row["dataset"]), str(row["qid"]), str(row["confuser_id"])


def edge_subset() -> dict:
    multi = read_jsonl(ROOT / "results" / "experiments" / "multi_run_edges" / "per_edge.jsonl")
    labels = {key(row): row for row in read_jsonl(
        ROOT / "results" / "longterm" / "non_contradiction_partition_newkg" / "edge_labels.jsonl"
    )}
    similarities = {key(row): row for row in read_jsonl(
        ROOT / "results" / "longterm" / "similarity_diagnostic_newkg" / "edge_scores.jsonl"
    )}
    neutral = {key(row): row for row in read_jsonl(
        ROOT / "results" / "longterm" / "natural_neutral_replacement_newkg" / "neutral_eval.jsonl"
    )}

    rows = [row for row in multi if row.get("full") and row.get("delete_conf")]
    stable = [row for row in rows if sum(bool(x) for x in row["full"]) <= 1]
    high = [row for row in stable if sum(bool(x) for x in row["delete_conf"]) >= 4]

    def describe(subset: list[dict]) -> dict:
        joined = [row for row in subset if key(row) in labels and key(row) in similarities and key(row) in neutral]
        non_contradictory = sum(labels[key(row)]["label"] == "non_contradictory" for row in joined)
        content_attributable = sum(bool(neutral[key(row)]["content_attributable"]) for row in joined)
        result = {
            "n_edges": len(joined),
            "n_queries": len({(row["dataset"], str(row["qid"])) for row in joined}),
            "dataset_counts": {
                dataset: sum(row["dataset"] == dataset for row in joined)
                for dataset in DATASETS
            },
            "non_contradictory": {
                "count": non_contradictory,
                "rate": round(non_contradictory / len(joined), 4),
                "CI95_wilson": wilson(non_contradictory, len(joined)),
            },
            "content_attributable_by_neutral_replacement": {
                "count": content_attributable,
                "rate": round(content_attributable / len(joined), 4),
                "CI95_wilson": wilson(content_attributable, len(joined)),
            },
            "localizer_ranks": {},
        }
        for feature in ["emb_cosine", "lexical_overlap", "same_entity", "time_proximity"]:
            ranks = [int(similarities[key(row)]["confuser_rank"][feature]) for row in joined]
            first = sum(rank == 1 for rank in ranks)
            result["localizer_ranks"][feature] = {
                "recall_at_1": round(first / len(ranks), 4),
                "recall_at_1_CI95_wilson": wilson(first, len(ranks)),
                "median_rank": float(np.median(ranks)),
                "mean_rank": round(float(np.mean(ranks)), 3),
            }
        return result

    sensitivity = {}
    for threshold in (3, 4, 5):
        subset = [
            row
            for row in rows
            if sum(not bool(x) for x in row["full"]) >= threshold
            and sum(bool(x) for x in row["delete_conf"]) >= threshold
        ]
        sensitivity[f"at_least_{threshold}_of_5_in_each_arm"] = describe(subset)

    return {
        "criterion": "full-context correct in at most 1/5 runs and confuser-deletion correct in at least 4/5 runs",
        "all_remeasured_edges": len(rows),
        "stable_confused_edges": describe(stable),
        "high_confidence_edges": describe(high),
        "threshold_sensitivity": sensitivity,
    }


def main() -> None:
    report = {
        "gee_K_growth": {},
        "edge_subsets": edge_subset(),
    }
    for name, path in DATASETS.items():
        rows = read_jsonl(path)
        report["gee_K_growth"][name] = {
            "primary_capability_ok": gee_fit(rows, fixed_cohort=False),
            "fixed_capability_ok_cohort": gee_fit(rows, fixed_cohort=True),
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
