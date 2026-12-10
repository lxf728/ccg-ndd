#!/usr/bin/env python3
"""Summarize persisted API calls and token usage for the new runs."""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/experiments/resource_usage_report.json"
EXHAUSTED_RE = re.compile(r"failed after (\d+) attempts")


def walk(value: Any) -> Iterable[dict[str, Any]]:
    if isinstance(value, dict):
        if "called_at_utc" in value and "model" in value:
            yield value
        for child in value.values():
            yield from walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk(child)


def summarize_tree(path: Path) -> dict[str, Any]:
    calls = []
    for file_path in path.glob("*.json"):
        try:
            value = json.loads(file_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        calls.extend(walk(value))
    usage = Counter()
    models = Counter()
    served = Counter()
    attempts = 0
    errors = 0
    timestamps = []
    for call in calls:
        models[str(call.get("model"))] += 1
        served[str(call.get("served_model"))] += 1
        attempts += int(call.get("network_attempts") or 1)
        errors += len(call.get("network_errors") or [])
        for key, value in (call.get("usage") or {}).items():
            if isinstance(value, (int, float)):
                usage[key] += value
        if call.get("called_at_utc"):
            timestamps.append(datetime.fromisoformat(str(call["called_at_utc"])))
    return {
        "state_files": len(list(path.glob("*.json"))),
        "persisted_api_calls": len(calls),
        "model_calls": dict(models),
        "served_model_calls": dict(served),
        "usage": dict(usage),
        "network_attempts": attempts,
        "recorded_network_errors": errors,
        "first_call_utc": min(timestamps).isoformat() if timestamps else None,
        "last_call_utc": max(timestamps).isoformat() if timestamps else None,
        "call_window_seconds": (max(timestamps) - min(timestamps)).total_seconds() if timestamps else None,
    }


def summarize_exhausted_operations(path: Path) -> dict[str, int]:
    """Count failed operations whose individual attempts are not call records."""
    operations = 0
    attempts = 0

    def visit(value: Any) -> None:
        nonlocal operations, attempts
        if isinstance(value, dict):
            error = value.get("error")
            if value.get("status") == "error" and isinstance(error, str):
                match = EXHAUSTED_RE.search(error)
                if match:
                    operations += 1
                    attempts += int(match.group(1))
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for file_path in path.glob("*.json"):
        try:
            visit(json.loads(file_path.read_text(encoding="utf-8")))
        except Exception:
            continue
    return {
        "exhausted_reader_operations": operations,
        "unpersisted_failed_network_attempts": attempts,
    }


def main() -> int:
    prospective_flash = summarize_tree(
        ROOT / "results/experiments/prospective_evaluation_gemini25flash_v1/state/cases"
    )
    prospective_report_path = (
        ROOT / "results/experiments/prospective_evaluation_gemini25flash_v1/report.json"
    )
    if prospective_report_path.exists():
        prospective_report = json.loads(prospective_report_path.read_text(encoding="utf-8"))
        usage = prospective_report.get("logged_resource_usage", {})
        exhausted_operations = int(usage.get("exhausted_reader_operations") or 0)
        failed_attempts = int(usage.get("failed_network_attempts_from_exhausted_operations") or 0)
        prospective_flash.update(
            {
                "exhausted_reader_operations": exhausted_operations,
                "unpersisted_failed_network_attempts": failed_attempts,
                "network_attempts_including_exhausted": prospective_flash["network_attempts"] + failed_attempts,
                "network_errors_including_exhausted": prospective_flash["recorded_network_errors"] + failed_attempts,
            }
        )
    prevalence_path = ROOT / "results/experiments/prevalence_calibration_gemini25flash_v1/state"
    prevalence_flash = summarize_tree(prevalence_path)
    prevalence_exhausted = summarize_exhausted_operations(prevalence_path)
    prevalence_flash.update(prevalence_exhausted)
    prevalence_flash.update(
        {
            "network_attempts_including_exhausted": prevalence_flash["network_attempts"]
            + prevalence_exhausted["unpersisted_failed_network_attempts"],
            "network_errors_including_exhausted": prevalence_flash["recorded_network_errors"]
            + prevalence_exhausted["unpersisted_failed_network_attempts"],
        }
    )
    report = {
        "fixed_budget_complete": summarize_tree(ROOT / "results/experiments/fixed_budget_controls/state"),
        "prospective_raw_arms_partial": summarize_tree(ROOT / "results/experiments/prospective_evaluation/state/cases"),
        "prospective_exact_source_rewrite_stage": summarize_tree(
            ROOT / "results/experiments/prospective_evaluation/state/enrichment"
        ),
        "prospective_flash_v1": prospective_flash,
        "edge_calibration_complete": summarize_tree(ROOT / "results/experiments/edge_calibration_10run/state"),
        "prevalence_flashlite_legacy_partial": summarize_tree(
            ROOT / "results/experiments/prevalence_calibration/state"
        ),
        "prevalence_calibration_flash_v1": prevalence_flash,
        "natural_preservation_flash_v1_cases": summarize_tree(
            ROOT / "results/experiments/natural_preservation_selection_cas_gemini25flash_v1/state/cases"
        ),
        "natural_preservation_flash_v1_enrichment": summarize_tree(
            ROOT / "results/experiments/natural_preservation_selection_cas_gemini25flash_v1/state/enrichment"
        ),
        "unified_random_order_v2": summarize_tree(
            ROOT / "results/experiments/unified_random_order_suite_gpt5nano/state"
        ),
        "historical_full_rerun": {
            "persisted_api_calls": 6702,
            "usage_available": False,
            "note": "This runner starts before usage persistence is enabled; calls are reconstructed from the frozen protocol.",
        },
        "monetary_cost": None,
        "monetary_cost_note": "No stable provider price schedule is stored with the calls, so the paper reports calls and tokens but not a dollar estimate.",
        "api_key_persisted": False,
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
