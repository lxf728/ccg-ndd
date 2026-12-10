#!/usr/bin/env python3
"""Verify the compact no-model-call result release.

The check is deliberately dependency-free. It validates every released JSON
and JSONL file, confirms the headline denominators, checks the two completed
human studies, and rejects operational log files or persisted API keys.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
EXPERIMENTS = RESULTS / "experiments"

REQUIRED = [
    "fixed_budget_flash_v2/report.json",
    "fixed_budget_flash_v2/per_block.jsonl",
    "fixed_budget_gpt4omini_v1/report.json",
    "fixed_budget_gpt4omini_v1/per_block.jsonl",
    "fixed_budget_qwen/report.json",
    "fixed_budget_qwen/per_block.jsonl",
    "suite_similarity_contrast/report.json",
    "suite_similarity_contrast/per_case.jsonl",
    "reader_panel/report.json",
    "flash_ktrend/report.json",
    "open_ktrend/report.json",
    "native_screen_flash_v1/report.json",
    "native_screen_qwen_v1/report.json",
    "unified_random_order_suite_gpt5nano/report.json",
    "unified_random_order_suite_gpt5nano/per_case.jsonl",
    "prospective_evaluation_gemini25flash_v1/report.json",
    "prospective_evaluation_gemini25flash_v1/per_case.jsonl",
    "prospective_evaluation_gpt4omini_v1/report.json",
    "prospective_evaluation_gpt4omini_v1/per_case.jsonl",
    "prospective_evaluation_qwen_cleansel_v1/report.json",
    "prospective_evaluation_qwen_cleansel_v1/per_case.jsonl",
    "e2e_deletion_loss_v1/report.json",
    "e2e_probe_deletion_v1/report.json",
    "global_multiplicity.json",
    "human_binary_packet_v1/agreement_report.json",
    "prospective_adjudication_packet_v1/adjudication_report.json",
    "relation_panel/panel_raw.jsonl",
    "relation_panel_ext/report.json",
]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def walk_values(value: Any):
    if isinstance(value, dict):
        for key, nested in value.items():
            yield key, nested
            yield from walk_values(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from walk_values(nested)


def validate_serialized_files() -> tuple[int, int, int]:
    json_files = 0
    jsonl_files = 0
    jsonl_rows = 0
    for path in sorted(RESULTS.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix == ".json":
            value = load_json(path)
            json_files += 1
            for key, nested in walk_values(value):
                if "api_key" in key.lower() and nested not in (None, False, "", "not_persisted"):
                    raise RuntimeError(f"persisted API-key field in {path.relative_to(ROOT)}: {key}")
        elif path.suffix == ".jsonl":
            jsonl_files += 1
            with path.open(encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        value = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise RuntimeError(
                            f"invalid JSONL at {path.relative_to(ROOT)}:{line_number}"
                        ) from error
                    jsonl_rows += 1
                    for key, nested in walk_values(value):
                        if "api_key" in key.lower() and nested not in (None, False, "", "not_persisted"):
                            raise RuntimeError(
                                f"persisted API-key field in {path.relative_to(ROOT)}:{line_number}: {key}"
                            )
    return json_files, jsonl_files, jsonl_rows


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> int:
    missing = [relative for relative in REQUIRED if not (EXPERIMENTS / relative).is_file()]
    require(not missing, f"missing required release files: {missing}")

    forbidden = [
        path.relative_to(ROOT)
        for path in RESULTS.rglob("*")
        if path.is_file() and path.suffix.lower() in {".log", ".out", ".err", ".stdout", ".stderr"}
    ]
    require(not forbidden, f"operational logs present in release: {forbidden}")
    require(
        not (RESULTS / "human_annotation").exists(),
        "unreported annotation packets are present in the release",
    )

    json_files, jsonl_files, jsonl_rows = validate_serialized_files()

    for name in ("fixed_budget_flash_v2", "fixed_budget_gpt4omini_v1", "fixed_budget_qwen"):
        report = load_json(EXPERIMENTS / name / "report.json")
        require(report["n_blocks"] == 384 and report["n_complete"] == 384, f"{name} denominator mismatch")

    suite = load_json(EXPERIMENTS / "suite_similarity_contrast/report.json")
    require(suite["n_cases"] == 300 and suite["n_complete"] == 300, "constructed-suite denominator mismatch")

    prospective_expected = {
        "prospective_evaluation_gemini25flash_v1": (876, 875),
        "prospective_evaluation_gpt4omini_v1": (876, 876),
        "prospective_evaluation_qwen_cleansel_v1": (876, 876),
    }
    for name, (rows, complete) in prospective_expected.items():
        report = load_json(EXPERIMENTS / name / "report.json")
        require(report["n_rows"] == rows and report["n_complete"] == complete, f"{name} denominator mismatch")

    ledger = load_json(EXPERIMENTS / "global_multiplicity.json")
    require(ledger["n_confirmatory_tests"] == 92, "confirmatory-test count mismatch")
    require(len(ledger["ledger"]) == 92, "confirmatory ledger length mismatch")

    premise = load_json(EXPERIMENTS / "human_binary_packet_v1/agreement_report.json")
    require(premise["n_sample"] == 120 and premise["n_labeled_by_both"] == 120, "premise-study denominator mismatch")
    adjudication = load_json(EXPERIMENTS / "prospective_adjudication_packet_v1/adjudication_report.json")
    require(
        adjudication["n_labeled_by_both"] == 160 and adjudication["n_resolved"] == 160,
        "prospective human-study denominator mismatch",
    )

    print(
        "release verification passed: "
        f"{json_files} JSON files, {jsonl_files} JSONL files, "
        f"{jsonl_rows} JSONL rows, 92 confirmatory tests"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
