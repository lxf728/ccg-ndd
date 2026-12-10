#!/usr/bin/env python3
"""Token and dollar cost of the audit pipeline.

Computes, from persisted per-call usage logs (no model calls):
  1. confusion identification (two-pass audit at K=50), per query
     -- from the primary-chain breadth-contrast states (flash_ktrend);
  2. singleton-removal search, per confused query
     -- from the native screen chain stage A;
  3. the ten-run screen, per candidate record
     -- from the screen chains (full + delete_conf arms = the screen itself;
        delete_random is an evaluation-only control and priced separately);
  4. the preservation veto, per screened record
     -- from the 180-probe preservation rerun (no_edit + deletion arms);
and composes them for a deployment-scale example.

Dollar conversion uses provider list prices as of 2026-07 (USD per 1M tokens),
recorded in PRICES below; the report stores the price table used.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

# USD per 1M tokens (provider list prices, retrieved 2026-07).
PRICES = {
    "gemini-2.5-flash": {"in": 0.30, "out": 2.50},
    "gpt-5-nano": {"in": 0.05, "out": 0.40},
    "gpt-4o-mini": {"in": 0.15, "out": 0.60},
    "gpt-4.1-mini": {"in": 0.40, "out": 1.60},
}


def usage_of(call: dict[str, Any]) -> tuple[str, int, int]:
    model = call.get("model", "?")
    u = call.get("usage") or {}
    return model, int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)


def walk_calls(node: Any):
    """Yield every dict that looks like a persisted call (has model+usage)."""
    if isinstance(node, dict):
        if "usage" in node and "model" in node:
            yield node
        for v in node.values():
            yield from walk_calls(v)
    elif isinstance(node, list):
        for v in node:
            yield from walk_calls(v)


def tally(nodes) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for call in nodes:
        model, pin, pout = usage_of(call)
        d = out.setdefault(model, {"prompt": 0, "completion": 0, "calls": 0})
        d["prompt"] += pin
        d["completion"] += pout
        d["calls"] += 1
    return out


def dollars(t: dict[str, dict[str, int]]) -> float:
    total = 0.0
    for model, d in t.items():
        base = next((v for k, v in PRICES.items() if model.startswith(k)), None)
        if base is None:
            continue
        total += d["prompt"] / 1e6 * base["in"] + d["completion"] / 1e6 * base["out"]
    return total


def merge(a: dict[str, dict[str, int]], b: dict[str, dict[str, int]]) -> None:
    for m, d in b.items():
        t = a.setdefault(m, {"prompt": 0, "completion": 0, "calls": 0})
        for k in ("prompt", "completion", "calls"):
            t[k] += d[k]


def main() -> int:
    report: dict[str, Any] = {"prices_usd_per_mtok_2026_07": PRICES}

    # 1) identification: flash_ktrend K=50 cells only (the deployment audit unit)
    ident: dict[str, dict[str, int]] = {}
    n_queries = 0
    for path in glob.glob(str(ROOT / "results/experiments/flash_ktrend/state/*.json")):
        s = json.loads(Path(path).read_text(encoding="utf-8"))
        cell = (s.get("cells") or {}).get("50")
        if not cell:
            continue
        n_queries += 1
        merge(ident, tally(walk_calls(cell)))
    if n_queries:
        tot = sum(d["prompt"] + d["completion"] for d in ident.values())
        report["identification_per_query_K50"] = {
            "n_queries": n_queries,
            "mean_tokens": tot / n_queries,
            "mean_usd": dollars(ident) / n_queries,
            "by_model_total": ident,
        }

    # 2) singleton search: native screen stage A
    search: dict[str, dict[str, int]] = {}
    n_search = 0
    for path in glob.glob(str(ROOT / "results/experiments/native_screen_flash_v1/state/A_*.json")):
        s = json.loads(Path(path).read_text(encoding="utf-8"))
        if s.get("status") != "complete":
            continue
        n_search += 1
        merge(search, tally(walk_calls(s)))
    if n_search:
        tot = sum(d["prompt"] + d["completion"] for d in search.values())
        report["singleton_search_per_confused_query"] = {
            "n_queries": n_search,
            "mean_tokens": tot / n_search,
            "mean_usd": dollars(search) / n_search,
        }

    # 3) ten-run screen per candidate record: screen chain arms
    for name, out_key in (
        ("screen_chain_flash_v1", "screen_per_record_flash_225pool"),
        ("native_screen_flash_v1", "screen_per_record_flash_native"),
    ):
        screen: dict[str, dict[str, int]] = {}
        control: dict[str, dict[str, int]] = {}
        n_edges = 0
        for path in glob.glob(str(ROOT / f"results/experiments/{name}/state/*.json")):
            s = json.loads(Path(path).read_text(encoding="utf-8"))
            runs = s.get("runs")
            if not runs:
                continue
            n_edges += 1
            for arm, passes in runs.items():
                t = tally(walk_calls(passes))
                merge(control if arm == "delete_random" else screen, t)
        if n_edges:
            tot = sum(d["prompt"] + d["completion"] for d in screen.values())
            ctot = sum(d["prompt"] + d["completion"] for d in control.values())
            report[out_key] = {
                "n_records": n_edges,
                "screen_arms_mean_tokens": tot / n_edges,
                "screen_arms_mean_usd": dollars(screen) / n_edges,
                "random_control_arm_mean_tokens": ctot / n_edges,
                "random_control_arm_mean_usd": dollars(control) / n_edges,
            }

    # 4) veto per record: preservation probes, no_edit + deletion arms
    veto: dict[str, dict[str, int]] = {}
    n_probe = 0
    pres = ROOT / "results/experiments/natural_preservation_selection_cas_gemini25flash_v1/per_case.jsonl"
    for line in pres.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        s = json.loads(line)
        arms = s.get("arms", {})
        if "no_edit" not in arms or "deletion" not in arms:
            continue
        n_probe += 1
        merge(veto, tally(walk_calls({"a": arms["no_edit"], "b": arms["deletion"]})))
    if n_probe:
        tot = sum(d["prompt"] + d["completion"] for d in veto.values())
        report["veto_per_record"] = {
            "n_records": n_probe,
            "mean_tokens": tot / n_probe,
            "mean_usd": dollars(veto) / n_probe,
            "note": "probe generation adds one short generator call per record when no probe exists",
        }

    # 5) deployment-scale composition (LoCoMo-like example)
    ident_q = report.get("identification_per_query_K50", {}).get("mean_usd")
    search_q = report.get("singleton_search_per_confused_query", {}).get("mean_usd")
    screen_r = (report.get("screen_per_record_flash_native")
                or report.get("screen_per_record_flash_225pool", {})).get("screen_arms_mean_usd")
    veto_r = report.get("veto_per_record", {}).get("mean_usd")
    if all(v is not None for v in (ident_q, search_q, screen_r, veto_r)):
        # observed funnel on the primary chain: 876 audited -> 27 stably confused
        # -> screened candidates -> veto on screened records
        audited, confused = 876, 27
        per1000 = {
            "audit_1000_queries_usd": 1000 * ident_q,
            "singleton_search_usd": 1000 * confused / audited * search_q,
            "screen_usd_upper_bound_all_confused": 1000 * confused / audited * screen_r,
            "veto_usd_upper_bound_all_screened": 1000 * confused / audited * veto_r,
        }
        per1000["total_usd_per_1000_queries"] = sum(per1000.values())
        report["deployment_example_per_1000_queries"] = per1000
    out_path = Path(ROOT / "runs/audit_cost_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    slim = {k: {kk: vv for kk, vv in v.items() if kk != "by_model_total"} if isinstance(v, dict) else v
            for k, v in report.items() if k != "prices_usd_per_mtok_2026_07"}
    print(json.dumps(slim, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
