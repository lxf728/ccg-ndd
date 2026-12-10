#!/usr/bin/env python3
"""Deployment-footprint estimate with propagated uncertainty.

The paper composes three factors into the "deployment-relevant slice":

    P(stable confusion at K=50 | capability-ok)          [per dataset]
  x P(content-driven | stably confused)                  [multi-reader share]
  x P(diagnosed record needed elsewhere)                 [benchmark reuse]

This script replaces the point-product with:

1. ENLARGED content-driven share: instead of the 3-reader 239-query panel
   (n=35 union), pool the K=50 two-pass states of every reader family run on
   the SAME frozen 876 prospective contexts (Gemini 2.5 Flash, Qwen3-8B,
   Llama-3.1-8B; sensitivity also includes the completed gpt-4o-mini rows).
   Same estimand and rule as the panel: among queries capability-ok for every
   reader in the panel, the share of stably-confused-for->=1 queries that are
   stably confused for >=2 model families.

2. MONTE CARLO propagation: independent Jeffreys Beta posteriors per factor,
   200k draws, composed per dataset; median and central 95% interval.

3. INDEPENDENCE diagNOSTIC: the only independence actually assumed is between
   membership in the content-driven confused slice and the diagnosed record's
   benchmark reuse.  We test that directly where both labels exist: for every
   single-source query in the reader-native singleton searches (Qwen3-8B,
   Llama-3.1-8B, and the hosted Flash stage-A results), each recovering record
   is labeled reused/not (dataset evidence maps) and its query content-driven/
   reader-specific (>=2-family rule above); Fisher exact on the 2x2, both
   per-record and per-query (any-record) views.

No model calls; pure recomputation from frozen artifacts.
"""

from __future__ import annotations

import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "results/experiments/footprint_uncertainty.json"
SEED = 20260716
N_DRAWS = 200_000

# reader -> (per-row artifact, family, complete_only)
KTREND_SOURCES = {
    "gemini-2.5-flash": ("results/experiments/flash_ktrend/per_row.jsonl", "google", False),
    "qwen3-8b": ("results/experiments/open_ktrend/per_case.jsonl", "qwen", False),
    "llama-3.1-8b": ("results/experiments/open_ktrend_llama_v1/per_case.jsonl", "meta", False),
    "ministral-8b": ("results/experiments/open_ktrend_ministral_v1/per_case.jsonl", "mistral", False),
}
KTREND_SENSITIVITY = {
    "gpt-4o-mini": ("results/experiments/ktrend_gpt4omini_v1/per_row.jsonl", "openai", True),
}

NATIVE_STAGE_A = {
    "qwen3-8b": "results/experiments/native_screen_qwen_v1",
    "llama-3.1-8b": "results/experiments/native_screen_llama_v1",
    "ministral-8b": "results/experiments/native_screen_ministral_v1",
    "gemini-2.5-flash": "results/experiments/native_screen_flash_v1",
}

PROCESSED = {
    "locomo": ROOT / "data/locomo/processed",
    "longmemeval": ROOT / "data/longmemeval/processed",
    "longmemeval_m": ROOT / "data/longmemeval_m/processed",
}

CAPABLE = ("confusion", "no_failure", "other_failure")


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    z = 1.959963984540054
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def read_jsonl(path: Path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_states(rel: str, complete_only: bool) -> dict[str, str]:
    """case_id -> K=50 final state."""
    rows = read_jsonl(ROOT / rel)
    out = {}
    for r in rows:
        if complete_only and r.get("status") != "complete":
            continue
        cell = r.get("cells", {}).get("50", {})
        if cell.get("status") not in (None, "ok"):
            continue
        final = cell.get("final")
        if final:
            out[f"{r['dataset']}|{r['qid']}"] = final
    return out


def content_share(readers: dict[str, dict[str, str]], families: dict[str, str]):
    """Multi-reader decomposition on the shared frame."""
    frames = [set(k for k, v in st.items() if v in CAPABLE) for st in readers.values()]
    frame = set.intersection(*frames)
    confused_by = {
        c: {r for r, st in readers.items() if st.get(c) == "confusion"} for c in frame
    }
    union = {c for c, rs in confused_by.items() if rs}
    multi = {
        c for c in union
        if len({families[r] for r in confused_by[c]}) >= 2
    }
    per_dataset = {}
    for ds in sorted({c.split("|", 1)[0] for c in union}):
        u = [c for c in union if c.startswith(ds + "|")]
        m = [c for c in u if c in multi]
        per_dataset[ds] = {"union": len(u), "multi_family": len(m),
                           "share": len(m) / len(u) if u else None,
                           "wilson95": wilson(len(m), len(u)) if u else None}
    hist = {}
    for c in union:
        nfam = len({families[r] for r in confused_by[c]})
        hist[nfam] = hist.get(nfam, 0) + 1
    return {
        "readers": sorted(readers),
        "n_frame_all_capable": len(frame),
        "union_confused_any": len(union),
        "multi_family": len(multi),
        "share": len(multi) / len(union) if union else None,
        "wilson95": wilson(len(multi), len(union)) if union else None,
        "family_count_histogram": {str(k): v for k, v in sorted(hist.items())},
        "per_dataset": per_dataset,
        "union_cases": sorted(union),
        "multi_family_cases": sorted(multi),
    }


def beta_draws(rng, k: int, n: int, size: int):
    return rng.beta(k + 0.5, n - k + 0.5, size=size)  # Jeffreys


def load_reuse_maps():
    inverted = {}
    for name, processed in PROCESSED.items():
        mapping = json.loads((processed / "evidence_map.json").read_text(encoding="utf-8"))
        inv: dict[str, set] = {}
        for qid, records in mapping.items():
            for rec in records:
                inv.setdefault(str(rec), set()).add(qid)
        inverted[name] = inv
    return inverted


def native_single_source(chain_dir: Path):
    """[(case_id, [recovering record ids])] from stage-A states."""
    out = []
    state_dir = chain_dir / "state"
    if not state_dir.exists():
        return out
    for f in sorted(state_dir.glob("A_*.json")):
        s = json.loads(f.read_text(encoding="utf-8"))
        if s.get("status") != "complete":
            continue
        rec = s.get("recovering_ids") or []
        if rec:
            out.append((s["case_id"], rec))
    return out


def fisher_exact(table):
    """2x2 exact test (two-sided, hypergeometric)."""
    (a, b), (c, d) = table
    n = a + b + c + d
    row1, col1 = a + b, a + c
    from math import comb
    def p_of(x):
        return comb(col1, x) * comb(n - col1, row1 - x) / comb(n, row1)
    lo = max(0, row1 + col1 - n)
    hi = min(row1, col1)
    p_obs = p_of(a)
    p = sum(p_of(x) for x in range(lo, hi + 1) if p_of(x) <= p_obs * (1 + 1e-9))
    return min(1.0, p)


def main() -> int:
    rng = np.random.default_rng(SEED)

    core_states = {r: load_states(rel, comp) for r, (rel, _, comp) in KTREND_SOURCES.items()}
    families = {r: fam for r, (_, fam, _) in KTREND_SOURCES.items()}
    core = content_share(core_states, families)

    sens_states = dict(core_states)
    sens_families = dict(families)
    for r, (rel, fam, comp) in KTREND_SENSITIVITY.items():
        try:
            sens_states[r] = load_states(rel, comp)
            sens_families[r] = fam
        except FileNotFoundError:
            pass
    sens = content_share(sens_states, sens_families) if len(sens_states) > len(core_states) else None

    panel = json.load(open(ROOT / "results/experiments/reader_panel/report.json"))
    panel_share = {"k": panel["confused_by_2plus"], "n": panel["union_confused_any"],
                   "share": panel["content_driven_share_of_union"],
                   "wilson95": panel["content_driven_share_wilson95"]}

    # ---------------- stable-confusion rates at K=50 (primary chain) ----------
    flash_report = json.load(open(ROOT / "results/experiments/flash_ktrend/report.json"))
    rates = {}
    for ds in ("locomo", "longmemeval", "longmemeval_m"):
        cell = flash_report["per_dataset"][ds]["cells"]["50"]
        rates[ds] = {"k": cell["confused"], "n": cell["capability_ok"],
                     "rate": cell["rate"], "wilson95": cell["wilson95"]}

    # ---------------- reuse (deterministic evidence-map join) -----------------
    del_loss = json.load(open(ROOT / "results/experiments/deletion_expected_loss.json"))
    reuse_locomo = del_loss["per_dataset"]["LoCoMo"]
    reuse = {"k": reuse_locomo["reused_by_at_least_one_other_question"],
             "n": reuse_locomo["n_records"], "share": reuse_locomo["reuse_share"]}

    # ---------------- Monte Carlo composition ---------------------------------
    def compose(ds: str, share_k: int, share_n: int, with_reuse: bool):
        p1 = beta_draws(rng, rates[ds]["k"], rates[ds]["n"], N_DRAWS)
        p2 = beta_draws(rng, share_k, share_n, N_DRAWS)
        prod = p1 * p2
        if with_reuse:
            prod = prod * beta_draws(rng, reuse["k"], reuse["n"], N_DRAWS)
        q = np.percentile(prod, [2.5, 50, 97.5])
        return {"point_product": rates[ds]["rate"] * (share_k / share_n) *
                                 ((reuse["k"] / reuse["n"]) if with_reuse else 1.0),
                "mc_median": float(q[1]), "mc95": [float(q[0]), float(q[2])]}

    # primary: pooled enlarged share; sensitivity: dataset-specific shares
    share_k, share_n = core["multi_family"], core["union_confused_any"]
    mc = {
        "locomo_full_slice": compose("locomo", share_k, share_n, True),
        "longmemeval_content_slice": compose("longmemeval", share_k, share_n, False),
        "longmemeval_m_content_slice": compose("longmemeval_m", share_k, share_n, False),
    }
    mc_ds_share = {}
    for ds, label in (("locomo", "locomo_full_slice"), ("longmemeval", "longmemeval_content_slice")):
        cell = core["per_dataset"].get(ds)
        if cell and cell["union"]:
            mc_ds_share[label + "_dataset_specific_share"] = compose(
                ds, cell["multi_family"], cell["union"], ds == "locomo")
    legacy = {
        "locomo_full_slice": compose("locomo", panel_share["k"], panel_share["n"], True),
        "longmemeval_content_slice": compose("longmemeval", panel_share["k"], panel_share["n"], False),
    }

    # ---------------- independence diagnostic ---------------------------------
    inverted = load_reuse_maps()
    multi_set = set(core["multi_family_cases"])
    union_set = set(core["union_cases"])
    per_record, per_query = [], []
    chains_used = {}
    for reader, rel in NATIVE_STAGE_A.items():
        rows = native_single_source(ROOT / rel)
        chains_used[reader] = len(rows)
        for case_id, recs in rows:
            ds = case_id.split("|", 1)[0]
            inv = inverted[ds]
            qid = case_id.split("|", 1)[1]
            if case_id in multi_set:
                content = True
            elif case_id in union_set:
                content = False
            else:
                continue  # not in the shared all-capable frame
            reused_flags = []
            for rec in recs:
                others = {q for q in inv.get(str(rec), set()) if q != qid}
                reused_flags.append(bool(others))
                per_record.append((content, bool(others), reader, ds))
            per_query.append((content, any(reused_flags), reader, ds))

    def table_and_test(pairs):
        a = sum(1 for c, r, *_ in pairs if c and r)
        b = sum(1 for c, r, *_ in pairs if c and not r)
        c_ = sum(1 for c, r, *_ in pairs if not c and r)
        d = sum(1 for c, r, *_ in pairs if not c and not r)
        n_c, n_nc = a + b, c_ + d
        return {
            "table_rows_content_cols_reused": [[a, b], [c_, d]],
            "reuse_rate_content_driven": a / n_c if n_c else None,
            "reuse_rate_reader_specific": c_ / n_nc if n_nc else None,
            "fisher_two_sided_p": fisher_exact([[a, b], [c_, d]]) if n_c and n_nc else None,
            "n": len(pairs),
        }

    locomo_records = [p for p in per_record if p[3] == "locomo"]
    locomo_queries = [p for p in per_query if p[3] == "locomo"]
    independence = {
        "note": ("only the association between content-driven slice membership and record reuse "
                 "is assumed away by the product; the confusion-rate x content-share product is a "
                 "conditional decomposition, not an independence assumption"),
        "chains_with_stage_a": chains_used,
        "per_record_locomo": table_and_test(locomo_records),
        "per_query_any_record_locomo": table_and_test(locomo_queries),
        "per_record_all_datasets": table_and_test(per_record),
    }

    report = {
        "protocol": "footprint-uncertainty-v1 (Jeffreys Beta MC, 200k draws, seed fixed)",
        "seed": SEED,
        "factors": {
            "stable_confusion_rate_K50_primary_chain": rates,
            "content_driven_share_enlarged_pooled876": {k: core[k] for k in core if not k.endswith("_cases")},
            "content_driven_share_sensitivity_plus_gpt4omini": (
                {k: sens[k] for k in sens if not k.endswith("_cases")} if sens else None),
            "content_driven_share_legacy_panel239": panel_share,
            "reuse_locomo_records": reuse,
        },
        "monte_carlo": {
            "primary_enlarged_share": mc,
            "dataset_specific_share_sensitivity": mc_ds_share,
            "legacy_panel_share_sensitivity": legacy,
        },
        "independence": independence,
    }
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("factors", "monte_carlo")}, indent=1, default=str)[:3500])
    print("\nindependence:", json.dumps(independence, indent=1)[:1200])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
