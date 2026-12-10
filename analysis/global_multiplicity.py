#!/usr/bin/env python3
"""Machine-readable ledger of every prespecified confirmatory test, with a
global multiplicity correction across ALL of them.

The main text reports which
abstract-level claims survive a global correction (Bonferroni or FDR) across
all confirmatory tests, not only within-family Holm.  The appendix previously
reported a narrative "Bonferroni posture"; this script makes the enumeration
itself an artifact: every test in the appendix families table is extracted
from its released report file (three retired-endpoint GEE p values are pinned
with provenance because their run cannot be regenerated), and the script
computes

  * the global Bonferroni threshold alpha = .05 / N over the FULL declared
    ledger (rule-based/CI-validated entries count in N -- conservative for
    the p-based tests);
  * per-test survival at that threshold;
  * Benjamini-Hochberg FDR (q = .05) over every exact-p test;
  * a per-headline-claim summary used by the main text.

Output: results/experiments/global_multiplicity.json plus a printed table.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REB = ROOT / "results/experiments"


def load(rel: str) -> dict:
    return json.loads((REB / rel).read_text(encoding="utf-8"))


LEDGER: list[dict] = []


def add(family: str, member: str, p, source: str, kind: str = "exact_p",
        note: str = "", null_expected: bool = False) -> None:
    LEDGER.append({
        "family": family, "member": member, "p": p, "kind": kind,
        "source": source, "note": note, "null_expected": null_expected,
    })


def main() -> int:
    # F1/F2: fixed-budget curve + competitor type, primary chain (v2)
    r = load("fixed_budget_flash_v2/report.json")
    for pair, rec in r["curve_paired_against_zero"].items():
        add("fixed-budget curve (primary)", pair, rec["p_exact"],
            "fixed_budget_flash_v2/report.json:curve_paired_against_zero")
    for pair, rec in r["competitor_type_tests"].items():
        # 0_vs_noncompeting_8 is the declared null: budget-matched unrelated
        # records are expected to cost nothing.
        add("competitor type (primary)", pair, rec["p_exact"],
            "fixed_budget_flash_v2/report.json:competitor_type_tests",
            null_expected=pair.split("_vs_")[1] == "noncompeting_8")

    # Fixed-budget pass-level GEE curve trends (quoted as confirmatory in the
    # main text alongside the paired-contrast family)
    for name, rel in [("primary", "fixed_budget_flash_v2/report.json"),
                      ("gpt-4o-mini", "fixed_budget_gpt4omini_v1/report.json"),
                      ("qwen", "fixed_budget_qwen/report.json")]:
        r = load(rel)
        g = r["gee_curve_pass_level"]
        add("fixed-budget GEE curve", name, g["semantic_count_p"],
            rel + ":gee_curve_pass_level.semantic_count_p")

    # F3: similarity contrast (primary constructed suite)
    r = load("suite_similarity_contrast/report.json")
    for pair, rec in r["primary_family_holm"].items():
        add("similarity contrast (constructed)", pair, rec["p_exact"],
            "suite_similarity_contrast/report.json:primary_family_holm")

    # F4: unified random-order strategy pairs
    r = load("unified_random_order_suite_gpt5nano/report.json")
    for rec in r["paired_target_comparisons"]:
        name = rec.get("pair") or rec.get("comparison") or f"{rec.get('a')}_vs_{rec.get('b')}"
        add("unified random-order", str(name), rec["p_exact"],
            "unified_random_order_suite_gpt5nano/report.json:paired_target_comparisons")

    # F5: prospective test (primary) -- declared null family
    r = load("prospective_evaluation_gemini25flash_v1/report.json")
    for rec in r["paired"]:
        name = rec.get("pair") or rec.get("comparison") or f"{rec.get('a')}_vs_{rec.get('b')}"
        add("prospective (primary)", str(name), rec["p_exact"],
            "prospective_evaluation_gemini25flash_v1/report.json:paired",
            null_expected=True)

    # F6: preservation extension (primary natural probes)
    r = load("natural_preservation_selection_cas_gemini25flash_v1/report.json")
    for pair, rec in r["paired"].items():
        add("preservation extension (primary)", pair, rec["p_exact"],
            "natural_preservation_selection_cas_gemini25flash_v1/report.json:paired")

    # F7: discovery breadth GEE (retired-endpoint log; pinned from the
    # released analysis, TechnicalAppendix Retrieval-Breadth Numeric Table:
    # two-sided p = .003 (LME-S), <1e-4 (LME-M; pinned at its 1e-4 upper
    # bound), .001 (LoCoMo)).
    add("breadth GEE (discovery)", "longmemeval_s", 0.003,
        "TechnicalAppendix Retrieval-Breadth table (retired-endpoint log)")
    add("breadth GEE (discovery)", "longmemeval_m", 1e-4,
        "TechnicalAppendix Retrieval-Breadth table (retired-endpoint log)",
        note="reported <1e-4; pinned at upper bound")
    add("breadth GEE (discovery)", "locomo", 0.001,
        "TechnicalAppendix Retrieval-Breadth table (retired-endpoint log)")

    # F8: breadth GEE replications (primary chain + three local readers)
    for name, rel in [("primary", "flash_ktrend/report.json"),
                      ("qwen", "open_ktrend/report.json"),
                      ("llama", "open_ktrend_llama_v1/report.json"),
                      ("ministral", "open_ktrend_ministral_v1/report.json")]:
        r = load(rel)
        g = r["gee_pooled"]
        p = g.get("p") or g.get("p_value") or g.get("pvalue")
        add("breadth GEE (replications)", name, p, rel + ":gee_pooled")

    # F23: breadth GEE (4o-mini, completed leg; directional replication)
    g = load("ktrend_gpt4omini_v1/report.json")["gee_pooled"]
    add("breadth GEE (replications)", "gpt-4o-mini",
        g.get("p") or g.get("p_value") or g.get("pvalue"),
        "ktrend_gpt4omini_v1/report.json:gee_pooled",
        note="directional replication; compressed by high floor")

    # F9/F10: discovery ten-run diagnosed-vs-random + split-half screen rule
    r = load("edge_calibration_10run/report.json")
    add("10-run diagnosed vs random (discovery)", "sign test",
        r["diagnosed_vs_random_deletion"]["per_edge_exact_sign_p"],
        "edge_calibration_10run/report.json:diagnosed_vs_random_deletion")
    add("screen split-half (discovery)", "44/44 frozen rule", None,
        "edge_calibration_10run/report.json:split_half_high_confidence",
        kind="ci_rule", note="Wilson [92.0,100]; validated by held-out CI, no exact p")

    # F11: screen chains transferred to two live readers (reported transfer nulls)
    for name, rel in [("discovery->flash", "screen_chain_flash_v1/report.json"),
                      ("discovery->qwen", "screen_chain_qwen_v1/report.json")]:
        r = load(rel)
        add("screen chain transfer", name,
            r["diagnosed_vs_random_deletion"]["per_edge_exact_sign_p"],
            rel + ":diagnosed_vs_random_deletion", null_expected=True,
            note="transfer failure is the reported finding")

    # F12/F13: reader-native screen chains (DvR sign tests + frozen-rule precision)
    for name, rel in [("qwen", "native_screen_qwen_v1/report.json"),
                      ("llama", "native_screen_llama_v1/report.json"),
                      ("ministral", "native_screen_ministral_v1/report.json"),
                      ("primary", "native_screen_flash_v1/report.json")]:
        r = load(rel)
        add("native screen DvR", name, r["stage_b"]["diagnosed_vs_random"]["sign_p"],
            rel + ":stage_b.diagnosed_vs_random",
            null_expected=(name == "llama"),
            note="Llama is the declared boundary condition" if name == "llama" else "")
        add("native screen precision rule", name, None, rel + ":stage_b.screen_edge_level",
            kind="ci_rule", note="held-out precision vs false-alarm Wilson CIs")

    # F14: competitor type on the second hosted reader + open reader
    for name, rel in [("gpt-4o-mini", "fixed_budget_gpt4omini_v1/report.json"),
                      ("qwen", "fixed_budget_qwen/report.json")]:
        r = load(rel)
        rec = r["competitor_type_tests"]["noncompeting_8_vs_competing_8"]
        add("competitor type (replications)", name, rec["p_exact"],
            rel + ":competitor_type_tests.noncompeting_8_vs_competing_8")

    # F15: prospective replications (second hosted reader + open stack)
    for name, rel in [("gpt-4o-mini", "prospective_evaluation_gpt4omini_v1/report.json"),
                      ("qwen", "prospective_evaluation_qwen_v1/report.json")]:
        r = load(rel)
        for rec in r["paired"]:
            nm = rec.get("pair") or rec.get("comparison") or f"{rec.get('a')}_vs_{rec.get('b')}"
            add(f"prospective ({name})", str(nm), rec["p_exact"], rel + ":paired",
                null_expected=True)

    # F16: preservation-probe replications (three local families + 4o-mini)
    for name, rel in [("qwen", "preservation_probes_qwen_v1/report.json"),
                      ("llama", "preservation_probes_llama_v1/report.json"),
                      ("ministral", "preservation_probes_ministral_v1/report.json"),
                      ("gpt-4o-mini", "natural_preservation_gpt4omini_v1/report.json")]:
        r = load(rel)
        rec = r["paired"]["enrich_vs_deletion"]
        add("preservation probes (replications)", name, rec["p_exact"],
            rel + ":paired.enrich_vs_deletion")

    # F17: split-pass veto-rule calibration on five reader families
    for name, rel in [("primary", "veto_rule_calibration_flash_v1/report.json"),
                      ("qwen", "veto_rule_calibration_qwen_v1/report.json"),
                      ("llama", "veto_rule_calibration_llama_v1/report.json"),
                      ("ministral", "veto_rule_calibration_ministral_v1/report.json"),
                      ("gpt-4o-mini", "veto_rule_calibration_gpt4omini_v1/report.json")]:
        r = load(rel)
        add("veto-rule calibration", name,
            r["primary"]["policy_vs_always_delete"]["p_exact"],
            rel + ":primary.policy_vs_always_delete")

    # F18/F19: end-to-end deletion loss, benchmark reuse (primary + open)
    for name, rel in [("primary", "e2e_deletion_loss_v1/report.json"),
                      ("qwen (open)", "e2e_deletion_loss_v1/report_local.json")]:
        r = load(rel)
        blk = r["headline_non_abstention"]
        diag = blk["delete_diag_vs_intact"]
        rand = blk["delete_random_vs_intact"]
        add("e2e deletion loss, benchmark reuse", f"{name}: diagnosed vs intact",
            diag["mcnemar_exact_p"], rel,
            null_expected=(name != "primary"),
            note="open replication is direction-only by declaration" if name != "primary" else "")
        add("e2e deletion loss, benchmark reuse", f"{name}: random vs intact",
            rand["mcnemar_exact_p"], rel, null_expected=True,
            note="matched-random control; null expected")

    # F20: probe-cohort e2e deletion, primary chain (this revision's family)
    r = load("e2e_probe_deletion_v1/report.json")
    add("probe-cohort e2e deletion (primary)", "pooled: diagnosed vs intact",
        r["pooled"]["delete_diag_vs_intact"]["mcnemar_exact_p"],
        "e2e_probe_deletion_v1/report.json:pooled")
    add("probe-cohort e2e deletion (primary)", "pooled: random vs intact",
        r["pooled"]["delete_random_vs_intact"]["mcnemar_exact_p"],
        "e2e_probe_deletion_v1/report.json:pooled", null_expected=True,
        note="matched-random control; null expected")
    for ds, d in r["per_dataset"].items():
        add("probe-cohort e2e deletion (primary)", f"{ds}: diagnosed vs intact",
            d["delete_diag_vs_intact"]["mcnemar_exact_p"],
            "e2e_probe_deletion_v1/report.json:per_dataset")

    # F24 (new this revision): probe-cohort e2e deletion, seeded open-weight
    # anchor (Qwen3-8B reader, Ministral-8B judge) -- same declared contrasts.
    r = load("e2e_probe_deletion_v1/report_local.json")
    add("probe-cohort e2e deletion (open anchor)", "pooled: diagnosed vs intact",
        r["pooled"]["delete_diag_vs_intact"]["mcnemar_exact_p"],
        "e2e_probe_deletion_v1/report_local.json:pooled")
    add("probe-cohort e2e deletion (open anchor)", "pooled: random vs intact",
        r["pooled"]["delete_random_vs_intact"]["mcnemar_exact_p"],
        "e2e_probe_deletion_v1/report_local.json:pooled", null_expected=True,
        note="matched-random control; null expected")
    for ds, d in r["per_dataset"].items():
        add("probe-cohort e2e deletion (open anchor)", f"{ds}: diagnosed vs intact",
            d["delete_diag_vs_intact"]["mcnemar_exact_p"],
            "e2e_probe_deletion_v1/report_local.json:per_dataset")

    # F21: second-generator similarity contrast (deterministic year scoring)
    r = load("second_generator_suite_v1/report_local.json")
    for pair, rec in r["contrast"]["mcnemar_holm"].items():
        add("second-generator contrast", pair, rec["p_exact"],
            "second_generator_suite_v1/report_local.json:contrast.mcnemar_holm")

    # F22: naturalized (de-templated) family
    r = load("naturalized_trap_family_v1/report.json")
    add("naturalized family", "naturalized vs original", r["paired"]["mcnemar_exact_p"],
        "naturalized_trap_family_v1/report.json:paired", null_expected=True,
        note="no-difference is the reported finding (not a template artifact)")

    # ---- global corrections -------------------------------------------------
    n_total = len(LEDGER)
    alpha_bonf = 0.05 / n_total
    p_tests = [t for t in LEDGER if t["kind"] == "exact_p" and t["p"] is not None]
    for t in p_tests:
        t["survives_global_bonferroni"] = bool(t["p"] < alpha_bonf)
    # Benjamini-Hochberg over every exact-p test
    m = len(p_tests)
    order = sorted(range(m), key=lambda i: p_tests[i]["p"])
    thresh_rank = 0
    for rank, idx in enumerate(order, start=1):
        if p_tests[idx]["p"] <= 0.05 * rank / m:
            thresh_rank = rank
    for rank, idx in enumerate(order, start=1):
        p_tests[idx]["survives_bh_fdr05"] = bool(rank <= thresh_rank)

    # ---- headline-claim summary ---------------------------------------------
    def tests(family_prefix, member_sub=""):
        return [t for t in LEDGER if t["family"].startswith(family_prefix)
                and member_sub in t["member"] and t["kind"] == "exact_p"]

    claims = {
        "competition-specific increment": tests("competitor type"),
        "constructed near-twin collapse": tests("similarity contrast") + tests("second-generator"),
        "attribution reader-bound (native DvR)": tests("native screen DvR"),
        "e2e deletion loss (benchmark reuse)": tests("e2e deletion loss, benchmark reuse", "diagnosed"),
        "e2e deletion loss (probe cohort)": tests("probe-cohort", "diagnosed"),
        "deletion trap (conditional probes)": tests("preservation probes") + tests("preservation extension", "enrich_vs_deletion"),
        "split-pass veto": tests("veto-rule calibration"),
        "prospective null": tests("prospective ("),
    }
    claim_summary = {}
    for claim, ts in claims.items():
        pos = [t for t in ts if not t["null_expected"]]
        claim_summary[claim] = {
            "n_tests": len(ts),
            "positive_tests_surviving_global_bonferroni":
                [f'{t["family"]}::{t["member"]} (p={t["p"]:.3g})'
                 for t in pos if t.get("survives_global_bonferroni")],
            "positive_tests_not_surviving":
                [f'{t["family"]}::{t["member"]} (p={t["p"]:.3g})'
                 for t in pos if not t.get("survives_global_bonferroni")],
            "all_positive_survive_bh_fdr05":
                all(t.get("survives_bh_fdr05") for t in pos) if pos else None,
        }

    out = {
        "protocol": "global-multiplicity-v1",
        "n_confirmatory_tests": n_total,
        "n_exact_p": m,
        "n_ci_rule": n_total - m,
        "alpha_global_bonferroni": alpha_bonf,
        "bh_fdr_q": 0.05,
        "n_survive_global_bonferroni": sum(1 for t in p_tests if t["survives_global_bonferroni"]),
        "n_survive_bh_fdr05": sum(1 for t in p_tests if t["survives_bh_fdr05"]),
        "claims": claim_summary,
        "ledger": LEDGER,
    }
    (REB / "global_multiplicity.json").write_text(json.dumps(out, indent=1) + "\n",
                                                  encoding="utf-8")
    print(f"confirmatory tests: {n_total} ({m} exact-p, {n_total - m} CI-rule)")
    print(f"global Bonferroni alpha = {alpha_bonf:.2e}")
    print(f"survive Bonferroni: {out['n_survive_global_bonferroni']}/{m}; "
          f"survive BH-FDR(.05): {out['n_survive_bh_fdr05']}/{m}")
    for claim, s in claim_summary.items():
        print(f"\n== {claim}")
        for line in s["positive_tests_surviving_global_bonferroni"]:
            print("   PASS", line)
        for line in s["positive_tests_not_surviving"]:
            print("   fail", line)
        print("   all positive survive BH-FDR(.05):", s["all_positive_survive_bh_fdr05"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
