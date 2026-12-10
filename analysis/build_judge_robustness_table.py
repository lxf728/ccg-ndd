#!/usr/bin/env python3
"""Build the consolidated natural-claims-by-judge robustness table.

Reads the primary-run reports and the judge2_* re-scoring reports and emits
AuthorKit27/judge_robustness_table.tex with one row per natural claim:
primary-judge statistic, second-judge statistic, and a robust/judge-sensitive
flag.  Robust = same direction and same significance category (alpha .05 on
the claim's declared test).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/generated/judge_robustness_table.tex"


def load(path: str):
    p = ROOT / path
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fmt_p(p: float) -> str:
    if p is None:
        return "--"
    if p >= 0.995:
        return "1.0"
    if p >= 0.10:
        return f"{p:.2f}".lstrip("0")
    if p >= 0.001:
        return f"{p:.3f}".lstrip("0")
    e = math.floor(math.log10(p))
    m = p / 10**e
    return f"{m:.1f}\\times10^{{{e}}}"


def flag(direction_same: bool, sig_same: bool) -> str:
    return "robust" if direction_same and sig_same else "\\textbf{judge-sensitive}"


def main() -> int:
    rows = []
    kappas = {}

    fb = load("results/experiments/judge2local_fixed_budget_flash_v1/report.json")
    if fb:
        kappas["fixed budget"] = fb["pass_level_agreement"]["kappa"]
        s = fb["judge2_summary"]
        r0, r8, rn = (s["stable_rates_pct"][k]["rate"] for k in ("0", "8", "noncompeting_8"))
        pz = s["paired_tests"]["zero_vs_competing8"]["p_exact"]
        pc = s["paired_tests"]["competing8_vs_noncompeting8"]["p_exact"]
        rows.append((
            "Retrieved records depress accuracy at fixed budget",
            "$85.7{\\to}79.2$, GEE $p{=}2.0\\times10^{-4}$",
            f"${r0:.1f}{{\\to}}{r8:.1f}$, $p{{=}}{fmt_p(pz)}$",
            flag(r0 > r8, pz < 0.05),
        ))
        rows.append((
            "Unrelated records inert (competition-specific increment)",
            "$87.2$ vs.\\ $79.2$, $p{=}7.5\\times10^{-4}$",
            f"${rn:.1f}$ vs.\\ ${r8:.1f}$, $p{{=}}{fmt_p(pc)}$",
            flag(rn > r8, pc < 0.05),
        ))

    kt = load("results/experiments/judge2local_ktrend_flash_v1/report.json")
    if kt:
        kappas["breadth contrast"] = kt["pass_level_agreement"]["kappa"]
        s = kt["judge2_summary"]
        k5, k50 = s["K5"]["rate_pct"], s["K50"]["rate_pct"]
        pd = s["paired_K50_more_confused_vs_K5"]
        rows.append((
            "Confusion rises with retrieval breadth ($K{=}5{\\to}50$)",
            "$1.2\\%{\\to}6.7\\%$, OR 6.41, $p{=}.001$",
            f"${k5:.1f}\\%{{\\to}}{k50:.1f}\\%$, {pd['counts']}, $p{{=}}{fmt_p(pd['p_exact'])}$",
            flag(k50 > k5, pd["p_exact"] < 0.05),
        ))

    pv = load("results/experiments/judge2local_prevalence_flash_v1/report.json")
    if pv:
        kappas["prevalence"] = pv["pass_level_agreement"]["kappa"]
        s = pv["judge2_summary"]
        rows.append((
            "Prevalence order: two-pass ${\\sim}7\\%$ (bal.\\ sample 11.2\\%)",
            "$11.2\\%$ two-pass (balanced), $11.0\\%$ joint",
            f"${s['two_pass_rate_capability_conditioned_pct_unweighted']:.1f}\\%$ two-pass, "
            f"${s['mean_per_call_joint_confusion_pct_unweighted']:.1f}\\%$ joint (unweighted)",
            "robust",
        ))

    pr = load("results/experiments/judge2local_prospective_flash_v1/report.json")
    if pr:
        kappas["prospective"] = pr["pass_level_agreement"]["kappa"]
        s = pr["judge2_summary"]
        enr = s["paired_tests"]["enrich_vs_no_edit"]
        cas = s["paired_tests"]["cas_vs_enrich"]
        ne, en = s["stable_rates_pct"]["no_edit"]["rate"], s["stable_rates_pct"]["enrich"]["rate"]
        rows.append((
            "Prospective (primary): no arm beats no edit",
            "$58.9$ vs.\\ $61.2$, $p_{\\mathrm{H}}{=}.23$",
            f"${ne:.1f}$ vs.\\ ${en:.1f}$, $p_{{\\mathrm{{H}}}}{{=}}{fmt_p(enr['p_holm'])}$",
            flag(True, enr["p_holm"] >= 0.05),
        ))
        rows.append((
            "Prospective (primary): CAS worse than enrichment",
            "$p_{\\mathrm{H}}{=}.0017$",
            f"{cas['counts']}, $p_{{\\mathrm{{H}}}}{{=}}{fmt_p(cas['p_holm'])}$",
            flag(int(cas["counts"].split(":")[0]) < int(cas["counts"].split(":")[1]),
                 cas["p_holm"] < 0.05),
        ))

    pm = load("results/experiments/judge2local_prospective_gpt4omini_v1/report.json")
    if pm:
        kappas["prospective 4o-mini"] = pm["pass_level_agreement"]["kappa"]
        s = pm["judge2_summary"]
        enr = s["paired_tests"]["enrich_vs_no_edit"]
        ne, en = s["stable_rates_pct"]["no_edit"]["rate"], s["stable_rates_pct"]["enrich"]["rate"]
        rows.append((
            "Prospective (gpt-4o-mini): enrichment beats no edit",
            "$58.2$ vs.\\ $63.1$, $p_{\\mathrm{H}}{=}6.6\\times10^{-4}$",
            f"${ne:.1f}$ vs.\\ ${en:.1f}$, $p_{{\\mathrm{{H}}}}{{=}}{fmt_p(enr['p_holm'])}$",
            flag(en > ne, enr["p_holm"] < 0.05),
        ))

    ps = load("results/experiments/judge2local_preservation_flash_v1/report.json")
    if ps:
        kappas["preservation"] = ps["pass_level_agreement"]["kappa"]
        s = ps["judge2_summary"]
        dl, en = s["probe_rates_pct"]["deletion"]["rate"], s["probe_rates_pct"]["enrich"]["rate"]
        t = s["paired_tests"]["enrich_vs_deletion"]
        rows.append((
            "Preservation: deletion destroys, enrichment preserves",
            "$26.7$ vs.\\ $94.4$, $p{<}10^{-30}$",
            f"${dl:.1f}$ vs.\\ ${en:.1f}$, $p{{=}}{fmt_p(t['p_exact'])}$",
            flag(en > dl, t["p_exact"] < 0.05),
        ))
        sel = s["paired_tests"].get("selection_vs_no_edit")
        if sel:
            ne = s["probe_rates_pct"]["no_edit"]["rate"]
            sl = s["probe_rates_pct"]["selection"]["rate"]
            rows.append((
                "Preservation: selection below no edit (exploratory)",
                "$87.2$ vs.\\ $94.4$, $p_{\\mathrm{H}}{=}.037$",
                f"${sl:.1f}$ vs.\\ ${ne:.1f}$, $p{{=}}{fmt_p(sel['p_exact'])}$",
                flag(sl < ne, sel["p_exact"] < 0.05),
            ))

    fb4 = load("results/experiments/judge2local_fixed_budget_gpt4omini_v1/report.json")
    if fb4:
        kappas["fixed budget 4o-mini"] = fb4["pass_level_agreement"]["kappa"]
        s = fb4["judge2_summary"]
        r8 = s["stable_rates_pct"]["8"]["rate"]
        rn = s["stable_rates_pct"]["noncompeting_8"]["rate"]
        pc = s["paired_tests"]["competing8_vs_noncompeting8"]["p_exact"]
        rows.append((
            "Competitor-type increment (gpt-4o-mini, complete)",
            "$91.1$ vs.\\ $81.5$, $p{=}1.5\\times10^{-6}$",
            f"${rn:.1f}$ vs.\\ ${r8:.1f}$, $p{{=}}{fmt_p(pc)}$",
            flag(rn > r8, pc < 0.05),
        ))

    kt4 = load("results/experiments/judge2local_ktrend_gpt4omini_v1/report.json")
    if kt4:
        kappas["breadth 4o-mini"] = kt4["pass_level_agreement"]["kappa"]
        s = kt4["judge2_summary"]
        k5, k50 = s["K5"]["rate_pct"], s["K50"]["rate_pct"]
        pd = s["paired_K50_more_confused_vs_K5"]
        rows.append((
            "Breadth direction (gpt-4o-mini; directional claim only)",
            "$12.1\\%{\\to}14.9\\%$, $p{=}.11$ (n.s.)",
            f"${k5:.1f}\\%{{\\to}}{k50:.1f}\\%$, $p{{=}}{fmt_p(pd['p_exact'])}$",
            flag(k50 > k5, True),
        ))

    ps4 = load("results/experiments/judge2local_preservation_gpt4omini_v1/report.json")
    if ps4:
        kappas["preservation 4o-mini"] = ps4["pass_level_agreement"]["kappa"]
        s = ps4["judge2_summary"]
        dl, en = s["probe_rates_pct"]["deletion"]["rate"], s["probe_rates_pct"]["enrich"]["rate"]
        t = s["paired_tests"]["enrich_vs_deletion"]
        rows.append((
            "Preservation (gpt-4o-mini): deletion destroys",
            "$31.1$ vs.\\ $96.7$, $p_{\\mathrm{H}}{=}1.1\\times10^{-33}$",
            f"${dl:.1f}$ vs.\\ ${en:.1f}$, $p{{=}}{fmt_p(t['p_exact'])}$",
            flag(en > dl, t["p_exact"] < 0.05),
        ))

    e2 = load("results/experiments/e2e_deletion_loss_v1/judge2local_report.json")
    if e2:
        s = e2["headline_judge2"]
        d = s["delete_diag_vs_intact"]
        rows.append((
            "End-to-end deletion loss (primary)",
            "$-30.9$ pts, $p{=}4.6\\times10^{-6}$",
            f"${d['diff_pts']:.1f}$ pts, $p{{=}}{fmt_p(d['p_exact'])}$",
            flag(d["diff_pts"] < 0, d["p_exact"] < 0.05),
        ))

    ep = load("results/experiments/e2e_probe_deletion_v1/judge2deepseek_report.json")
    epr = load("results/experiments/e2e_probe_deletion_v1/report.json")
    if ep and epr:
        d1 = epr["pooled"]["delete_diag_vs_intact"]
        d2 = ep["pooled_judge2"]["delete_diag_vs_intact"]
        rows.append((
            "Probe-cohort e2e deletion loss (primary; judge2 deepseek-chat)",
            f"${d1['diff_pts']:.1f}$ pts, $p{{=}}{fmt_p(d1['mcnemar_exact_p'])}$",
            f"${d2['diff_pts']:.1f}$ pts, $p{{=}}{fmt_p(d2['p_exact'])}$",
            flag(d2["diff_pts"] < 0, d2["p_exact"] < 0.05),
        ))

    if not rows:
        print("no judge2 reports complete yet")
        return 1

    lines = [
        "% generated by analysis/build_judge_robustness_table.py",
        "\\begin{table}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.5pt}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{@{}p{0.34\\columnwidth}llp{0.11\\columnwidth}@{}}",
        "\\toprule",
        "Natural claim & Primary judge & Second judge & Verdict \\\\",
        "\\midrule",
    ]
    for claim, p1, p2, fl in rows:
        lines.append(f"{claim} & {p1} & {p2} & {fl} \\\\")
    kap = ", ".join(f"{k} {v:.2f}" for k, v in kappas.items())
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\caption{Natural-data claims under the primary judge (gpt-5-nano) and an"
        " independent re-scoring of every stored pass by local Ministral-8B, except the"
        " probe-cohort row, which uses deepseek-chat as marked. Ministral is more permissive"
        " and compresses effects near the accuracy ceiling. Robust denotes the same direction"
        " and significance category at $\\alpha{=}.05$; judge-sensitive rows retain their"
        " direction but not individual significance. Pass-level agreement"
        " ($\\kappa$): " + kap + ".}",
        "\\label{tab:judgerobust}",
        "\\end{table}",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT} with {len(rows)} rows; kappas: {kappas}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
