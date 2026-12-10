#!/usr/bin/env python3
"""Second-judge-family re-scoring of the natural-chain runs.

Re-judges every stored reader answer of a target run with an independent
judge family and recomputes that run's headline statistics under the second
judge, so the paper can present a consolidated claim-by-judge robustness
table.  The primary natural judge is gpt-5-nano (OpenAI); the second family
default is deepseek-chat (both Anthropic judge endpoints returned a constant
non-Latin token during this revision window, matching the pre-registered
deviation of the unified run).

Supported --run adapters (state schemas):
  fixed_budget      : results/experiments/fixed_budget_*/state/*.json
                      (trial blocks x conditions x 2 passes)
  prospective       : results/experiments/prospective_evaluation_*/state/cases/*.json
                      (876 cases x 4 arms x 2 passes)
  preservation      : results/experiments/natural_preservation_*/per_case.jsonl
                      (180 probes x arms x 2 passes)
  ktrend            : results/experiments/*ktrend*/per_row.jsonl
                      (rows x K x 2 passes x {iso,full,recovery})
  prevalence        : results/experiments/prevalence_calibration_*/state/*.json
                      (240 queries x 10 runs x {full,evidence})

Usage:
  OPENAI_API_KEY=... python3 analysis/second_judge_rescore_v2.py \
      --run prospective --dir results/experiments/prospective_evaluation_gemini25flash_v1 \
      --out results/experiments/judge2_prospective_flash_v1 --workers 6

Verdicts are appended to <out>/verdicts.jsonl keyed by item uid (resumable);
--summarize-only recomputes the report with zero calls.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import math
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core
from experiments import local_two_pass as local

VERSION = "second-judge-rescore-v2"


# --------------------------------------------------------------- extraction


def iter_fixed_budget(run_dir: Path) -> Iterable[dict[str, Any]]:
    for path in sorted(glob.glob(str(run_dir / "state" / "*.json"))):
        s = json.loads(Path(path).read_text(encoding="utf-8"))
        if "conditions" not in s:
            continue
        for cond, cell in s["conditions"].items():
            for p in cell.get("passes", []):
                if p.get("status") != "ok":
                    continue
                yield {
                    "uid": f"{s['trial_block_id']}|{cond}|p{p['pass']}",
                    "orig": p.get("correct"),
                    "question": s["question"],
                    "gold": s["gold"],
                    "answer": p["reader_answer"],
                    "meta": {"block": s["trial_block_id"], "qid": s["qid"],
                             "condition": cond, "pass": p["pass"]},
                }


def iter_prospective(run_dir: Path) -> Iterable[dict[str, Any]]:
    for path in sorted(glob.glob(str(run_dir / "state" / "cases" / "*.json"))):
        s = json.loads(Path(path).read_text(encoding="utf-8"))
        for arm, cell in s.get("arms", {}).items():
            for p in cell.get("passes", []):
                if p.get("status") != "ok":
                    continue
                yield {
                    "uid": f"{s['case_id']}|{arm}|p{p['pass']}",
                    "orig": p.get("correct"),
                    "question": s["question"],
                    "gold": s["gold"],
                    "answer": p["reader_answer"],
                    "meta": {"case": s["case_id"], "qid": s["qid"],
                             "dataset": s["dataset"], "arm": arm, "pass": p["pass"]},
                }


def iter_preservation(run_dir: Path) -> Iterable[dict[str, Any]]:
    for line in (run_dir / "per_case.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        s = json.loads(line)
        for arm, cell in s.get("arms", {}).items():
            for p in cell.get("passes", []):
                if p.get("status") != "ok":
                    continue
                yield {
                    "uid": f"{s['key']}|{arm}|p{p['pass']}",
                    "orig": p.get("correct"),
                    "question": s["question"],
                    "gold": s["gold"],
                    "answer": p["reader_answer"],
                    "meta": {"case": s["key"], "qid": s["qid"],
                             "dataset": s["dataset"], "arm": arm, "pass": p["pass"]},
                }


def iter_ktrend(run_dir: Path) -> Iterable[dict[str, Any]]:
    ctx_rows = [json.loads(l) for l in (ROOT / "results/experiments/prospective_contexts/contexts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    qg = {f"{r['dataset']}|{r['qid']}": (r["question"], str(r["gold"])) for r in ctx_rows}
    for line in (run_dir / "per_row.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        s = json.loads(line)
        case = s["case_id"]
        if case not in qg:
            continue
        question, gold = qg[case]
        for k, cell in s.get("cells", {}).items():
            for p in cell.get("passes", []) or []:
                for sub in ("iso", "full", "recovery"):
                    node = p.get(sub)
                    if not node or node.get("status") != "ok":
                        continue
                    yield {
                        "uid": f"{case}|K{k}|p{node['pass']}|{sub}",
                        "orig": node.get("correct"),
                        "question": question,
                        "gold": gold,
                        "answer": node["reader_answer"],
                        "meta": {"case": case, "dataset": s["dataset"], "K": int(k),
                                 "pass": node["pass"], "sub": sub},
                    }


def iter_prevalence(run_dir: Path) -> Iterable[dict[str, Any]]:
    sample = {}
    sp = run_dir / "frozen_sample.jsonl"
    for line in sp.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            sample[f"{r['dataset']}|{r['qid']}"] = (r["question"], str(r["gold"]))
    for path in sorted(glob.glob(str(run_dir / "state" / "*.json"))):
        s = json.loads(Path(path).read_text(encoding="utf-8"))
        case = s["case_id"]
        if case not in sample:
            continue
        question, gold = sample[case]
        for run in s.get("runs", []):
            for sub in ("full", "evidence"):
                node = run.get(sub)
                if not node or node.get("status") != "ok":
                    continue
                yield {
                    "uid": f"{case}|r{run['pass']}|{sub}",
                    "orig": node.get("correct"),
                    "question": question,
                    "gold": gold,
                    "answer": node["reader_answer"],
                    "meta": {"case": case, "dataset": s["dataset"],
                             "category": s.get("category"), "run": run["pass"], "sub": sub},
                }


ADAPTERS = {
    "fixed_budget": iter_fixed_budget,
    "prospective": iter_prospective,
    "preservation": iter_preservation,
    "ktrend": iter_ktrend,
    "prevalence": iter_prevalence,
}


# --------------------------------------------------------------- statistics


def exact_mcnemar(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    total = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * total)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    out: dict[str, float] = {}
    m = len(items)
    running = 0.0
    for rank, (name, p) in enumerate(items):
        running = max(running, (m - rank) * p)
        out[name] = min(1.0, running)
    return out


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    z = 1.959963984540054
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def paired(stable: dict[str, dict[str, bool]], a: str, b: str) -> dict[str, Any]:
    """a better : b better among cases where both defined."""
    n10 = sum(1 for v in stable.values() if v.get(a) is True and v.get(b) is False)
    n01 = sum(1 for v in stable.values() if v.get(a) is False and v.get(b) is True)
    return {"counts": f"{n10}:{n01}", "p_exact": exact_mcnemar(n10, n01)}


# --------------------------------------------------------------- summaries


def stable_map(items: list[dict[str, Any]], verdicts: dict[str, bool],
               case_key: str, arm_key: str) -> dict[str, dict[str, bool]]:
    """case -> arm -> conjunction of both passes under judge2."""
    cells: dict[str, dict[str, dict[int, bool]]] = {}
    for it in items:
        m = it["meta"]
        v = verdicts.get(it["uid"])
        if v is None:
            continue
        cells.setdefault(m[case_key], {}).setdefault(str(m[arm_key]), {})[int(m["pass"])] = v
    out: dict[str, dict[str, bool]] = {}
    for case, arms in cells.items():
        for arm, passes in arms.items():
            if 1 in passes and 2 in passes:
                out.setdefault(case, {})[arm] = passes[1] and passes[2]
    return out


def summarize_fixed_budget(items, verdicts) -> dict[str, Any]:
    stable = stable_map(items, verdicts, "block", "condition")
    conds = ["0", "1", "2", "4", "8", "noncompeting_8"]
    rates = {}
    for c in conds:
        vals = [v[c] for v in stable.values() if c in v]
        rates[c] = {"n": len(vals), "rate": 100 * sum(vals) / len(vals) if vals else None}
    tests = {
        "competing8_vs_noncompeting8": paired(stable, "noncompeting_8", "8"),
        "zero_vs_competing8": paired(stable, "0", "8"),
        "zero_vs_noncompeting8": paired(stable, "0", "noncompeting_8"),
    }
    inc = None
    if rates["noncompeting_8"]["rate"] is not None and rates["8"]["rate"] is not None:
        inc = rates["noncompeting_8"]["rate"] - rates["8"]["rate"]
    return {"stable_rates_pct": rates, "paired_tests": tests,
            "competition_specific_increment_points": inc}


def summarize_prospective(items, verdicts) -> dict[str, Any]:
    stable = stable_map(items, verdicts, "case", "arm")
    arms = ["no_edit", "selection", "enrich", "cas"]
    rates = {}
    for a in arms:
        vals = [v[a] for v in stable.values() if a in v]
        rates[a] = {"n": len(vals), "rate": 100 * sum(vals) / len(vals) if vals else None}
    raw = {
        "selection_vs_no_edit": paired(stable, "selection", "no_edit"),
        "enrich_vs_no_edit": paired(stable, "enrich", "no_edit"),
        "cas_vs_no_edit": paired(stable, "cas", "no_edit"),
        "cas_vs_selection": paired(stable, "cas", "selection"),
        "cas_vs_enrich": paired(stable, "cas", "enrich"),
    }
    hp = holm({k: v["p_exact"] for k, v in raw.items()})
    for k in raw:
        raw[k]["p_holm"] = hp[k]
    return {"stable_rates_pct": rates, "paired_tests": raw}


def summarize_preservation(items, verdicts) -> dict[str, Any]:
    stable = stable_map(items, verdicts, "case", "arm")
    arms = sorted({a for v in stable.values() for a in v})
    rates = {}
    for a in arms:
        vals = [v[a] for v in stable.values() if a in v]
        rates[a] = {"n": len(vals), "rate": 100 * sum(vals) / len(vals) if vals else None}
    tests = {}
    if "deletion" in arms and "enrich" in arms:
        tests["enrich_vs_deletion"] = paired(stable, "enrich", "deletion")
    for a in ("enrich", "selection", "cas", "deletion"):
        if a in arms and "no_edit" in arms:
            tests[f"{a}_vs_no_edit"] = paired(stable, a, "no_edit")
    return {"probe_rates_pct": rates, "paired_tests": tests}


def summarize_ktrend(items, verdicts) -> dict[str, Any]:
    # rebuild per (case, K): verdict from judge2-scored subs with original labels
    cells: dict[tuple[str, int], dict[int, dict[str, bool]]] = {}
    datasets: dict[str, str] = {}
    for it in items:
        m = it["meta"]
        v = verdicts.get(it["uid"])
        if v is None:
            continue
        cells.setdefault((m["case"], m["K"]), {}).setdefault(int(m["pass"]), {})[m["sub"]] = v
        datasets[m["case"]] = m["dataset"]

    def pass_label(sub: dict[str, bool]) -> str | None:
        if "iso" not in sub:
            return None
        if not sub["iso"]:
            return "capability_failure"
        if "full" not in sub:
            return None
        if sub["full"]:
            return "no_failure"
        if "recovery" not in sub:
            return "other_failure"  # recovery answer absent from state
        return "confusion" if sub["recovery"] else "other_failure"

    verdict_by_cell: dict[tuple[str, int], str] = {}
    for key_, passes in cells.items():
        labels = [pass_label(passes.get(i, {})) for i in (1, 2)]
        if any(l is None for l in labels):
            continue
        if "capability_failure" in labels:
            v = "capability_failure"
        elif labels[0] == "confusion" and labels[1] == "confusion":
            v = "confusion"
        else:
            v = "no_failure"
        verdict_by_cell[key_] = v

    out: dict[str, Any] = {}
    for k in (5, 50):
        capok = [key_ for key_ in verdict_by_cell if key_[1] == k and verdict_by_cell[key_] != "capability_failure"]
        conf = [key_ for key_ in capok if verdict_by_cell[key_] == "confusion"]
        out[f"K{k}"] = {"capability_ok": len(capok), "confused": len(conf),
                        "rate_pct": 100 * len(conf) / len(capok) if capok else None,
                        "wilson95": [100 * x for x in wilson(len(conf), len(capok))] if capok else None}
    both = {}
    for case in {c for c, _ in verdict_by_cell}:
        v5, v50 = verdict_by_cell.get((case, 5)), verdict_by_cell.get((case, 50))
        if v5 in ("confusion", "no_failure") and v50 in ("confusion", "no_failure"):
            both[case] = (v5 == "confusion", v50 == "confusion")
    n10 = sum(1 for a, b in both.values() if b and not a)
    n01 = sum(1 for a, b in both.values() if a and not b)
    out["paired_K50_more_confused_vs_K5"] = {"n_pairs": len(both), "counts": f"{n10}:{n01}",
                                             "p_exact": exact_mcnemar(n10, n01)}
    return out


def summarize_prevalence(items, verdicts) -> dict[str, Any]:
    per_case: dict[str, dict[int, dict[str, bool]]] = {}
    for it in items:
        m = it["meta"]
        v = verdicts.get(it["uid"])
        if v is None:
            continue
        per_case.setdefault(m["case"], {}).setdefault(int(m["run"]), {})[m["sub"]] = v
    joint, twopass = [], []
    for case, runs in per_case.items():
        pairs = [r for r in runs.values() if "full" in r and "evidence" in r]
        if len(pairs) < 10:
            continue
        joint.append(sum(1 for r in pairs if r["evidence"] and not r["full"]) / len(pairs))
        first2 = [runs[i] for i in (1, 2) if i in runs and "full" in runs[i] and "evidence" in runs[i]]
        if len(first2) == 2:
            capok = first2[0]["evidence"] and first2[1]["evidence"]
            conf = capok and (not first2[0]["full"]) and (not first2[1]["full"])
            twopass.append((capok, conf))
    capok_n = sum(1 for c, _ in twopass if c)
    conf_n = sum(1 for c, f in twopass if c and f)
    return {
        "n_cases_complete": len(joint),
        "mean_per_call_joint_confusion_pct_unweighted": 100 * sum(joint) / len(joint) if joint else None,
        "two_pass_rate_capability_conditioned_pct_unweighted": 100 * conf_n / capok_n if capok_n else None,
        "two_pass_capok_n": capok_n,
        "note": "unweighted over the 239-query balanced sample; the primary report post-stratifies",
    }


SUMMARIZERS = {
    "fixed_budget": summarize_fixed_budget,
    "prospective": summarize_prospective,
    "preservation": summarize_preservation,
    "ktrend": summarize_ktrend,
    "prevalence": summarize_prevalence,
}


# --------------------------------------------------------------- run loop


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", choices=sorted(ADAPTERS), required=True)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--judge-model", default="deepseek-chat")
    p.add_argument("--local-judge", action="store_true",
                   help="use the local Ministral-8B vLLM judge instead of a hosted model")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--judge-attempts", type=int, default=2)
    p.add_argument("--network-retries", type=int, default=5)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--base-url", default=core.DEFAULT_BASE_URL)
    p.add_argument("--proxy", default=os.environ.get("https_proxy") or "")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--case-sample-mod", type=int, default=1,
                   help="keep only cases whose CRC32(case) %% mod == 0 (deterministic subsample)")
    args = p.parse_args(argv)

    items = list(ADAPTERS[args.run](args.dir))
    if args.case_sample_mod > 1:
        import zlib
        def _case(it):
            return str(it["meta"].get("case") or it["meta"].get("block") or it["uid"])
        items = [it for it in items if zlib.crc32(_case(it).encode()) % args.case_sample_mod == 0]
        print(f"[{args.run}] case-sample mod {args.case_sample_mod}: {len(items)} items kept")
    args.out.mkdir(parents=True, exist_ok=True)
    vpath = args.out / "verdicts.jsonl"
    verdicts: dict[str, bool] = {}
    if vpath.exists():
        for line in vpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # Ignore a malformed trailing line.
            if r.get("correct") is not None:
                verdicts[r["uid"]] = bool(r["correct"])
    todo = [it for it in items if it["uid"] not in verdicts]
    print(f"[{args.run}] items={len(items)} done={len(verdicts)} todo={len(todo)}")
    if args.dry_run:
        return 0

    if not args.summarize_only and todo:
        if args.local_judge:
            args.judge_model = local.JUDGE_MODEL
            client = local.LocalClient(timeout=args.timeout)
        else:
            client = core.ChatClient(args)
        lock = threading.Lock()
        fout = open(vpath, "a", encoding="utf-8")

        def one(it: dict[str, Any]) -> None:
            prompt = (
                core.JUDGE_PROMPT.replace("{question}", str(it["question"]))
                .replace("{gold}", str(it["gold"]))
                .replace("{answer}", str(it["answer"]))
            )
            verdict = None
            error = None
            for _ in range(args.judge_attempts):
                try:
                    out = client.chat([{"role": "user", "content": prompt}], args.judge_model)
                    tokens = set(re.findall(r"\b(CORRECT|INCORRECT)\b", out["content"].upper()))
                    if tokens == {"CORRECT"}:
                        verdict = True
                    elif tokens == {"INCORRECT"}:
                        verdict = False
                    if verdict is not None:
                        break
                    error = f"unparseable: {out['content'][:60]!r}"
                except Exception as exc:  # noqa: BLE001
                    error = f"{type(exc).__name__}: {str(exc)[:200]}"
            rec = {"uid": it["uid"], "correct": verdict, "meta": it["meta"]}
            if verdict is None:
                rec["error"] = error
            with lock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
            if verdict is not None:
                verdicts[it["uid"]] = verdict

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            done = 0
            for _ in ex.map(one, todo):
                done += 1
                if done % 200 == 0:
                    print(f"[{args.run}] judged {done}/{len(todo)}", flush=True)
        fout.close()

    missing = [it["uid"] for it in items if it["uid"] not in verdicts]
    both = [(bool(it["orig"]), verdicts[it["uid"]]) for it in items
            if it["uid"] in verdicts and it.get("orig") is not None]
    agree = sum(1 for a, b in both if a == b)
    p1 = sum(a for a, _ in both) / len(both) if both else float("nan")
    p2 = sum(b for _, b in both) / len(both) if both else float("nan")
    po = agree / len(both) if both else float("nan")
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    kappa = (po - pe) / (1 - pe) if both and pe < 1 else float("nan")
    summary = SUMMARIZERS[args.run](items, verdicts)
    report = {
        "protocol_version": VERSION,
        "run": args.run,
        "source_dir": str(args.dir),
        "judge2_model": local.JUDGE_MODEL if args.local_judge else args.judge_model,
        "n_items": len(items),
        "n_judged": len([1 for it in items if it["uid"] in verdicts]),
        "n_missing": len(missing),
        "pass_level_agreement": {"n": len(both), "agreement": po, "kappa": kappa},
        "judge2_summary": summary,
        "api_key_persisted": False,
    }
    core.atomic_write_json(args.out / "report.json", report)
    print(json.dumps(report["judge2_summary"], indent=2, default=str)[:4000])
    if missing and not args.summarize_only:
        print(f"missing {len(missing)} verdicts", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
