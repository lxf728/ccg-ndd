#!/usr/bin/env python3
"""Second-judge re-scoring of the probe-cohort end-to-end deletion run.

Re-scores every stored reader answer of results/experiments/e2e_probe_deletion_v1
(hosted state) with deepseek-chat -- the paper's hosted claim-robustness
second-judge family, which authored none of these answers -- then recomputes
the pooled and per-corpus deletion contrasts under the second judge.
Resumable via one verdict file per run; no reader calls.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core

RUN = ROOT / "results/experiments/e2e_probe_deletion_v1"
CONDITIONS = ("intact", "delete_diag", "delete_random")


def mcnemar_exact(b: int, c: int) -> float:
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(0, min(b, c) + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge2-model", default="deepseek-chat")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--network-retries", type=int, default=6)
    ap.add_argument("--base-url", default=core.DEFAULT_BASE_URL)
    ap.add_argument("--proxy", default=os.environ.get("https_proxy") or "")
    ap.add_argument("--state-subdir", default="state",
                    help="'state' = hosted primary run (default); 'state_local' = the "
                         "seeded open-weight anchor run; outputs are suffixed accordingly")
    ap.add_argument("--backend", choices=("hosted", "local"), default="hosted",
                    help="'local' judges through the local_two_pass vLLM judge server "
                         "(set CCG_LOCAL_JUDGE_MODEL / CCG_LOCAL_JUDGE_URL; greedy)")
    ap.add_argument("--label", default=None,
                    help="output-name label; default 'deepseek' hosted / judge-model tail local")
    args = ap.parse_args()

    if args.backend == "local":
        from experiments import local_two_pass as ltp
        args.judge2_model = ltp.JUDGE_MODEL
    label = args.label or ("deepseek" if args.backend == "hosted"
                           else args.judge2_model.rsplit("/", 1)[-1].split("-")[0].lower())
    suffix = "" if args.state_subdir == "state" else "_local"
    out_path = RUN / f"judge2{label}_report{suffix}.json"
    vstate_path = RUN / f"judge2{label}_verdicts{suffix}.jsonl"
    global OUT, VSTATE
    OUT, VSTATE = out_path, vstate_path

    rows = [json.loads(l) for l in (RUN / "contexts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_key = {r["key"]: r for r in rows}
    states = {}
    for sp in (RUN / args.state_subdir).glob("*.json"):
        rec = json.loads(sp.read_text(encoding="utf-8"))
        if rec.get("status") == "ok":
            states[rec["key"]] = rec

    verdicts: dict[str, bool | None] = {}
    if VSTATE.exists():
        for line in VSTATE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row["v"] is not None:  # retry parse failures on re-entry
                    verdicts[row["k"]] = row["v"]

    units = []
    for key, rec in sorted(states.items()):
        case = by_key[rec["case_key"]]
        for p in rec["passes"]:
            uk = f"{key}|p{p['pass']}"
            if uk in verdicts:
                continue
            units.append((uk, case["question"], case["gold"], p.get("reader_answer") or ""))
    print(f"passes to re-score: {len(units)} (cached {len(verdicts)})")

    if args.backend == "local":
        from experiments import local_two_pass as ltp
        client = ltp.LocalClient(timeout=args.timeout, retries=args.network_retries)
    else:
        client = core.ChatClient(args)
    lock = __import__("threading").Lock()

    def judge(unit):
        uk, question, gold, answer = unit
        prompt = (core.JUDGE_PROMPT.replace("{question}", question)
                  .replace("{gold}", gold).replace("{answer}", answer))
        verdict = None
        for _ in range(3):
            try:
                out = client.chat([{"role": "user", "content": prompt}], args.judge2_model)
                verdict = core.parse_judge(out["content"])
                if verdict is not None:
                    break
            except Exception:
                continue
        return uk, verdict

    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        with VSTATE.open("a", encoding="utf-8") as fh:
            for uk, v in ex.map(judge, units):
                verdicts[uk] = v
                with lock:
                    fh.write(json.dumps({"k": uk, "v": v}) + "\n")
                    fh.flush()
                done += 1
                if done % 100 == 0 or done == len(units):
                    print(f"judge2 probe-e2e progress {done}/{len(units)}", flush=True)

    def two_pass(key: str) -> bool | None:
        a, b = verdicts.get(f"{key}|p1"), verdicts.get(f"{key}|p2")
        if a is None or b is None:
            return None
        return a and b

    def outcome(row, cond):
        h = row["context_hashes"][cond]
        return two_pass(f"{row['key']}|{h[:16]}")

    def block(cases):
        res = {"n": len(cases)}
        for cond in CONDITIONS:
            k = sum(bool(outcome(r, cond)) for r in cases)
            res[f"acc_{cond}_pct"] = 100 * k / len(cases) if cases else None
        for cond in ("delete_diag", "delete_random"):
            b = sum(1 for r in cases if outcome(r, "intact") and not outcome(r, cond))
            c = sum(1 for r in cases if not outcome(r, "intact") and outcome(r, cond))
            res[f"{cond}_vs_intact"] = {
                "lost_b": b, "gained_c": c, "p_exact": mcnemar_exact(b, c),
                "diff_pts": (res[f"acc_{cond}_pct"] or 0) - (res["acc_intact_pct"] or 0),
            }
        return res

    complete = [r for r in rows if all(outcome(r, c) is not None for c in CONDITIONS)]
    agree = n = 0
    for key, rec in states.items():
        for p in rec["passes"]:
            v = verdicts.get(f"{key}|p{p['pass']}")
            if v is None or p.get("correct") is None:
                continue
            agree += int(bool(p["correct"]) == v)
            n += 1
    report = {
        "protocol": "judge2deepseek-e2e-probe-deletion-v1",
        "rescored_run": "hosted primary" if args.state_subdir == "state" else "local open-weight anchor",
        "judge2_model": args.judge2_model,
        "n_passes_rescored": n,
        "pass_agreement_pct": 100 * agree / n if n else None,
        "n_complete_cases": len(complete),
        "pooled_judge2": block(complete),
        "per_dataset_judge2": {
            name: block([r for r in complete if r["dataset_name"] == name])
            for name in ("LoCoMo", "LongMemEval-S", "LongMemEval-M")
        },
        "api_key_persisted": False,
    }
    OUT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("n_passes_rescored", "pass_agreement_pct", "pooled_judge2")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
