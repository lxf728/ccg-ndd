#!/usr/bin/env python3
"""Second-judge re-scoring of the primary-chain end-to-end deletion-loss run.

Re-scores every stored reader answer of results/experiments/e2e_deletion_loss_v1
(hosted state) with the local Ministral-8B judge (the paper's open-stack
second judge family, which authored none of these answers), then recomputes
the headline contrasts under the second judge.  Requires the local judge
server of local_two_pass.py (port 8002); no hosted calls.
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import local_two_pass as ltp
from experiments import hosted_core as core

RUN = ROOT / "results/experiments/e2e_deletion_loss_v1"
OUT = RUN / "judge2local_report.json"
CONDITIONS = ("intact", "delete_diag", "delete_random")


def mcnemar_exact(b: int, c: int) -> float:
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(0, min(b, c) + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def main() -> int:
    rows = [json.loads(l) for l in (RUN / "contexts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    states = {}
    for sp in (RUN / "state").glob("*.json"):
        rec = json.loads(sp.read_text(encoding="utf-8"))
        if rec.get("status") == "ok":
            states[rec["key"]] = rec

    client = ltp.LocalClient(timeout=300, retries=4)
    units = []
    for key, rec in sorted(states.items()):
        pair_q = None
        for row in rows:
            if row["record_id"] == rec["record_id"] and row["qid"] == rec["qid"]:
                pair_q = row
                break
        for p in rec["passes"]:
            units.append((key, pair_q["question"], pair_q["gold"], p["pass"], p.get("reader_answer") or ""))

    verdicts: dict[tuple[str, int], bool | None] = {}

    def judge(unit):
        key, question, gold, pidx, answer = unit
        prompt = (core.JUDGE_PROMPT.replace("{question}", question)
                  .replace("{gold}", gold).replace("{answer}", answer))
        for _ in range(2):
            try:
                out = client.chat([{"role": "user", "content": prompt}], ltp.JUDGE_MODEL)
                return (key, pidx), core.parse_judge(out["content"])
            except Exception:
                continue
        return (key, pidx), None

    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        for k, v in ex.map(judge, units):
            verdicts[k] = v
            done += 1
            if done % 100 == 0 or done == len(units):
                print(f"judge2 e2e progress {done}/{len(units)}", flush=True)

    def two_pass(key):
        a, b = verdicts.get((key, 1)), verdicts.get((key, 2))
        if a is None or b is None:
            return None
        return a and b

    def outcome(pair, cond):
        h = pair["context_hashes"][cond]
        return two_pass(f"{pair['record_id']}|{pair['qid']}|{h[:16]}")

    headline = [p for p in rows if not p["is_abstention"] and all(outcome(p, c) is not None for c in CONDITIONS)]
    res = {}
    for cond in CONDITIONS:
        k = sum(bool(outcome(p, cond)) for p in headline)
        res[f"acc_{cond}_pct"] = 100 * k / len(headline)
    for cond in ("delete_diag", "delete_random"):
        b = sum(1 for p in headline if outcome(p, "intact") and not outcome(p, cond))
        c = sum(1 for p in headline if not outcome(p, "intact") and outcome(p, cond))
        res[f"{cond}_vs_intact"] = {"lost_b": b, "gained_c": c, "p_exact": mcnemar_exact(b, c),
                                    "diff_pts": res[f"acc_{cond}_pct"] - res["acc_intact_pct"]}
    # pass-level agreement with the run judge
    agree = n = 0
    for key, rec in states.items():
        for p in rec["passes"]:
            v = verdicts.get((key, p["pass"]))
            if v is None or p.get("correct") is None:
                continue
            agree += int(bool(p["correct"]) == v)
            n += 1
    report = {
        "protocol": "judge2local-e2e-deletion-loss-v1",
        "judge2_model": ltp.JUDGE_MODEL,
        "n_passes_rescored": n,
        "pass_agreement_pct": 100 * agree / n if n else None,
        "n_headline_pairs": len(headline),
        "headline_judge2": res,
        "api_key_persisted": False,
    }
    OUT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
