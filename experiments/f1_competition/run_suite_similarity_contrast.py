#!/usr/bin/env python3
"""Matched-budget similarity contrast on the 300-trap unified suite.

Every arm reuses the unified random-order protocol exactly: the frozen
per-trap permutation, reader gpt-4o-mini, judge gpt-5-nano, the two-pass
stability rule, and the target question only.  Arms differ solely in what the
six confuser slots contain; slot count, per-slot whitespace-token budget,
slot positions, the target record, and the fillers never change.

Six-slot arms (all six confuser slots swapped):
  confusers          the original near-twin confusers (re-run of the unified
                     no-edit arm; also a replication check of that run)
  placeholders       content-free ``x``-token placeholders at each slot budget
  unrelated_natural  real records from the natural LongMemEval/LoCoMo/L-M
                     frozen caches; certified to contain no four-digit year
                     and no contentful token of the question or gold
  unrelated_template same-template confuser records donated by *other*
                     clusters; certified speaker-disjoint, question-disjoint,
                     and gold-free (they still carry explicit year values)

Single-slot arms (only the first confuser slot in frozen order is real; the
other five confuser slots hold placeholders):
  single_confuser      that slot's original near-twin confuser
  single_unrelated     a certified natural donor at the same slot budget
  single_contradiction a deterministic template record that answers the
                       target question's own frame with the competing value
                       (same subject, same predicate, explicit year), i.e.
                       an explicit direct conflict with the evidence

The contradiction text is derived from the target question by rule-based
declarative conversion, stamped with the replaced slot's date, padded with a
fixed neutral tail, and truncated to the slot's exact token budget.  The
competing value is the first four-digit year of the displaced confuser (gold
plus one if that fails).  No model output enters arm construction.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import sys
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_prep import freeze_evidence_chain as freeze
from experiments import hosted_core as core

VERSION = "suite-similarity-contrast-v1"
MANIFEST = ROOT / "data_frozen/unified_suite/frozen_manifest.jsonl"
UNIFIED_PER_CASE = ROOT / "results/experiments/unified_random_order_suite/per_case.jsonl"
DEFAULT_OUT = ROOT / "results/experiments/suite_similarity_contrast"
SIX_SLOT_ARMS = ("confusers", "placeholders", "unrelated_natural", "unrelated_template")
SINGLE_SLOT_ARMS = ("single_confuser", "single_unrelated", "single_contradiction")
ARMS = SIX_SLOT_ARMS + SINGLE_SLOT_ARMS
NEUTRAL_TAIL = (
    "I keep meaning to write these notes more carefully so future me can follow them without "
    "guessing at what happened or when it took place, because the details fade faster than I expect."
)
STOPWORDS = {
    "the", "and", "that", "with", "this", "have", "from", "they", "their", "them",
    "what", "which", "when", "where", "your", "yours", "about", "into", "been",
    "were", "will", "would", "could", "should", "than", "then", "there", "here",
    "does", "just", "like", "some", "more", "most", "much", "many", "very", "year",
}
IRREGULAR_PAST = {
    "meet": "met", "go": "went", "get": "got", "buy": "bought", "begin": "began",
    "leave": "left", "quit": "quit", "sell": "sold", "win": "won", "take": "took",
    "run": "ran", "become": "became", "make": "made", "give": "gave", "find": "found",
    "hold": "held", "teach": "taught", "send": "sent", "ride": "rode", "grow": "grew",
    "fly": "flew", "swim": "swam", "sing": "sang", "write": "wrote", "read": "read",
    "break": "broke", "wear": "wore", "drive": "drove", "see": "saw", "do": "did",
    "ship": "shipped", "put": "put", "redo": "redid", "have": "had",
}
KNOWN_VERBS = set(IRREGULAR_PAST) | {
    "start", "switch", "adopt", "join", "move", "visit", "graduate", "marry", "sign",
    "launch", "open", "finish", "learn", "enroll", "retire", "found", "publish",
    "release", "play", "attend", "perform", "replace", "pass", "stay", "date",
    "travel", "volunteer", "audition", "compete", "intern", "transfer", "register",
    "subscribe", "upgrade", "downsize", "relocate", "remodel", "renovate", "paint",
    "plant", "record", "host", "organize", "celebrate", "propose", "book", "rent",
    "lease", "trade", "donate", "foster", "rescue", "train", "coach", "tutor",
    "die", "turn",
}


def past_tense(verb: str) -> str:
    lowered = verb.lower()
    if lowered in IRREGULAR_PAST:
        return IRREGULAR_PAST[lowered]
    if lowered.endswith("e"):
        return lowered + "d"
    if lowered.endswith("y") and len(lowered) > 2 and lowered[-2] not in "aeiou":
        return lowered[:-1] + "ied"
    return lowered + "ed"


YEAR_RE = re.compile(r"\b(19|20)\d\d\b")
QT_PREFIX = "What year did "
SPEAKER_RE = re.compile(r"^([^()]+?) \(on (\d{4}-\d{2}-\d{2})\):\s*(.*)$", re.DOTALL)


def content_tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-zA-Z]{4,}", text.lower())
        if token not in STOPWORDS
    }


def truncate_words(text: str, words: int) -> str:
    return " ".join(str(text).split()[:words])


def load_manifest() -> list[dict[str, Any]]:
    rows = freeze.read_jsonl(MANIFEST)
    if len(rows) != 300:
        raise RuntimeError(f"expected 300 traps, got {len(rows)}")
    return rows


def load_natural_pool() -> list[dict[str, str]]:
    donors = []
    for spec in freeze.DATASET_SPECS:
        seen = set()
        for cached in freeze.read_jsonl(spec["context"]):
            for row in cached.get("entries", []):
                eid = core.entry_id(row)
                if eid in seen:
                    continue
                seen.add(eid)
                donors.append({"donor_dataset": spec["dataset"], "entry_id": eid, "text": str(row.get("text", ""))})
    donors.sort(key=lambda row: (row["donor_dataset"], row["entry_id"]))
    return donors


def speaker_of(case: dict[str, Any]) -> str:
    target = next(row for row in case["raw_context"] if row["entry_id"] == case["target_id"])
    match = SPEAKER_RE.match(str(target["text"]))
    return match.group(1).strip() if match else ""


def slot_budget(row: dict[str, Any]) -> int:
    return max(1, len(str(row["text"]).split()))


def pick_natural_donor(
    pool: list[dict[str, str]], key: str, words: int, banned: set[str]
) -> dict[str, Any]:
    start = zlib.crc32(key.encode("utf-8")) % len(pool)
    for offset in range(len(pool)):
        donor = pool[(start + offset) % len(pool)]
        tokens = str(donor["text"]).split()
        if len(tokens) < words:
            continue
        truncated = " ".join(tokens[:words])
        if YEAR_RE.search(truncated):
            continue
        if content_tokens(truncated) & banned:
            continue
        return {"text": truncated, "donor_entry_id": donor["entry_id"], "donor_dataset": donor["donor_dataset"], "offset": offset}
    raise RuntimeError(f"no certified natural donor for {key}")


def pick_template_donor(
    manifest: list[dict[str, Any]],
    case: dict[str, Any],
    key: str,
    words: int,
    banned: set[str],
    gold: str,
    own_speaker: str,
) -> dict[str, Any]:
    pool = []
    for other in manifest:
        if other["cluster_id"] == case["cluster_id"]:
            continue
        for row in other["raw_context"]:
            if row["entry_id"] in set(other["confuser_ids"]):
                pool.append({"cluster_id": other["cluster_id"], "entry_id": row["entry_id"], "text": str(row["text"])})
    pool.sort(key=lambda row: row["entry_id"])
    start = zlib.crc32(key.encode("utf-8")) % len(pool)
    for offset in range(len(pool)):
        donor = pool[(start + offset) % len(pool)]
        tokens = str(donor["text"]).split()
        if len(tokens) < words:
            tokens = (str(donor["text"]) + " " + NEUTRAL_TAIL + " " + NEUTRAL_TAIL).split()
        if len(tokens) < words:
            continue
        fitted = " ".join(tokens[:words])
        match = SPEAKER_RE.match(fitted)
        donor_speaker = match.group(1).strip() if match else ""
        if not donor_speaker or donor_speaker == own_speaker:
            continue
        if gold and gold in fitted:
            continue
        if content_tokens(fitted) & banned:
            continue
        return {"text": fitted, "donor_entry_id": donor["entry_id"], "donor_cluster": donor["cluster_id"], "offset": offset}
    raise RuntimeError(f"no certified template donor for {key}")


def parse_target_question(question: str) -> tuple[str, str, str] | None:
    question = question.strip()
    if not question.startswith(QT_PREFIX) or not question.endswith("?"):
        return None
    tokens = question[len(QT_PREFIX):-1].split()
    for index in range(1, len(tokens)):
        if tokens[index].lower() in KNOWN_VERBS:
            subject = " ".join(tokens[:index])
            rest = " ".join(tokens[index + 1:])
            return subject, tokens[index], rest
    return None


def contradiction_text(case: dict[str, Any], slot_row: dict[str, Any]) -> dict[str, Any] | None:
    question = str(case["q_T"]["question"]).strip()
    gold = str(case["q_T"]["gold"]).strip()
    parsed = parse_target_question(question)
    if parsed is None:
        return None
    subject, verb, rest = parsed
    past = past_tense(verb)
    speaker = speaker_of(case)
    if not speaker:
        return None
    slot_match = SPEAKER_RE.match(str(slot_row["text"]))
    slot_date = slot_match.group(2) if slot_match else str(slot_row.get("date", ""))
    slot_body = slot_match.group(3) if slot_match else str(slot_row["text"])
    alt = next((m.group(0) for m in YEAR_RE.finditer(slot_body) if m.group(0) != gold), None)
    if alt is None:
        try:
            alt = str(int(gold) + 1)
        except ValueError:
            return None
    rest_text = f" {rest}" if rest else ""
    if subject == speaker:
        clause = f"I {past}{rest_text} in {alt}"
    elif subject.startswith(speaker + "'s "):
        clause = f"my {subject[len(speaker) + 3:]} {past}{rest_text} in {alt}"
    else:
        clause = f"{subject} {past}{rest_text} in {alt}"
    core_text = f"{speaker} (on {slot_date}): Correction: {clause}, not any other year."
    words = slot_budget(slot_row)
    if len(core_text.split()) > words:
        core_text = f"{speaker} (on {slot_date}): Correction: {clause}."
    if len(core_text.split()) > words:
        return None
    tokens = (core_text + " " + NEUTRAL_TAIL + " " + NEUTRAL_TAIL).split()
    if len(tokens) < words:
        return None
    return {"text": " ".join(tokens[:words]), "alt_year": alt, "slot_date": slot_date, "clause": clause}


def build_arm(
    arm: str,
    case: dict[str, Any],
    natural_pool: list[dict[str, str]],
    manifest: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    question = str(case["q_T"]["question"])
    gold = str(case["q_T"]["gold"])
    banned = content_tokens(question) | content_tokens(gold)
    own_speaker = speaker_of(case)
    confuser_ids = set(map(str, case["confuser_ids"]))
    first_confuser = next(
        (entry_id for entry_id in case["order"] if entry_id in confuser_ids), None
    )
    meta: dict[str, Any] = {"first_confuser": first_confuser}
    entries = []
    for row in case["raw_context"]:
        row = dict(row)
        eid = str(row["entry_id"])
        if eid in confuser_ids:
            words = slot_budget(row)
            is_first = eid == first_confuser
            if arm == "confusers":
                pass
            elif arm == "placeholders":
                row["text"] = " ".join(["x"] * words)
            elif arm == "unrelated_natural":
                donor = pick_natural_donor(natural_pool, f"{case['cluster_id']}|{eid}", words, banned)
                row["text"] = donor["text"]
                meta.setdefault("donors", []).append({"slot": eid, **{k: v for k, v in donor.items() if k != "text"}})
            elif arm == "unrelated_template":
                donor = pick_template_donor(manifest, case, f"{case['cluster_id']}|{eid}", words, banned, gold, own_speaker)
                row["text"] = donor["text"]
                meta.setdefault("donors", []).append({"slot": eid, **{k: v for k, v in donor.items() if k != "text"}})
            elif arm == "single_confuser":
                if not is_first:
                    row["text"] = " ".join(["x"] * words)
            elif arm == "single_unrelated":
                if is_first:
                    donor = pick_natural_donor(natural_pool, f"{case['cluster_id']}|{eid}|single", words, banned)
                    row["text"] = donor["text"]
                    meta.setdefault("donors", []).append({"slot": eid, **{k: v for k, v in donor.items() if k != "text"}})
                else:
                    row["text"] = " ".join(["x"] * words)
            elif arm == "single_contradiction":
                if is_first:
                    made = contradiction_text(case, row)
                    if made is None:
                        raise SkipCase(f"no deterministic contradiction for {case['cluster_id']}")
                    row["text"] = made["text"]
                    meta["contradiction"] = {k: v for k, v in made.items() if k != "text"}
                else:
                    row["text"] = " ".join(["x"] * words)
            else:
                raise RuntimeError(arm)
        entries.append(row)
    return entries, meta


class SkipCase(RuntimeError):
    pass


def protocol_hash(args: argparse.Namespace, manifest_hash: str) -> str:
    return core.sha256_text(
        core.canonical_json(
            {
                "version": VERSION,
                "manifest_sha256": manifest_hash,
                "arms": ARMS,
                "reader": args.reader_model,
                "judge": args.judge_model,
                "reader_system": core.READER_SYS,
                "reader_user": core.READER_USR,
                "judge_prompt": core.JUDGE_PROMPT,
                "passes": 2,
                "neutral_token": "x",
                "neutral_tail": NEUTRAL_TAIL,
                "donor_rule": "CRC32-stable start over sorted pools, exact slot word budget, lexical certification",
            }
        )
    )


def execute_case(case, natural_pool, manifest, client, args, state_dir, proto_hash):
    cid = case["cluster_id"]
    path = state_dir / f"{core.sha256_text(cid)}.json"
    state = core.load_case_state(path)
    if state is None:
        state = {
            "cluster_id": cid,
            "group": case["group"],
            "protocol_version": VERSION,
            "protocol_hash": proto_hash,
            "order_hash": case["order_hash"],
            "question": case["q_T"]["question"],
            "gold": case["q_T"]["gold"],
            "arms": {},
            "status": "pending",
        }
        core.atomic_write_json(path, state)
    elif state.get("protocol_hash") != proto_hash:
        raise RuntimeError(f"resume protocol mismatch: {cid}")
    for arm in ARMS:
        existing = state["arms"].get(arm, {})
        if existing.get("status") in ("ok", "skipped"):
            continue
        try:
            entries, meta = build_arm(arm, case, natural_pool, manifest)
        except SkipCase as exc:
            state["arms"][arm] = {"status": "skipped", "reason": str(exc)}
            core.atomic_write_json(path, state)
            continue
        result = core.run_reader_judge_arm(case["q_T"]["question"], case["q_T"]["gold"], entries, client, args)
        result["build_meta"] = meta
        state["arms"][arm] = result
        core.atomic_write_json(path, state)
    state["status"] = (
        "complete"
        if all(state["arms"].get(arm, {}).get("status") in ("ok", "skipped") for arm in ARMS)
        else "partial"
    )
    core.atomic_write_json(path, state)
    return state


def exact_mcnemar(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    n10 = sum(a and not b for a, b in pairs)
    n01 = sum((not a) and b for a, b in pairs)
    n = n10 + n01
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(n10, n01) + 1)) / (2**n))
    return {"n": len(pairs), "n10": n10, "n01": n01, "p_exact": p}


def add_holm(tests: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    order = sorted(tests, key=lambda name: float(tests[name]["p_exact"]))
    running = 0.0
    adjusted = {}
    for rank, name in enumerate(order):
        candidate = min(1.0, (len(order) - rank) * float(tests[name]["p_exact"]))
        running = max(running, candidate)
        adjusted[name] = running
    return {name: {**test, "p_holm": adjusted[name], "holm_family_size": len(order)} for name, test in tests.items()}


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    z = 1.959963984540054
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [center - half, center + half]


def year_readout(state: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """For each arm, where do wrong answers' years come from?"""
    gold = str(case["q_T"]["gold"])
    confuser_years = set()
    for row in case["raw_context"]:
        if str(row["entry_id"]) in set(map(str, case["confuser_ids"])):
            match = SPEAKER_RE.match(str(row["text"]))
            body = match.group(3) if match else str(row["text"])
            confuser_years.update(m.group(0) for m in YEAR_RE.finditer(body))
    confuser_years.discard(gold)
    out = {}
    for arm, result in state["arms"].items():
        if result.get("status") != "ok" or result.get("correct") is not False:
            continue
        answers = " || ".join(str(p.get("reader_answer", "")) for p in result.get("passes", []))
        years = {m.group(0) for m in YEAR_RE.finditer(answers)}
        alt = state["arms"].get("single_contradiction", {}).get("build_meta", {}).get("contradiction", {}).get("alt_year")
        out[arm] = {
            "wrong_answer_years": sorted(years),
            "contains_confuser_year": bool(years & confuser_years),
            "contains_gold": gold in years,
            "contains_contradiction_alt": bool(alt and alt in years),
        }
    return out


def summarize(rows, cases, args, proto_hash, manifest_hash):
    by_case = {case["cluster_id"]: case for case in cases}
    arm_stats = {}
    for arm in ARMS:
        values = [bool(row["arms"][arm]["correct"]) for row in rows if row["arms"].get(arm, {}).get("status") == "ok"]
        arm_stats[arm] = {
            "n": len(values),
            "correct": sum(values),
            "accuracy": (sum(values) / len(values)) if values else None,
            "wilson95": wilson(sum(values), len(values)) if values else None,
            "skipped": sum(1 for row in rows if row["arms"].get(arm, {}).get("status") == "skipped"),
        }

    def pairs(left, right):
        result = []
        for row in rows:
            a, b = row["arms"].get(left, {}), row["arms"].get(right, {})
            if a.get("status") == "ok" and b.get("status") == "ok":
                result.append((bool(a["correct"]), bool(b["correct"])))
        return result

    family = {
        "confusers_vs_unrelated_natural": exact_mcnemar(pairs("confusers", "unrelated_natural")),
        "confusers_vs_unrelated_template": exact_mcnemar(pairs("confusers", "unrelated_template")),
        "confusers_vs_placeholders": exact_mcnemar(pairs("confusers", "placeholders")),
        "single_confuser_vs_single_unrelated": exact_mcnemar(pairs("single_confuser", "single_unrelated")),
        "single_confuser_vs_single_contradiction": exact_mcnemar(pairs("single_confuser", "single_contradiction")),
    }
    family = add_holm(family)
    secondary = {
        "unrelated_natural_vs_placeholders": exact_mcnemar(pairs("unrelated_natural", "placeholders")),
        "unrelated_template_vs_placeholders": exact_mcnemar(pairs("unrelated_template", "placeholders")),
        "unrelated_template_vs_unrelated_natural": exact_mcnemar(pairs("unrelated_template", "unrelated_natural")),
        "single_contradiction_vs_placeholders": exact_mcnemar(pairs("single_contradiction", "placeholders")),
        "single_confuser_vs_confusers": exact_mcnemar(pairs("single_confuser", "confusers")),
    }

    # Replication check against the stored unified no-edit arm.
    unified = {}
    if UNIFIED_PER_CASE.exists():
        for row in freeze.read_jsonl(UNIFIED_PER_CASE):
            arm = row.get("arms", {}).get("no_edit", {}).get("q_T", {})
            if arm.get("status") == "ok":
                unified[row["cluster_id"]] = bool(arm["correct"])
    replication_pairs = [
        (unified[row["cluster_id"]], bool(row["arms"]["confusers"]["correct"]))
        for row in rows
        if row["cluster_id"] in unified and row["arms"].get("confusers", {}).get("status") == "ok"
    ]
    replication = {
        "n": len(replication_pairs),
        "agree": sum(a == b for a, b in replication_pairs),
        "unified_accuracy": (sum(a for a, _ in replication_pairs) / len(replication_pairs)) if replication_pairs else None,
        "rerun_accuracy": (sum(b for _, b in replication_pairs) / len(replication_pairs)) if replication_pairs else None,
        "mcnemar": exact_mcnemar(replication_pairs),
    }

    substitution = defaultdict(lambda: {"wrong": 0, "confuser_year": 0, "contradiction_alt": 0})
    for row in rows:
        case = by_case[row["cluster_id"]]
        readout = year_readout(row, case)
        for arm, values in readout.items():
            substitution[arm]["wrong"] += 1
            substitution[arm]["confuser_year"] += int(values["contains_confuser_year"])
            substitution[arm]["contradiction_alt"] += int(values["contains_contradiction_alt"])

    return {
        "protocol_version": VERSION,
        "protocol_hash": proto_hash,
        "manifest_sha256": manifest_hash,
        "models": {"reader": args.reader_model, "judge": args.judge_model},
        "n_cases": len(rows),
        "n_complete": sum(row.get("status") == "complete" for row in rows),
        "arm_accuracy": arm_stats,
        "primary_family_holm": family,
        "secondary_descriptive": secondary,
        "unified_no_edit_replication": replication,
        "wrong_answer_value_source": {arm: dict(v) for arm, v in substitution.items()},
        "api_key_persisted": False,
    }


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--verify-render", action="store_true")
    value.add_argument("--summarize-only", action="store_true")
    value.add_argument("--out", type=Path, default=DEFAULT_OUT)
    value.add_argument("--workers", type=int, default=12)
    value.add_argument("--seed", type=int, default=13)
    value.add_argument("--reader-model", default="gpt-4o-mini")
    value.add_argument("--judge-model", default="gpt-5-nano")
    value.add_argument("--judge-attempts", type=int, default=2)
    value.add_argument("--network-retries", type=int, default=6)
    value.add_argument("--timeout", type=int, default=150)
    value.add_argument("--base-url", default=core.DEFAULT_BASE_URL)
    value.add_argument("--proxy", default=os.environ.get("https_proxy") or "")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    cases = load_manifest()
    manifest_hash = core.sha256_text(MANIFEST.read_text(encoding="utf-8"))
    natural_pool = load_natural_pool()
    proto_hash = protocol_hash(args, manifest_hash)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.verify_render:
        unified_hash = {}
        for row in freeze.read_jsonl(UNIFIED_PER_CASE):
            arm = row.get("arms", {}).get("no_edit", {}).get("q_T", {})
            if arm.get("context_hash"):
                unified_hash[row["cluster_id"]] = arm["context_hash"]
        checked = matched = 0
        skip = {arm: 0 for arm in ARMS}
        budget_exact = budget_total = 0
        for case in cases:
            for arm in ARMS:
                try:
                    entries, _ = build_arm(arm, case, natural_pool, cases)
                except SkipCase:
                    skip[arm] += 1
                    continue
                for original, built in zip(case["raw_context"], entries):
                    budget_total += 1
                    if len(str(built["text"]).split()) == slot_budget(original):
                        budget_exact += 1
                if arm == "confusers" and case["cluster_id"] in unified_hash:
                    checked += 1
                    if core.context_hash(entries) == unified_hash[case["cluster_id"]]:
                        matched += 1
        report = {
            "unified_no_edit_hash_checked": checked,
            "unified_no_edit_hash_matched": matched,
            "slot_budget_exact": budget_exact,
            "slot_budget_total": budget_total,
            "skipped_per_arm": skip,
        }
        core.atomic_write_json(args.out / "render_verification.json", report)
        print(json.dumps(report, indent=2))
        return 0 if checked == matched else 1
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required")
    state_dir = args.out / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        rows = [core.load_case_state(state_dir / f"{core.sha256_text(case['cluster_id'])}.json") for case in cases]
        materialized = [row for row in rows if row is not None]
    else:
        client = core.ChatClient(args)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(execute_case, case, natural_pool, cases, client, args, state_dir, proto_hash)
                for case in cases
            ]
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                future.result()
                if index % 20 == 0 or index == len(futures):
                    core.log(f"suite-similarity progress {index}/{len(futures)}")
        rows = [core.load_case_state(state_dir / f"{core.sha256_text(case['cluster_id'])}.json") for case in cases]
        materialized = [row for row in rows if row is not None]
    core.atomic_write_text(
        args.out / "per_case.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in materialized),
    )
    report = summarize(materialized, cases, args, proto_hash, manifest_hash)
    core.atomic_write_json(args.out / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["n_complete"] == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
