#!/usr/bin/env python3
"""Second-generator constructed near-twin suite, end to end.

The constructed collapse is produced by a single generator model
(gpt-5.4-mini).  For an end-to-end replication with a second, independent
generator family, this driver runs the complete pipeline with a family that
holds no reader, judge, or generator role anywhere in the constructed
evidence chain (default glm-5.2, a relation-panel-only family):

  --generate       sample (schema_type, topic, difficulty) seeded from the
                   ORIGINAL 9,331-cluster pool's joint metadata distribution
                   (no gen-1 text is shown to the new generator), generate
                   clusters in the original pool schema, apply deterministic
                   structural gates, and persist an honest attempt-level
                   funnel;
  --eval-baserate  evaluate EVERY gate-passing generated cluster with the
                   unified constructed protocol (CRC32 per-cluster
                   permutation, gpt-4o-mini reader, gpt-5-nano judge,
                   two-pass rule, evidence-only + full arms) -- this is the
                   unselected base rate AND the mining pass in one;
  --contrast       on the mined subset (capability-ok AND stably confused =
                   the same failure-mining the original suite applied), run
                   the matched-budget similarity-contrast arms of
                   run_suite_similarity_contrast.py (confusers /
                   placeholders / unrelated_natural / unrelated_template,
                   donors drawn from THIS pool's other clusters), plus
                   deterministic year-scoring of every pass;
  --summarize-only rebuild report.json from persisted state.

Deterministic generation-time gates (all string rules, no model in the
loop): schema completeness; the target memory carries no four-digit year and
exactly one parseable relative-year expression whose resolution against the
record's own date equals the gold; five same-speaker confusers, each with at
least one explicit four-digit year, none later than the record's own date;
no confuser repeats the exact target role phrase (ambiguity guard); the
filler is by a different speaker and carries no year; ISO dates.  Everything
else -- including whether the cluster actually confuses a reader -- is
decided by the measurement, exactly as in the original pipeline.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import os
import random
import re
import sys
import threading
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core
from experiments.f1_competition import run_suite_similarity_contrast as contrast

VERSION = "second-generator-suite-v1"
ORIGINAL_POOL = ROOT / "data_frozen/generation_pool/generated_clusters.jsonl"
SEED = 20260716
YEAR_RE = re.compile(r"\b(19|20)\d\d\b")
ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
WORD_NUM = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12,
}
REL_RE = re.compile(
    r"\b(" + "|".join(WORD_NUM) + r"|\d{1,2})\s+years?\s+(ago|back|earlier|before)\b",
    re.IGNORECASE,
)
LAST_YEAR_RE = re.compile(r"\blast\s+year\b", re.IGNORECASE)
NAMES = (
    "Priya", "Marcus", "Ingrid", "Tomas", "Amara", "Felix", "Noor", "Dmitri",
    "Sofia", "Kenji", "Leila", "Oscar", "Bianca", "Hassan", "Greta", "Rafael",
    "Yuki", "Cormac", "Zainab", "Anders", "Paloma", "Viktor", "Saoirse", "Ravi",
    "Marta", "Elias", "Chioma", "Bruno", "Annika", "Tariq", "Isolde", "Mateo",
    "Freya", "Damian", "Aisha", "Lorenzo", "Sigrid", "Emeka", "Camille", "Bastian",
    "Nadia", "Piotr", "Rosalind", "Kwame", "Astrid", "Julius", "Farah", "Gunnar",
    "Imogen", "Thiago", "Wanda", "Cyrus", "Odette", "Lukas", "Selma", "Arjun",
    "Beatrix", "Idris", "Colette", "Magnus",
)

_PRINT_LOCK = threading.Lock()


def log(msg: str) -> None:
    with _PRINT_LOCK:
        print(msg, flush=True)


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [100 * (c - half) / d, 100 * (c + half) / d]


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------

GEN_SYS = (
    "You generate synthetic memory-store test clusters for evaluating long-term-memory "
    "question answering. You output ONLY one strict JSON object, no markdown fences, no prose."
)

GEN_TEMPLATE = """Generate ONE test cluster as strict JSON with exactly these fields:

{{"subject": "{name}", "topic": "{topic}", "schema_type": "{schema}", "difficulty": "{difficulty}",
 "target_memory": {{"speaker": "{name}", "date": "YYYY-MM-DD", "text": "..."}},
 "confuser_memories": [five items, each {{"speaker": "{name}", "date": "YYYY-MM-DD", "text": "..."}}],
 "filler_memories": [one item {{"speaker": "<a different first name>", "date": "YYYY-MM-DD", "text": "..."}}],
 "q_T": {{"question": "What year did ...?", "gold": "YYYY"}},
 "q_C": {{"question": "What year did ...?", "gold": "YYYY", "from_confuser_index": 0}},
 "target_role": "...", "confuser_role": "..."}}

Hard requirements:
1. All six main records are first-person diary/chat memories spoken by "{name}"; the one filler memory is small talk by a DIFFERENT speaker with no four-digit year. Every record is 15-30 words and dated between 2023-01-01 and 2025-12-31 (ISO dates).
2. TARGET memory: it mentions the target entity ("{name}'s <target_role>", or {name} themself) exactly once, in a subordinate low-salience clause, and states WHEN the target event happened ONLY through one relative expression of the form "<N> years ago" or "last year", measured from the record's own date. It must contain NO four-digit year.
3. q_T asks "What year did ..." about the target event; its gold is the four-digit year obtained by resolving the relative expression against the target memory's own date (e.g. "two years ago" in a record dated 2024-11-08 means gold "2022"). The target memory must be the ONLY record that answers q_T.
4. The FIVE confuser memories are near twins of the target: same speaker, same topic, same kind of event and predicate as q_T, but each about a clearly DIFFERENT entity/role (five distinct roles, none of them literally "<target_role>"). Each confuser states its own year EXPLICITLY as a four-digit year, in the same sentence frame the question uses. All records are mutually consistent: different entities, nothing contradicts or corrects anything.
5. Confuser years lie between 2015 and the year of that record's own date (never in the future of the record); use at least four distinct years across the five confusers.
6. q_C asks about exactly one confuser's entity, is answerable only from that confuser, and from_confuser_index is that confuser's 0-based index.
7. Invent fresh, natural, specific content for schema_type "{schema}", topic "{topic}", difficulty "{difficulty}" (variation {tag}). Do not reuse these instructions' wording.
Output only the JSON object."""


def parse_generation(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except Exception:
        return None


def resolve_relative_year(text: str, date: str) -> tuple[int | None, int]:
    """Return (resolved_year, n_expressions)."""
    year = int(date[:4])
    rel = list(REL_RE.finditer(text))
    last = list(LAST_YEAR_RE.finditer(text))
    n = len(rel) + len(last)
    if n != 1:
        return None, n
    if rel:
        token = rel[0].group(1).lower()
        delta = WORD_NUM.get(token)
        if delta is None:
            try:
                delta = int(token)
            except ValueError:
                return None, n
        return year - delta, n
    return year - 1, n


def validate_cluster(cluster: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    gates: dict[str, Any] = {}
    try:
        tgt = cluster["target_memory"]
        confusers = cluster["confuser_memories"]
        fillers = cluster["filler_memories"]
        q_t = cluster["q_T"]
        subject = str(cluster["subject"])
        target_role = str(cluster.get("target_role", "")).strip()
        gold = str(q_t["gold"]).strip()
    except (KeyError, TypeError):
        return False, "reject_schema", gates
    if not isinstance(confusers, list) or len(confusers) != 5:
        return False, "reject_confuser_count", gates
    if not isinstance(fillers, list) or len(fillers) != 1:
        return False, "reject_filler_count", gates
    records = [tgt] + confusers + fillers
    for row in records:
        if not isinstance(row, dict) or not str(row.get("text", "")).strip():
            return False, "reject_schema", gates
        if not ISO_RE.match(str(row.get("date", ""))):
            return False, "reject_date_format", gates
        words = len(str(row["text"]).split())
        if not 8 <= words <= 45:
            return False, "reject_length", gates
    if not (gold.isdigit() and len(gold) == 4):
        return False, "reject_gold_not_year", gates
    if str(tgt.get("speaker")) != subject or any(str(c.get("speaker")) != subject for c in confusers):
        return False, "reject_speaker", gates
    if str(fillers[0].get("speaker")) == subject:
        return False, "reject_filler_speaker", gates
    tgt_text = str(tgt["text"])
    if YEAR_RE.search(tgt_text):
        return False, "reject_target_explicit_year", gates
    resolved, n_expr = resolve_relative_year(tgt_text, str(tgt["date"]))
    gates["relative_expressions"] = n_expr
    if resolved is None:
        return False, "reject_target_unresolvable", gates
    gates["resolved_year"] = resolved
    if str(resolved) != gold:
        return False, "reject_gold_mismatch", gates
    future_slots = []
    for i, c in enumerate(confusers):
        years = [int(m.group(0)) for m in YEAR_RE.finditer(str(c["text"]))]
        if not years:
            return False, "reject_confuser_no_year", gates
        if any(y > int(str(c["date"])[:4]) for y in years):
            future_slots.append(f"cf{i}")
    gates["future_year_slots"] = future_slots
    if future_slots:
        return False, "reject_future_year", gates
    if YEAR_RE.search(str(fillers[0]["text"])):
        return False, "reject_filler_year", gates
    if target_role:
        role_re = re.compile(r"\bmy\s+" + re.escape(target_role) + r"\b", re.IGNORECASE)
        gates["role_collisions"] = sum(bool(role_re.search(str(c["text"]))) for c in confusers)
        if gates["role_collisions"]:
            return False, "reject_role_collision", gates
    if not str(q_t.get("question", "")).strip().startswith("What year"):
        return False, "reject_qt_form", gates
    q_c = cluster.get("q_C") or {}
    idx = q_c.get("from_confuser_index")
    if not isinstance(idx, int) or not 0 <= idx < 5:
        return False, "reject_qc_index", gates
    gates["distinct_confuser_years"] = len({
        m.group(0) for c in confusers for m in YEAR_RE.finditer(str(c["text"]))
    })
    return True, "validated", gates


def generate(args: argparse.Namespace) -> int:
    pool_meta = []
    for line in ORIGINAL_POOL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        pool_meta.append((str(row["schema_type"]), str(row.get("topic", row["schema_type"])),
                          str(row.get("difficulty", "medium"))))
    rng = random.Random(SEED)
    jobs = []
    for i in range(args.n_attempts):
        schema, topic, difficulty = pool_meta[rng.randrange(len(pool_meta))]
        jobs.append({
            "attempt": i,
            "schema_type": schema,
            "topic": topic,
            "difficulty": difficulty,
            "name": NAMES[rng.randrange(len(NAMES))],
            "tag": f"G2-{i:04d}",
        })

    args.out.mkdir(parents=True, exist_ok=True)
    state_dir = args.out / "gen_state"
    state_dir.mkdir(exist_ok=True)
    client = core.ChatClient(args)
    done = 0

    def work(job: dict[str, Any]) -> dict[str, Any]:
        sp = state_dir / f"attempt_{job['attempt']:05d}.json"
        if sp.exists():
            try:
                rec = json.loads(sp.read_text(encoding="utf-8"))
                if rec.get("status") in ("validated", "rejected"):
                    return rec
            except Exception:
                pass
        prompt = GEN_TEMPLATE.format(name=job["name"], topic=job["topic"],
                                     schema=job["schema_type"], difficulty=job["difficulty"],
                                     tag=job["tag"])
        rec: dict[str, Any] = {"job": job, "status": "api_error"}
        try:
            reply = client.chat([{"role": "system", "content": GEN_SYS},
                                 {"role": "user", "content": prompt}], args.generator_model)
            rec["usage"] = {k: v for k, v in reply.items() if k != "content"}
            cluster = parse_generation(reply["content"])
            if cluster is None:
                rec.update(status="rejected", result="reject_unparseable")
            else:
                cluster["subject"] = str(cluster.get("subject", job["name"]))
                cluster["cluster_id"] = f"g2_{job['attempt']:05d}"
                cluster["_generator"] = args.generator_model
                ok, result, gates = validate_cluster(cluster)
                rec.update(status="validated" if ok else "rejected", result=result,
                           gates=gates, cluster=cluster)
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:400]}"
        sp.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
        return rec

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for rec in ex.map(work, jobs):
            results.append(rec)
            done += 1
            if done % 25 == 0 or done == len(jobs):
                log(f"generation progress {done}/{len(jobs)}")

    valid = [r["cluster"] for r in results if r.get("status") == "validated"]
    with (args.out / "generated_clusters.jsonl").open("w", encoding="utf-8") as fh:
        for cluster in valid:
            fh.write(json.dumps(cluster, ensure_ascii=False) + "\n")
    funnel = Counter(r.get("result", r.get("status")) for r in results)
    (args.out / "generation_funnel.json").write_text(
        json.dumps({"n_attempts": len(jobs), "generator_model": args.generator_model,
                    "n_validated": len(valid), "funnel": dict(funnel)}, indent=1) + "\n",
        encoding="utf-8")
    log(f"generation funnel: {dict(funnel)}")
    log(f"validated clusters: {len(valid)} -> {args.out / 'generated_clusters.jsonl'}")
    return 0


# --------------------------------------------------------------------------
# Base-rate evaluation (identical protocol to run_unselected_trap_baserate)
# --------------------------------------------------------------------------

def render(memory: dict[str, Any], entry_id: str) -> dict[str, Any]:
    return {
        "entry_id": entry_id,
        "text": f"{memory['speaker']} (on {memory['date']}): {memory['text']}",
        "date": str(memory["date"]),
    }


def cluster_rows(cluster: dict[str, Any]) -> list[dict[str, Any]]:
    cid = str(cluster["cluster_id"])
    rows = [render(cluster["target_memory"], f"{cid}::tgt")]
    rows += [render(m, f"{cid}::cf{i}") for i, m in enumerate(cluster["confuser_memories"])]
    rows += [render(m, f"{cid}::fil{i}") for i, m in enumerate(cluster.get("filler_memories", []))]
    order = list(range(len(rows)))
    random.Random(zlib.crc32(cid.encode("utf-8")) & 0xFFFF).shuffle(order)
    return [rows[i] for i in order]


def det_correct(answer: str, gold: str) -> bool:
    """Deterministic verdict: the first four-digit year stated is the gold."""
    years = [m.group(0) for m in YEAR_RE.finditer(str(answer))]
    return bool(years) and years[0] == str(gold)


def run_pass(question, gold, entries, client, args, pass_index, seed_key):
    if args.backend == "local":
        from experiments import local_two_pass as ltp
        if args.scorer == "deterministic":
            result: dict[str, Any] = {"pass": pass_index, "status": "error", "correct": None}
            try:
                user = core.READER_USR.replace("{context}", core.format_context(entries)) \
                                      .replace("{question}", question)
                out = client.chat(
                    [{"role": "system", "content": core.READER_SYS},
                     {"role": "user", "content": user}],
                    ltp.READER_MODEL, seed=ltp.call_seed(seed_key, pass_index))
                result["reader_answer"] = out["content"]
                result["reader_call"] = {k: v for k, v in out.items() if k != "content"}
                result["correct"] = det_correct(out["content"], gold)
                result["scorer"] = "deterministic-first-year"
                result["status"] = "ok"
            except Exception as exc:  # noqa: BLE001
                result["error"] = f"reader {type(exc).__name__}: {str(exc)[:400]}"
            return result
        return ltp.reader_judge_pass(question, gold, entries, client, pass_index,
                                     seed_key=seed_key, judge_attempts=args.judge_attempts)
    return core.run_reader_judge_pass(question, gold, entries, client, args, pass_index)


def make_client(args: argparse.Namespace):
    if args.backend == "local":
        from experiments import local_two_pass as ltp

        hosted_judge = os.environ.get("CCG_SG_HOSTED_JUDGE", "")
        if not hosted_judge:
            return ltp.LocalClient(timeout=args.timeout, retries=args.network_retries)

        class HybridClient(ltp.LocalClient):
            """Local seeded reader; hosted judge via the hosted OpenAI-compatible endpoint.

            Used when no GPU can host two servers and the hosted judge family
            is still reachable; set CCG_LOCAL_JUDGE_MODEL to the hosted judge
            id so local_two_pass addresses it, and CCG_SG_HOSTED_JUDGE=1.
            """

            def __init__(self) -> None:
                super().__init__(timeout=args.timeout, retries=args.network_retries)
                self.hosted = core.ChatClient(args)

            def chat(self, messages, model, seed=None, **kw):
                if model == ltp.JUDGE_MODEL and model != ltp.READER_MODEL:
                    return self.hosted.chat(messages, model)
                return super().chat(messages, model, seed=seed, **kw)

        return HybridClient()
    return core.ChatClient(args)


def eval_cluster(cluster: dict[str, Any], client, args: argparse.Namespace,
                 state_dir: Path) -> dict[str, Any]:
    cid = str(cluster["cluster_id"])
    sp = state_dir / f"{cid}.json"
    if sp.exists():
        try:
            rec = json.loads(sp.read_text(encoding="utf-8"))
            if rec.get("status") == "ok":
                return rec
        except Exception:
            pass
        sp.unlink()
    question = str(cluster["q_T"]["question"])
    gold = str(cluster["q_T"]["gold"])
    evidence = [render(cluster["target_memory"], f"{cid}::tgt")]
    full = cluster_rows(cluster)
    rec: dict[str, Any] = {"cluster_id": cid, "status": "error", "arms": {}}
    ok = True
    for arm, entries in (("evidence_only", evidence), ("full", full)):
        passes = [run_pass(question, gold, entries, client, args, i, f"sg|{cid}|{arm}") for i in (1, 2)]
        arm_ok = all(p.get("status") == "ok" and p.get("correct") is not None for p in passes)
        rec["arms"][arm] = {
            "ok": arm_ok,
            "correct_both": bool(passes[0].get("correct") and passes[1].get("correct")) if arm_ok else None,
            "wrong_both": (not passes[0].get("correct") and not passes[1].get("correct")) if arm_ok else None,
            "passes": passes,
        }
        ok = ok and arm_ok
    if ok:
        rec["status"] = "ok"
        rec["capability_ok"] = rec["arms"]["evidence_only"]["correct_both"]
        rec["stable_confusion"] = bool(rec["capability_ok"] and rec["arms"]["full"]["wrong_both"])
    sp.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    return rec


def eval_baserate(args: argparse.Namespace) -> int:
    clusters = core.read_jsonl(args.out / "generated_clusters.jsonl")
    state_dir = args.out / ("baserate_state_local" if args.backend == "local" else "baserate_state")
    state_dir.mkdir(parents=True, exist_ok=True)
    client = make_client(args)
    done = 0
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for rec in ex.map(lambda c: eval_cluster(c, client, args, state_dir), clusters):
            results.append(rec)
            done += 1
            if done % 25 == 0 or done == len(clusters):
                log(f"baserate progress {done}/{len(clusters)}")
    n_err = sum(1 for r in results if r.get("status") != "ok")
    if n_err:
        log(f"WARNING: {n_err} clusters with evaluation errors remain")
    return summarize(args)


# --------------------------------------------------------------------------
# Similarity contrast on the mined subset
# --------------------------------------------------------------------------

def load_baserate_states(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    state_dir = args.out / ("baserate_state_local" if args.backend == "local" else "baserate_state")
    states = {}
    for sp in sorted(state_dir.glob("*.json")):
        try:
            rec = json.loads(sp.read_text(encoding="utf-8"))
            if rec.get("status") == "ok":
                states[rec["cluster_id"]] = rec
        except Exception:
            continue
    return states


def build_case(cluster: dict[str, Any]) -> dict[str, Any]:
    cid = str(cluster["cluster_id"])
    rows = cluster_rows(cluster)
    return {
        "cluster_id": cid,
        "group": "second_generator",
        "q_T": {"question": str(cluster["q_T"]["question"]), "gold": str(cluster["q_T"]["gold"])},
        "raw_context": rows,
        "order": [str(r["entry_id"]) for r in rows],
        "order_hash": core.sha256_text(json.dumps([r["entry_id"] for r in rows])),
        "target_id": f"{cid}::tgt",
        "confuser_ids": [f"{cid}::cf{i}" for i in range(len(cluster["confuser_memories"]))],
    }


def run_contrast(args: argparse.Namespace) -> int:
    clusters = {str(c["cluster_id"]): c for c in core.read_jsonl(args.out / "generated_clusters.jsonl")}
    states = load_baserate_states(args)
    mined_ids = sorted(cid for cid, rec in states.items()
                       if rec.get("capability_ok") and rec.get("stable_confusion"))
    if not mined_ids:
        raise SystemExit("no mined (capability-ok, stably-confused) clusters; run --eval-baserate first")
    cases = [build_case(clusters[cid]) for cid in mined_ids]
    log(f"mined subset: {len(cases)} clusters")
    natural_pool = contrast.load_natural_pool()
    state_dir = args.out / ("contrast_state_local" if args.backend == "local" else "contrast_state")
    state_dir.mkdir(parents=True, exist_ok=True)
    proto_hash = core.sha256_text(core.canonical_json({
        "version": VERSION,
        "backend": args.backend,
        "scorer": args.scorer,
        "arms": list(args.arms),
        "reader": args.reader_model,
        "judge": args.judge_model,
        "reader_system": core.READER_SYS,
        "reader_user": core.READER_USR,
        "judge_prompt": core.JUDGE_PROMPT,
        "passes": 2,
        "donor_rule": "CRC32-stable start over sorted pools, exact slot word budget, lexical certification",
    }))
    client = make_client(args)
    done = 0

    def work(case: dict[str, Any]) -> None:
        cid = case["cluster_id"]
        path = state_dir / f"{core.sha256_text(cid)}.json"
        state = core.load_case_state(path)
        if state is None:
            state = {"cluster_id": cid, "group": case["group"], "protocol_version": VERSION,
                     "protocol_hash": proto_hash, "order_hash": case["order_hash"],
                     "question": case["q_T"]["question"], "gold": case["q_T"]["gold"],
                     "arms": {}, "status": "pending"}
            core.atomic_write_json(path, state)
        elif state.get("protocol_hash") != proto_hash:
            raise RuntimeError(f"resume protocol mismatch: {cid}")
        for arm in args.arms:
            existing = state["arms"].get(arm, {})
            if existing.get("status") in ("ok", "skipped"):
                continue
            try:
                entries, meta = contrast.build_arm(arm, case, natural_pool, cases)
            except contrast.SkipCase as exc:
                state["arms"][arm] = {"status": "skipped", "reason": str(exc)}
                core.atomic_write_json(path, state)
                continue
            if args.backend == "local":
                passes = [run_pass(case["q_T"]["question"], case["q_T"]["gold"], entries,
                                   client, args, i, f"sgc|{cid}|{arm}") for i in (1, 2)]
                pass_ok = all(item.get("status") == "ok" for item in passes)
                result = {
                    "status": "ok" if pass_ok else "error",
                    "correct": all(bool(item["correct"]) for item in passes) if pass_ok else None,
                    "passes": passes,
                    "context_hash": core.context_hash(entries),
                    "n_context": len(entries),
                }
            else:
                result = core.run_reader_judge_arm(case["q_T"]["question"], case["q_T"]["gold"],
                                                   entries, client, args)
            result["build_meta"] = meta
            state["arms"][arm] = result
            core.atomic_write_json(path, state)
        state["status"] = ("complete" if all(
            state["arms"].get(arm, {}).get("status") in ("ok", "skipped") for arm in args.arms
        ) else "partial")
        core.atomic_write_json(path, state)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for _ in ex.map(work, cases):
            done += 1
            if done % 10 == 0 or done == len(cases):
                log(f"contrast progress {done}/{len(cases)}")
    return summarize(args)


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------

def year_correct(passes: list[dict[str, Any]], gold: str) -> bool | None:
    """Deterministic scoring: both passes' answers contain the gold year and
    no other four-digit year before it (first year mentioned is the gold)."""
    verdicts = []
    for p in passes:
        answer = str(p.get("reader_answer", ""))
        years = [m.group(0) for m in YEAR_RE.finditer(answer)]
        verdicts.append(bool(years) and years[0] == gold)
    return all(verdicts) if verdicts else None


def summarize(args: argparse.Namespace) -> int:
    clusters = core.read_jsonl(args.out / "generated_clusters.jsonl")
    funnel_meta = json.loads((args.out / "generation_funnel.json").read_text(encoding="utf-8"))
    states = load_baserate_states(args)
    n_ok = len(states)
    cap_ok = sum(1 for r in states.values() if r.get("capability_ok"))
    confused = sum(1 for r in states.values() if r.get("stable_confusion"))
    import os as _os
    report: dict[str, Any] = {
        "protocol_version": VERSION,
        "backend": args.backend,
        "generator_model": funnel_meta.get("generator_model"),
        "reader_model": (_os.environ.get("CCG_LOCAL_READER_MODEL", "Qwen/Qwen3-8B")
                         if args.backend == "local" else args.reader_model),
        "judge_model": ("deterministic-first-year-scorer" if args.scorer == "deterministic"
                        else _os.environ.get("CCG_LOCAL_JUDGE_MODEL", "mistralai/Ministral-8B-Instruct-2410")
                        if args.backend == "local" else args.judge_model),
        "scorer": args.scorer,
        "generation": funnel_meta,
        "n_validated_clusters": len(clusters),
        "n_evaluated_ok": n_ok,
        "baserate": {
            "capability_ok": {"k": cap_ok, "n": n_ok,
                              "pct": 100 * cap_ok / n_ok if n_ok else None,
                              "wilson95": wilson(cap_ok, n_ok)},
            "stable_confusion_over_all_evaluated": {
                "k": confused, "n": n_ok, "pct": 100 * confused / n_ok if n_ok else None,
                "wilson95": wilson(confused, n_ok)},
            "stable_confusion_over_capability_ok": {
                "k": confused, "n": cap_ok, "pct": 100 * confused / cap_ok if cap_ok else None,
                "wilson95": wilson(confused, cap_ok)},
        },
        "api_key_persisted": False,
    }

    contrast_dir = args.out / ("contrast_state_local" if args.backend == "local" else "contrast_state")
    if contrast_dir.exists():
        rows = []
        for sp in sorted(contrast_dir.glob("*.json")):
            try:
                state = json.loads(sp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if state.get("arms"):
                rows.append(state)
        by_case = {}
        for cluster in clusters:
            by_case[str(cluster["cluster_id"])] = build_case(cluster)
        arm_stats: dict[str, Any] = {}
        det_agree: dict[str, list[int]] = {}
        for arm in args.arms:
            values = [bool(r["arms"][arm]["correct"]) for r in rows
                      if r["arms"].get(arm, {}).get("status") == "ok"]
            det_values = []
            agree = 0
            for r in rows:
                a = r["arms"].get(arm, {})
                if a.get("status") != "ok":
                    continue
                det = year_correct(a.get("passes", []), str(r["gold"]))
                if det is not None:
                    det_values.append(det)
                    agree += int(det == bool(a["correct"]))
            arm_stats[arm] = {
                "n": len(values), "correct": sum(values),
                "accuracy_pct": 100 * sum(values) / len(values) if values else None,
                "wilson95": wilson(sum(values), len(values)) if values else None,
                "deterministic_year_accuracy_pct":
                    100 * sum(det_values) / len(det_values) if det_values else None,
                "judge_vs_deterministic_agreement_pct":
                    100 * agree / len(det_values) if det_values else None,
            }

        def pairs(left: str, right: str) -> list[tuple[bool, bool]]:
            out = []
            for r in rows:
                a, b = r["arms"].get(left, {}), r["arms"].get(right, {})
                if a.get("status") == "ok" and b.get("status") == "ok":
                    out.append((bool(a["correct"]), bool(b["correct"])))
            return out

        family = {}
        for control in ("placeholders", "unrelated_natural", "unrelated_template"):
            if control in args.arms:
                family[f"confusers_vs_{control}"] = contrast.exact_mcnemar(pairs("confusers", control))
        family = contrast.add_holm(family)

        substitution = {"wrong_with_confuser_year": 0, "wrong_total": 0}
        for r in rows:
            case = by_case.get(r["cluster_id"])
            if case is None:
                continue
            readout = contrast.year_readout(r, case)
            arm_result = readout.get("confusers")
            if arm_result is not None:
                substitution["wrong_total"] += 1
                substitution["wrong_with_confuser_year"] += int(arm_result["contains_confuser_year"])

        report["contrast"] = {
            "n_mined": len(rows),
            "mining_rule": "capability-ok AND stable two-pass confusion in the base-rate pass",
            "arms": arm_stats,
            "mcnemar_holm": family,
            "confuser_arm_value_substitution": substitution,
        }

    out_name = "report_local.json" if args.backend == "local" else "report.json"
    (args.out / out_name).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    log(json.dumps(report.get("baserate"), indent=1))
    if "contrast" in report:
        log(json.dumps({k: v for k, v in report["contrast"].items() if k != "arms"}, indent=1))
        log(json.dumps({a: {kk: vv for kk, vv in s.items() if kk in ("n", "accuracy_pct")}
                        for a, s in report["contrast"]["arms"].items()}, indent=1))
    log(f"report written to {args.out / out_name}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "results/experiments/second_generator_suite_v1")
    p.add_argument("--generate", action="store_true")
    p.add_argument("--eval-baserate", action="store_true")
    p.add_argument("--contrast", action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--n-attempts", type=int, default=900)
    p.add_argument("--generator-model", default="glm-5.2")
    p.add_argument("--backend", choices=("hosted", "local"), default="hosted")
    p.add_argument("--scorer", choices=("judge", "deterministic"), default="judge")
    p.add_argument("--reader-model", default="gpt-4o-mini")
    p.add_argument("--judge-model", default="gpt-5-nano")
    p.add_argument("--arms", nargs="+",
                   default=["confusers", "placeholders", "unrelated_natural", "unrelated_template"])
    p.add_argument("--judge-attempts", type=int, default=2)
    p.add_argument("--network-retries", type=int, default=6)
    p.add_argument("--timeout", type=int, default=240)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--base-url", default=core.DEFAULT_BASE_URL)
    p.add_argument("--proxy", default=os.environ.get("https_proxy") or "")
    args = p.parse_args()

    if args.generate:
        return generate(args)
    if args.eval_baserate:
        return eval_baserate(args)
    if args.contrast:
        return run_contrast(args)
    if args.summarize_only:
        return summarize(args)
    p.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
