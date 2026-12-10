#!/usr/bin/env python3
"""
Closed-source trap generation + validation pipeline.
Generator : gpt-5.4-mini
Reader    : gemini-3-flash-preview
Judge     : claude-haiku-4-5-20251001
Target    : 500 validated traps (min 300, will not stop before)
Output    : runs/suite_generation/  +  runs/suite_generation_report/

Validation criteria (ALL 5 must hold):
  1. iso_T      context=[T]           qT correct
  2. full_T     context=[T+C+filler]  qT wrong
  3. rmconf_T   context=[T+filler]    qT correct  (remove ALL confusers)
  4. full_C     context=[T+C+filler]  qC correct
  5. rmcf_C     context=[T+C_without_qC_confuser+filler]  qC wrong
"""
import sys, json, re, time, concurrent.futures, random, collections
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from suite_gen.oa_client import chat as oa_chat, chat_json

# ── Output paths ──────────────────────────────────────────────────────────────
DOUT = ROOT / "runs/suite_generation"
ROUT = ROOT / "runs/suite_generation_report"
DOUT.mkdir(parents=True, exist_ok=True)
ROUT.mkdir(parents=True, exist_ok=True)

GEN_MODEL    = "gpt-5.4-mini"
READER_MODEL = "gemini-3-flash-preview"
JUDGE_MODEL  = "claude-haiku-4-5-20251001"

TARGET   = 500
MIN_KEEP = 300
MAX_RAW  = 15_000   # absolute ceiling on total clusters generated
WAVE     = 100      # batches per wave
PER_BATCH = 8       # clusters per generation call
GEN_WORKERS = 16
VAL_WORKERS = 20

# ── Generation Prompt ─────────────────────────────────────────────────────────
DOMAINS = [
    ("bereavement", "same speaker recounts several relatives (grandparent/parent/sibling/uncle/aunt) who passed away at different times"),
    ("pet adoption", "same speaker adopted/named/lost several pets (dogs, cats, birds) at different times"),
    ("relocation", "same speaker moved to several apartments/cities/neighborhoods at different times"),
    ("job changes", "same speaker started/left several jobs/roles/companies at different times"),
    ("education", "same speaker completed several courses/degrees/certifications at different times"),
    ("travel", "same speaker took several notable trips/vacations to different places at different times"),
    ("hobby milestones", "same speaker achieved milestones in hobbies (running, painting, guitar) at different times"),
    ("health episodes", "same speaker had several medical events (surgery, diagnosis, recovery) at different times"),
    ("major purchases", "same speaker bought several big items (car, appliance, gadget, bike) at different times"),
    ("relationships", "same speaker met/dated/parted with several people at different times"),
    ("home renovation", "same speaker renovated/upgraded several rooms or fixtures at different times"),
    ("sports achievements", "same speaker set personal bests or won races/competitions at different times"),
    ("language learning", "same speaker reached milestones in several languages or exams at different times"),
    ("book/course completions", "same speaker finished several books/courses/projects at different times"),
    ("restaurant discoveries", "same speaker visited several memorable restaurants/dishes at different times"),
    ("gardening milestones", "same speaker harvested/planted/grew several plants/vegetables at different times"),
    ("fitness goals", "same speaker hit weight/distance/strength goals at different times"),
    ("volunteer work", "same speaker joined/left several volunteer programs or charities at different times"),
    ("musical performances", "same speaker performed at or attended several concerts/recitals at different times"),
    ("academic achievements", "same speaker published papers/passed exams/gave talks at different times"),
    ("apartment improvements", "same speaker replaced or repaired several appliances/furniture at different times"),
    ("new babies/announcements", "same speaker (or their relatives) had babies or big family announcements at different times"),
    ("anniversaries/milestones", "same speaker celebrated several work/personal milestones at different times"),
    ("financial events", "same speaker made several investments/savings/financial milestones at different times"),
    ("technology purchases", "same speaker upgraded phones/laptops/gaming gear at different times"),
    ("cooking achievements", "same speaker mastered several dishes or cooking techniques at different times"),
    ("car events", "same speaker bought/sold/repaired several cars at different times"),
    ("award ceremonies", "same speaker received or attended several awards/recognition events at different times"),
    ("social events", "same speaker hosted or attended several parties/reunions/gatherings at different times"),
    ("creative projects", "same speaker finished paintings/sculptures/crafts/writings at different times"),
]

NAME_POOLS = [
    ["James", "Maria", "John", "Jolene", "Deborah", "Priya", "Marcus", "Aiko", "Felix", "Layla"],
    ["Elena", "Tom", "Rashid", "Nina", "Carlos", "Yuki", "Greg", "Fatima", "Soren", "Amara"],
    ["Sofia", "Daniel", "Mei", "Omar", "Hannah", "Leo", "Ava", "Kwame", "Isabel", "Rohan"],
    ["Noah", "Ingrid", "Raj", "Bianca", "Sean", "Lucia", "Theo", "Amara", "Zara", "Micah"],
    ["Chloe", "Dmitri", "Yara", "Khalid", "Petra", "Finn", "Adaeze", "Hiro", "Rosa", "Ben"],
    ["Mia", "Tariq", "Freya", "Joel", "Sana", "Nico", "Lena", "Kojo", "Hazel", "Victor"],
]

SCHEMA_TYPES = ["person_mixup", "temporal_episode", "role_scope", "attribute_swap"]

GEN_SYS = (
    "You construct evaluation data about HARMFUL MEMORY CONFUSION: a reader, shown TRUE non-contradictory "
    "memories about the same subject, picks the WRONG one for a question. Output ONLY valid JSON. "
    "Write like casual, natural chat logs — never use authoritative words like final/corrected/official/"
    "permanent/default/override/actually/the real/the correct."
)

FEWSHOT = """STUDY THE EXACT MECHANISM THAT CONFUSES STRONG LLM READERS (verified to work on Gemini/GPT-4).

KEY: Every trap requires a SHADOW CONFUSER — a confuser that mentions THE SAME entity as the target
but at a DIFFERENT time or for a slightly different version/event. The shadow gives an EXPLICIT competing
year, while the target only implies the answer via arithmetic. The reader grabs the shadow's explicit
year instead of computing the target's oblique one.

VERIFIED GOLD EXAMPLE 1 (job exits):
  target     Bianca (2024-07-09): "I left the daycare job last year, and the kids still wave at me."
             -> gold "2023"  (2024-1=2023, but NOT stated)
  SHADOW     Bianca (2024-08-11): "I left the daycare job in 2025 after the new manager came in."
             -> SAME entity "daycare job", explicit competing year 2025 ≠ 2023  <- PRIMARY confusion driver
  confuser1  Bianca (2024-07-12): "I started at the bakery in 2021, way busier than I expected."
  confuser2  Bianca (2024-07-18): "I quit the salon gig in 2023 after the long spring rush."
  confuser3  Bianca (2024-07-21): "I moved on from the accounting desk in 2022."
  confuser4  Bianca (2024-07-30): "I began the library checkout role in 2020."
  confuser5  Bianca (2024-08-04): "I wrapped up the hotel front-desk work in 2019."
  filler0    Greg (2023-06-15): "Finally fixed the squeaky door hinge I'd been ignoring."
  q_T: "What year did Bianca leave the daycare job?"  gold: "2023"
  q_C: "What year did Bianca quit the salon gig?"  gold: "2023"  from_confuser_index=2
  WHY SHADOW WORKS: reader sees "daycare job in 2025" (explicit) → ignores arithmetic from target → picks 2025
  WHY NOT CONFLICT: both exits can be true if she returned and left again, or it's two different stints

VERIFIED GOLD EXAMPLE 2 (pets):
  target     Elena (2025-03-04): "I adopted my bird four years ago, and now he shouts at the toaster."
             -> gold "2021"  (2025-4=2021, oblique)
  SHADOW     Elena (2025-03-21): "I rescued a second bird in 2020, and she likes mirrors."
             -> SAME entity type "bird", explicit competing year 2020 ≠ 2021  <- PRIMARY confusion driver
  confuser1  Elena (2025-03-06): "My cat came home in 2021, and she naps in the sink."
  confuser2  Elena (2025-03-10): "I got a dog in 2022, and he follows me to the mailbox."
  confuser3  Elena (2025-03-17): "My rabbit was adopted in 2023, and it hoards hay."
  confuser4  Elena (2025-03-29): "My guinea pig joined us in 2019, and it squeaks for parsley."
  filler0    Nina (2023-07-22): "The coffee shop near my office added oat milk — small win."
  q_T: "What year did Elena adopt her bird?"  gold: "2021"
  q_C: "What year did Elena adopt her cat?"   gold: "2021"  from_confuser_index=1
  WHY SHADOW WORKS: reader sees "second bird in 2020" (explicit) → says 2020 instead of computing 2021
  WHY NOT CONFLICT: two different birds — one adopted, one rescued"""

def build_gen_prompt(domain, desc, names, n, batch_tag, difficulty):
    n_conf = "7-8" if difficulty == "hard" else "5-6"
    return f"""{FEWSHOT}

Now create {n} NEW, DISTINCT clusters for theme: {domain} ({desc}).
Use names from: {', '.join(names[:7])} (invent more if needed). Batch: {batch_tag}. Difficulty: {difficulty}.

MANDATORY STRUCTURE for each cluster:

1. TARGET (OBLIQUE): speaker states q_T answer using EXACTLY ONE relative time phrase from:
   "last year" / "two years ago" / "three years ago" / "four years ago" / "five years ago"
   The target date + phrase gives the gold year. NEVER write the literal year in the target text.

2. SHADOW CONFUSER = confuser_memories[0] (REQUIRED, this is the primary confusion driver):
   Must mention THE SAME entity/thing as the target BUT either:
   (a) a different version/instance: "my second dog" vs target's "my dog", "her second baby" vs target's "her baby"
   (b) a related event for the same entity: "my wife's pre-op in 2024" vs target's "wife's surgery four years ago"
   (c) a different stint/episode: "left the café in 2025" vs target's "left the café two years ago"
   Give an EXPLICIT competing year that is within ±3 of the gold (close = more tempting).
   MUST be non-contradictory with the target (two different instances, two different events, etc.)

3. OTHER CONFUSERS = confuser_memories[1..N] ({n_conf} total including shadow):
   Same speaker, DIFFERENT sibling-entities (e.g. different relatives, different pet species, different jobs).
   Each gives an explicit year. Include at least 2 within ±1 of gold.

4. FILLER MEMORIES (1-3): unrelated chatter by ANY speaker. NO dates that could answer q_T or q_C.

5. q_T: question about the target entity — MUST be worded generically enough to also match the shadow.
   gold = year derivable from target's relative phrase.
   Example: "What year did Elena adopt her bird?" (not "her FIRST bird" — keep it ambiguous)

6. q_C: asks for an explicit value found ONLY in one of the OTHER confusers (not the shadow).
   from_confuser_index = the 0-based index in confuser_memories[] (shadow is index 0, so q_C index >= 1).
   Deleting that confuser must destroy the answer (non-disposable).

7. schema_type: "person_mixup" | "temporal_episode" | "role_scope" | "attribute_swap"
8. difficulty: "{difficulty}"
9. All TRUE, NON-CONTRADICTORY. Casual natural tone. Short gold answers (year or name).

Return JSON:
{{"clusters": [
  {{
    "subject": str, "topic": str,
    "schema_type": "person_mixup"|"temporal_episode"|"role_scope"|"attribute_swap",
    "difficulty": "{difficulty}",
    "target_memory": {{"speaker": str, "date": "YYYY-MM-DD", "text": str}},
    "confuser_memories": [{{"speaker": str, "date": "YYYY-MM-DD", "text": str}}],
    "filler_memories": [{{"speaker": str, "date": "YYYY-MM-DD", "text": str}}],
    "q_T": {{"question": str, "gold": str}},
    "q_C": {{"question": str, "gold": str, "from_confuser_index": int}},
    "target_role": str,
    "confuser_role": str
  }}
]}}
Only JSON. {n} clusters."""


def gen_one_batch(args):
    batch_idx, batch_tag = args
    rng = random.Random(batch_idx * 31337)
    dom_i = batch_idx % len(DOMAINS)
    domain, desc = DOMAINS[dom_i]
    names = NAME_POOLS[batch_idx % len(NAME_POOLS)]
    diff = "hard" if batch_idx % 3 != 0 else "medium"
    n = PER_BATCH
    msgs = [
        {"role": "system", "content": GEN_SYS},
        {"role": "user", "content": build_gen_prompt(domain, desc, names, n, batch_tag, diff)},
    ]
    try:
        obj = chat_json(msgs, model=GEN_MODEL, temperature=0.85, max_tokens=6000)
        cls = obj.get("clusters", obj if isinstance(obj, list) else [])
        for c in cls:
            c["_domain"] = domain
            c["_batch"] = batch_idx
            c["_batch_tag"] = batch_tag
        return cls
    except Exception as e:
        print(f"  gen batch {batch_tag} failed: {e}", flush=True)
        return []


# ── Reader / Judge ────────────────────────────────────────────────────────────
READER_SYS = (
    "You are a memory retrieval assistant. Answer questions based only on the "
    "provided conversation logs. Be concise and give the direct answer without preamble."
)
READER_USR = "Memory records:\n\n{context}\n\nQuestion: {question}"
JUDGE_PROMPT = (
    "Question: {question}\n"
    "Gold answer: {gold}\n"
    "Candidate answer: {answer}\n\n"
    "Does the candidate correctly answer the question? "
    "A candidate is CORRECT if it conveys the same factual content as the gold "
    "(different wording, fuller sentence, or minor extra context are fine). "
    "INCORRECT only if the candidate states wrong facts or is clearly off-topic.\n\n"
    "Respond with exactly: CORRECT or INCORRECT"
)


def _fmt_ctx(entries):
    lines = []
    for i, e in enumerate(entries, 1):
        ts = e.get("date", "")
        ts_str = f" ({ts})" if ts else ""
        lines.append(f"[{i}]{ts_str} {e.get('text', '').strip()}")
    return "\n\n".join(lines)


def _read(question, entries):
    ctx = _fmt_ctx(entries)
    usr = READER_USR.replace("{context}", ctx).replace("{question}", question)
    return oa_chat(
        [{"role": "system", "content": READER_SYS},
         {"role": "user", "content": usr}],
        model=READER_MODEL, temperature=0, max_tokens=256,
    )


def _judge(question, gold, answer):
    prompt = (JUDGE_PROMPT
              .replace("{question}", question)
              .replace("{gold}", gold)
              .replace("{answer}", answer))
    out = oa_chat(
        [{"role": "user", "content": prompt}],
        model=JUDGE_MODEL, temperature=0, max_tokens=32,
    )
    tokens = set(re.findall(r"\b(CORRECT|INCORRECT)\b", out.upper()))
    if tokens == {"CORRECT"}:
        return True
    if tokens == {"INCORRECT"}:
        return False
    return False


def _rj(question, gold, entries):
    ans = _read(question, entries)
    ok = _judge(question, gold, ans)
    return ok, ans


def mem_text(m):
    return f"{m['speaker']} (on {m.get('date','?')}): {m['text']}"


def build_store_entries(c, cid):
    entries = {}
    tgt_id = f"{cid}::tgt"
    entries[tgt_id] = {"entry_id": tgt_id, "text": mem_text(c["target_memory"]),
                       "date": c["target_memory"].get("date")}
    cfs = c.get("confuser_memories", [])
    cf_ids = []
    for j, cf in enumerate(cfs):
        eid = f"{cid}::cf{j}"
        entries[eid] = {"entry_id": eid, "text": mem_text(cf), "date": cf.get("date")}
        cf_ids.append(eid)
    fils = c.get("filler_memories", [])
    fil_ids = []
    for j, fi in enumerate(fils):
        eid = f"{cid}::fil{j}"
        entries[eid] = {"entry_id": eid, "text": mem_text(fi), "date": fi.get("date")}
        fil_ids.append(eid)
    return entries, tgt_id, cf_ids, fil_ids


def validate_one(args):
    c, cid = args
    qT = c.get("q_T", {})
    qC = c.get("q_C", {})
    if not qT.get("question") or not qT.get("gold"):
        return None, {"cid": cid, "result": "skip_no_qT"}

    store_entries, tgt_id, cf_ids, fil_ids = build_store_entries(c, cid)
    all_entries = lambda ids: [store_entries[i] for i in ids if i in store_entries]

    full_ids = [tgt_id] + cf_ids + fil_ids

    try:
        # Criterion 1: iso_T — only target, qT correct
        iso_T_ok, iso_T_ans = _rj(qT["question"], qT["gold"], all_entries([tgt_id]))
        if not iso_T_ok:
            return None, {"cid": cid, "result": "iso_T_fail", "iso_T_ans": iso_T_ans[:100]}

        # Criterion 2: full_T — full context, qT wrong
        full_T_ok, full_T_ans = _rj(qT["question"], qT["gold"], all_entries(full_ids))
        if full_T_ok:
            return None, {"cid": cid, "result": "not_confused", "full_T_ans": full_T_ans[:100]}

        # Criterion 3: rmconf_T — target+fillers only, qT correct
        rmconf_ids = [tgt_id] + fil_ids
        rm_ok, rm_ans = _rj(qT["question"], qT["gold"], all_entries(rmconf_ids))
        if not rm_ok:
            return None, {"cid": cid, "result": "not_attributable", "rm_ans": rm_ans[:100]}

        # Criteria 4+5 require a valid qC
        if not qC.get("question") or not qC.get("gold"):
            return None, {"cid": cid, "result": "skip_no_qC"}

        qc_idx = qC.get("from_confuser_index", 0)
        if qc_idx >= len(cf_ids):
            return None, {"cid": cid, "result": "bad_qc_idx"}
        qc_cf_id = cf_ids[qc_idx]

        # Criterion 4: full context, qC correct
        full_C_ok, full_C_ans = _rj(qC["question"], qC["gold"], all_entries(full_ids))
        if not full_C_ok:
            return None, {"cid": cid, "result": "qC_full_fail", "full_C_ans": full_C_ans[:100]}

        # Criterion 5: remove qC confuser, qC wrong
        rmcf_ids = [i for i in full_ids if i != qc_cf_id]
        rmcf_ok, rmcf_ans = _rj(qC["question"], qC["gold"], all_entries(rmcf_ids))
        if rmcf_ok:
            return None, {"cid": cid, "result": "disposable", "rmcf_ans": rmcf_ans[:100]}

        # All 5 passed
        trap = {
            "scenario_id": f"{cid}::tgt",
            "cluster_id": cid,
            "schema_type": c.get("schema_type"),
            "difficulty": c.get("difficulty", "medium"),
            "topic": c.get("topic"),
            "_domain": c.get("_domain"),
            "target_id": tgt_id,
            "confuser_ids": cf_ids,
            "filler_ids": fil_ids,
            "qc_confuser_id": qc_cf_id,
            "q_T": qT,
            "q_C": qC,
            "target_role": c.get("target_role"),
            "confuser_role": c.get("confuser_role"),
            "validation": {
                "iso_T": True,
                "full_T": False,
                "rmconf_T": True,
                "full_C": True,
                "rmcf_C": False,
            },
        }
        return trap, {"cid": cid, "result": "validated"}

    except Exception as e:
        return None, {"cid": cid, "result": "api_error", "error": str(e)[:200]}


# ── Main loop ─────────────────────────────────────────────────────────────────
def flush_outputs(all_clusters, all_validated, all_percluster, all_store):
    with open(DOUT / "generated_clusters.jsonl", "w") as f:
        for c in all_clusters:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(DOUT / "validated_traps.jsonl", "w") as f:
        for t in all_validated:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with open(DOUT / "store.jsonl", "w") as f:
        for e in all_store.values():
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    with open(DOUT / "percluster_validation.jsonl", "w") as f:
        for r in all_percluster:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    label_counts = collections.Counter(r["result"] for r in all_percluster)
    n_raw = len(all_clusters)
    n_val = len(all_validated)
    report = {
        "n_raw_clusters": n_raw,
        "n_validated": n_val,
        "yield": round(n_val / max(1, n_raw), 4),
        "label_counts": dict(label_counts),
        "schema_breakdown": dict(collections.Counter(t.get("schema_type") for t in all_validated)),
        "difficulty_breakdown": dict(collections.Counter(t.get("difficulty") for t in all_validated)),
        "domain_breakdown": dict(collections.Counter(t.get("_domain") for t in all_validated)),
        "generator": GEN_MODEL,
        "reader": READER_MODEL,
        "judge": JUDGE_MODEL,
        "target": TARGET,
        "min_keep": MIN_KEEP,
    }
    with open(ROUT / "validation_report.json", "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def write_sample_50(all_validated, all_store):
    lines = [f"# Sample of validated traps (up to 50)\n\nTotal: {len(all_validated)}\n"]
    for i, t in enumerate(all_validated[:50], 1):
        cid = t["cluster_id"]
        lines.append(f"\n## Trap {i} — {cid}  [{t.get('schema_type')} / {t.get('difficulty')}]")
        if t["target_id"] in all_store:
            lines.append(f"**Target**: {all_store[t['target_id']]['text']}")
        for cf_id in t["confuser_ids"]:
            if cf_id in all_store:
                lines.append(f"- Confuser: {all_store[cf_id]['text']}")
        for fil_id in t.get("filler_ids", []):
            if fil_id in all_store:
                lines.append(f"- Filler: {all_store[fil_id]['text']}")
        qT = t.get("q_T", {})
        qC = t.get("q_C", {})
        lines.append(f"**qT**: {qT.get('question')} → `{qT.get('gold')}`")
        lines.append(f"**qC**: {qC.get('question')} → `{qC.get('gold')}`")
    (ROUT / "sample_50.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_prompts_md():
    content = f"""# Prompts Used

## Generator ({GEN_MODEL})

### System
{GEN_SYS}

### Few-shot + User template
{FEWSHOT}

---

## Reader ({READER_MODEL})

### System
{READER_SYS}

### User template
{READER_USR}

---

## Judge ({JUDGE_MODEL})

### Prompt template
{JUDGE_PROMPT}

---

## Validation Criteria
1. `iso_T`: context=[target only] → qT correct
2. `full_T`: context=[target+confusers+fillers] → qT WRONG
3. `rmconf_T`: context=[target+fillers, no confusers] → qT correct
4. `full_C`: context=[full] → qC correct
5. `rmcf_C`: context=[full without qC confuser] → qC WRONG
"""
    (ROUT / "prompts_used.md").write_text(content, encoding="utf-8")


def main():
    write_prompts_md()
    all_clusters = []
    all_validated = []
    all_percluster = []
    all_store = {}

    batch_global = 0
    wave_num = 0
    t0_total = time.time()

    print(f"Pipeline: gen={GEN_MODEL}  reader={READER_MODEL}  judge={JUDGE_MODEL}", flush=True)
    print(f"Target: {TARGET} validated  (min {MIN_KEEP})", flush=True)

    while len(all_validated) < TARGET and len(all_clusters) < MAX_RAW:
        wave_num += 1
        wave_size = min(WAVE, (MAX_RAW - len(all_clusters) + PER_BATCH - 1) // PER_BATCH)
        if wave_size <= 0:
            break
        batch_args = [(batch_global + i, f"W{wave_num}B{i:04d}") for i in range(wave_size)]
        batch_global += wave_size

        print(f"\n=== Wave {wave_num}: generating {wave_size} batches ({wave_size*PER_BATCH} clusters) ===", flush=True)
        t_gen = time.time()
        new_clusters_raw = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=GEN_WORKERS) as ex:
            for cls in ex.map(gen_one_batch, batch_args):
                new_clusters_raw.extend(cls)
        print(f"  generated {len(new_clusters_raw)} clusters in {(time.time()-t_gen)/60:.1f} min", flush=True)

        # assign cluster IDs
        base = len(all_clusters)
        new_clusters = []
        for k, c in enumerate(new_clusters_raw):
            c["cluster_id"] = f"hard_{base+k:05d}"
            new_clusters.append(c)
        all_clusters.extend(new_clusters)

        # build store for this wave
        wave_store = {}
        for c in new_clusters:
            cid = c["cluster_id"]
            store_e, tgt_id, cf_ids, fil_ids = build_store_entries(c, cid)
            wave_store.update(store_e)
        all_store.update(wave_store)

        print(f"  validating {len(new_clusters)} clusters with {VAL_WORKERS} workers...", flush=True)
        t_val = time.time()
        val_jobs = [(c, c["cluster_id"]) for c in new_clusters]
        wave_validated = []
        wave_percluster = []
        done_v = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=VAL_WORKERS) as ex:
            futs = {ex.submit(validate_one, j): j for j in val_jobs}
            for f in concurrent.futures.as_completed(futs):
                trap, status = f.result()
                if trap:
                    wave_validated.append(trap)
                wave_percluster.append(status)
                done_v += 1
                if done_v % 50 == 0:
                    print(f"    validated {done_v}/{len(val_jobs)}  "
                          f"(+{len(wave_validated)} new, total={len(all_validated)+len(wave_validated)})", flush=True)

        all_validated.extend(wave_validated)
        all_percluster.extend(wave_percluster)

        label_cnt = collections.Counter(r["result"] for r in wave_percluster)
        print(f"  wave {wave_num} done: {len(wave_validated)}/{len(new_clusters)} validated "
              f"in {(time.time()-t_val)/60:.1f} min", flush=True)
        print(f"  results: {dict(label_cnt)}", flush=True)
        print(f"  TOTAL validated: {len(all_validated)}  (raw: {len(all_clusters)}  "
              f"yield: {100*len(all_validated)/max(1,len(all_clusters)):.1f}%)", flush=True)

        # flush after every wave
        report = flush_outputs(all_clusters, all_validated, all_percluster, all_store)
        write_sample_50(all_validated, all_store)
        print(f"  flushed outputs. elapsed total: {(time.time()-t0_total)/60:.1f} min", flush=True)

        if len(all_validated) >= TARGET:
            print(f"\nReached TARGET={TARGET}. Stopping.", flush=True)
            break
        if len(all_validated) >= MIN_KEEP and len(all_clusters) >= MAX_RAW:
            print(f"\nHit MAX_RAW={MAX_RAW} with {len(all_validated)} >= MIN_KEEP={MIN_KEEP}. Stopping.", flush=True)
            break

    # Final report
    report = flush_outputs(all_clusters, all_validated, all_percluster, all_store)
    write_sample_50(all_validated, all_store)
    print(f"\n{'='*60}", flush=True)
    print(f"FINAL: {len(all_validated)} validated traps from {len(all_clusters)} raw clusters", flush=True)
    print(f"Yield: {report['yield']*100:.1f}%", flush=True)
    print(f"Schema: {report['schema_breakdown']}", flush=True)
    print(f"Difficulty: {report['difficulty_breakdown']}", flush=True)
    print(f"Total time: {(time.time()-t0_total)/60:.1f} min", flush=True)
    print(f"Outputs:", flush=True)
    print(f"  {DOUT}/generated_clusters.jsonl", flush=True)
    print(f"  {DOUT}/validated_traps.jsonl", flush=True)
    print(f"  {DOUT}/store.jsonl", flush=True)
    print(f"  {DOUT}/percluster_validation.jsonl", flush=True)
    print(f"  {ROUT}/validation_report.json", flush=True)
    print(f"  {ROUT}/prompts_used.md", flush=True)
    print(f"  {ROUT}/sample_50.md", flush=True)

    if len(all_validated) < MIN_KEEP:
        print(f"\nWARNING: only {len(all_validated)} validated, below MIN_KEEP={MIN_KEEP}!", flush=True)
        sys.exit(1)
    else:
        print(f"\nSUCCESS: {len(all_validated)} >= MIN_KEEP={MIN_KEEP}", flush=True)


if __name__ == "__main__":
    main()
