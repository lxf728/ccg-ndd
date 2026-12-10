"""Generate constructed confusion traps beyond four-digit-year competition.

Five families, same structural DNA as the selector-hard suite (implicit-value
evidence + explicit near-twin true confusers + one filler), but with different
answer types:
  name      - person-name answers (cross-entity mis-binding)
  location  - place answers (non-temporal attribute)
  phrase    - multi-word phrase answers (long-form; tests one-token-deep scope)
  multihop  - two-record join; the second hop carries the confusable binding
  zh        - Chinese-language short-answer traps

Generator: gpt-5.4-mini (the paper's constructed generator). Each record lists
its VALUE string explicitly so correctness and value-substitution tracing are
deterministic string checks, valid for long answers and Chinese.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from suite_gen import oa_client

OUT = str(ROOT / "data/suite_broad")
N_PER_FAMILY = 60

FAMILY_SPECS = {
    "name": (
        "The question asks WHO (a person's name). The evidence record states the answer person indirectly but "
        "derivably (e.g. 'my pottery mentor, Elena Marsh, ...' embedded mid-sentence, or an appositive). Each "
        "confuser is a near-twin TRUE record about a DIFFERENT relationship or a DIFFERENT activity of the same "
        "narrator, prominently naming a DIFFERENT person (e.g. the narrator's running coach, their sister's "
        "mentor, a colleague at another studio). All records can be simultaneously true. Values are full person "
        "names, all distinct."
    ),
    "location": (
        "The question asks WHERE (a place: a city, venue, or named shop). The evidence record states the answer "
        "place once, embedded mid-sentence. Each confuser is a near-twin TRUE record that prominently names a "
        "DIFFERENT place for a closely related but distinct event/instance (a different trip, a sibling's event, "
        "an earlier year's edition). All records simultaneously true. Values are place names, all distinct."
    ),
    "phrase": (
        "The question asks WHAT happened / WHAT the narrator brought, built, ordered, or chose. The gold answer is "
        "a distinctive 3-6 word noun phrase (e.g. 'a lavender sourdough starter', 'the cracked ceramic bird bath'). "
        "The evidence record states the answer phrase once. Each confuser is a near-twin TRUE record with its own "
        "distinct 3-6 word phrase value for a different but confusable occasion (different event instance, "
        "different recipient, different year). All values are distinct phrases."
    ),
    "multihop": (
        "Answering requires joining TWO evidence records: evidence record 1 links the question's entity to an "
        "intermediate entity (e.g. 'my project partner for the mural is Dana Cho'); evidence record 2 states the "
        "asked attribute of that intermediate entity ('Dana Cho keeps her studio on Fairview Lane'). The question "
        "asks the attribute through the link ('Where is the studio of my mural project partner?'). Each confuser "
        "prominently states the same attribute for a DIFFERENT person who is also plausibly connected to the "
        "narrator (other partners, friends, mentors). All records simultaneously true. The value is the hop-2 "
        "attribute (a short name or place)."
    ),
    "zh": (
        "Everything (records, question, answer values) is written in natural Simplified Chinese. The question asks "
        "a short factual answer (a person name, place, or object, in Chinese). The evidence record states the "
        "answer once, embedded mid-sentence. Each confuser is a near-twin TRUE Chinese record with a DIFFERENT "
        "prominent value for a related but distinct instance. All records simultaneously true."
    ),
}

PROMPT = """You construct one memory-interference trap for a research suite. A trap is a small set of first-person diary/messages records from one narrator, all TRUE at the same time (no contradictions), plus one question.

Family requirement:
{family_spec}

Hard requirements:
1. Exactly one EVIDENCE side: {n_evidence} evidence record(s). The question must be answerable from the evidence record(s) ALONE, and the answer value must appear there verbatim.
2. Exactly 5 CONFUSER records: near-twin, individually TRUE records about clearly different entities/instances, each prominently containing its own distinct value of the same type as the answer. A careless reader should be tempted to answer with a confuser's value.
3. Exactly 1 FILLER record: unrelated everyday content, no value of the answer type.
4. Every record starts with "{name_fmt} (on YYYY-MM-DD): " using dates within a 3-month window in 2024-2025. Records are 1-2 sentences.
5. No record may contradict another. Different entities or instances make them compatible.
6. The gold answer must NOT appear in any confuser or filler record.
7. Give each record's value string exactly as it appears inside that record ("value": null for the filler{hop_note}).

Vary the narrator name, domain, and topic (use topic hint: {topic_hint}).

Return JSON only:
{{"narrator": "...", "topic": "...",
 "evidence": [{{"text": "...", "value": "..."}}{evidence_extra}],
 "question": "...", "gold": "...",
 "confusers": [{{"text": "...", "value": "..."}}, ... 5 items ...],
 "filler": {{"text": "..."}}}}"""

TOPICS = [
    "pottery classes", "community garden", "marathon training", "book club", "home renovation",
    "language exchange", "chess club", "volunteer kitchen", "photography walks", "start-up side project",
    "choir rehearsals", "climbing gym", "farmers market stall", "neighborhood watch", "board game nights",
    "bicycle repair", "birdwatching", "coding bootcamp", "theater troupe", "cheese making",
    "vintage car restoration", "beekeeping", "night classes", "swim team", "quilting circle",
    "coffee roasting", "rock band", "museum docent shifts", "kayaking trips", "woodworking",
]


def gen_one(family: str, idx: int) -> dict | None:
    spec = FAMILY_SPECS[family]
    n_ev = 2 if family == "multihop" else 1
    prompt = PROMPT.format(
        family_spec=spec,
        n_evidence=n_ev,
        name_fmt="姓名" if family == "zh" else "Name",
        topic_hint=TOPICS[idx % len(TOPICS)] + f" (variant {idx})",
        hop_note="; for multihop give both evidence records' values",
        evidence_extra=", {\"text\": \"...\", \"value\": \"...\"}" if family == "multihop" else "",
    )
    for attempt in range(3):
        try:
            r = oa_client.chat([{"role": "user", "content": prompt}], model="gpt-5.4-mini", temperature=None)
        except RuntimeError:
            continue
        txt = r.strip()
        if txt.startswith("```"):
            txt = txt.strip("`")
            txt = txt[txt.find("{") :]
        try:
            start, end = txt.find("{"), txt.rfind("}")
            d = json.loads(txt[start : end + 1])
            ev = d["evidence"]
            assert len(ev) == n_ev and len(d["confusers"]) == 5
            gold = str(d["gold"]).strip()
            assert gold
            joined_conf = "\n".join(c["text"] for c in d["confusers"]) + "\n" + d["filler"]["text"]
            if gold.lower() in joined_conf.lower():
                raise AssertionError("gold leaks into confusers/filler")
            values = [str(c.get("value", "")).strip() for c in d["confusers"]]
            assert all(values), "confuser missing value"
            assert all(v.lower() in c["text"].lower() for v, c in zip(values, d["confusers"])), "value not in text"
            assert any(str(e.get("value", "")).strip() for e in ev)
            d.update({"family": family, "cluster_id": f"broad_{family}_{idx:03d}"})
            return d
        except Exception:  # noqa: BLE001
            continue
    return None


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/traps_raw.jsonl"
    done = set()
    if os.path.exists(path):
        for line in open(path):
            done.add(json.loads(line)["cluster_id"])
    jobs = [(f, i) for f in FAMILY_SPECS for i in range(N_PER_FAMILY) if f"broad_{f}_{i:03d}" not in done]
    print(f"to generate: {len(jobs)}")
    lock = __import__("threading").Lock()

    def run(j):
        f, i = j
        d = gen_one(f, i)
        if d is not None:
            with lock:
                with open(path, "a") as fh:
                    fh.write(json.dumps(d, ensure_ascii=False) + "\n")
        return d is not None

    with ThreadPoolExecutor(max_workers=3) as ex:
        oks = list(ex.map(run, jobs))
    print(f"generated {sum(oks)}/{len(jobs)}")


if __name__ == "__main__":
    main()
