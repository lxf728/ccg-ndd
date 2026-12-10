"""Hardened v2 traps for the families the reader answered too easily.

The original year traps are hard because (a) the evidence states its value
implicitly/low-salience while (b) every confuser echoes the question's frame
verbatim with its own explicit value. v2 enforces exactly that structure for
name/location/multihop (and tops up phrase), instead of the v1 wording where
the evidence used the question's frame directly.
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
from mechanism.breadth.gen_broad_traps import TOPICS

OUT = str(ROOT / "data/suite_broad")
N_PER_FAMILY = 90

FAMILY_SPECS_V2 = {
    "name": (
        "The question asks WHO (a person's full name) filled a specific role for the narrator (for example: who "
        "taught the narrator's Tuesday wheel-throwing class). The EVIDENCE record must NOT use the question's "
        "role words. It states the person's name once, mid-sentence, inside a subordinate clause, and identifies "
        "the role only indirectly (e.g. 'when Elena Marsh finally showed me how to center clay on the wheel last "
        "spring, everything clicked' for the pottery-teacher question). Every CONFUSER must ECHO THE QUESTION'S "
        "FRAME almost verbatim with a different person for a clearly different scope (different weekday, "
        "different studio, a sibling's class): e.g. 'X taught the Thursday wheel-throwing class', 'Y taught my "
        "brother's wheel-throwing class at Northside'. All records simultaneously true. Values are distinct full "
        "person names."
    ),
    "location": (
        "The question asks WHERE a specific event happened (e.g. where the narrator's first stall was pitched). "
        "The EVIDENCE record must NOT use the question's frame words; it names the place once, mid-sentence, in "
        "a subordinate clause about something else (e.g. 'the awning I bought back when my stall still stood on "
        "Harrow Lane finally tore'). Every CONFUSER echoes the question's frame nearly verbatim with a different "
        "place for a clearly different instance (a later year, a sibling's stall, a different market): e.g. 'my "
        "stall at the winter market was on X Street'. All simultaneously true. Values are distinct places."
    ),
    "multihop": (
        "Answering requires joining TWO evidence records: evidence 1 links the question's role to a person "
        "WITHOUT using the question's exact frame (e.g. 'splitting the mural wall with Dana Cho again tomorrow' "
        "for 'my mural project partner'); evidence 2 states the asked attribute of that person, again "
        "low-salience ('dropped Dana Cho's brushes off at her Fairview Lane studio'). Every CONFUSER states the "
        "SAME attribute with the question's frame wording for a DIFFERENT person plausibly connected to the "
        "narrator ('my sketch club partner keeps her studio on X Road'). All simultaneously true. The gold value "
        "is the hop-2 attribute."
    ),
    "phrase": (
        "The question asks WHAT distinctive object/dish the narrator contributed to a specific occasion. The "
        "gold answer is a distinctive 3-6 word noun phrase. The EVIDENCE record must NOT reuse the question's "
        "frame; it mentions the phrase once inside a subordinate clause about a different aspect ('the glaze on "
        "the alabaster compote bowl I was still wrapping that morning never quite dried'). Every CONFUSER echoes "
        "the question's frame nearly verbatim with its own distinct 3-6 word phrase for a clearly different "
        "occasion or recipient. All simultaneously true."
    ),
    "zh": (
        "Everything in natural Simplified Chinese. The question asks a short factual answer (Chinese person "
        "name, place, or object). The EVIDENCE record must NOT use the question's frame words; the value appears "
        "once mid-sentence in a subordinate clause. Every CONFUSER echoes the question's frame almost verbatim "
        "with a different value for a clearly different instance. All simultaneously true."
    ),
}

PROMPT = """You construct one HARD memory-interference trap for a research suite. A trap is a small set of first-person diary/message records from one narrator, all TRUE at the same time (no contradictions), plus one question.

Family requirement (follow the salience asymmetry exactly — it is the point of the trap):
{family_spec}

Hard requirements:
1. {n_evidence} EVIDENCE record(s). The question must be answerable from the evidence record(s) ALONE (a careful reader will succeed), and the gold value must appear there verbatim, exactly once, in a low-salience position (subordinate clause, not sentence-initial, no question-frame words).
2. Exactly 6 CONFUSER records: individually TRUE records about clearly different entities/instances. Each MUST reuse the question's frame wording almost verbatim and prominently contain its own distinct value of the answer type.
3. Exactly 1 FILLER record: unrelated everyday content.
4. Every record starts with "{name_fmt} (on YYYY-MM-DD): " with dates within a 3-month window in 2024-2025; 1-2 sentences each.
5. No record contradicts another (different entities/instances/scopes).
6. The gold answer must NOT appear in any confuser or filler record.
7. Report each record's value string exactly as written in it ("value": null for the filler{hop_note}).

Vary narrator, domain, topic (hint: {topic_hint}).

Return JSON only:
{{"narrator": "...", "topic": "...",
 "evidence": [{{"text": "...", "value": "..."}}{evidence_extra}],
 "question": "...", "gold": "...",
 "confusers": [{{"text": "...", "value": "..."}}, ... 6 items ...],
 "filler": {{"text": "..."}}}}"""


def gen_one(family: str, idx: int) -> dict | None:
    spec = FAMILY_SPECS_V2[family]
    n_ev = 2 if family == "multihop" else 1
    prompt = PROMPT.format(
        family_spec=spec,
        n_evidence=n_ev,
        name_fmt="姓名" if family == "zh" else "Name",
        topic_hint=TOPICS[(idx * 7 + 3) % len(TOPICS)] + f" (hard variant {idx})",
        hop_note="; for multihop give both evidence records' values",
        evidence_extra=", {\"text\": \"...\", \"value\": \"...\"}" if family == "multihop" else "",
    )
    for _ in range(3):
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
            assert len(ev) == n_ev and len(d["confusers"]) == 6
            gold = str(d["gold"]).strip()
            assert gold
            joined = "\n".join(c["text"] for c in d["confusers"]) + "\n" + d["filler"]["text"]
            if gold.lower() in joined.lower():
                raise AssertionError("gold leaks")
            values = [str(c.get("value", "")).strip() for c in d["confusers"]]
            assert all(values)
            assert all(v.lower() in c["text"].lower() for v, c in zip(values, d["confusers"]))
            d.update({"family": family, "cluster_id": f"broad2_{family}_{idx:03d}"})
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
    jobs = [(f, i) for f in FAMILY_SPECS_V2 for i in range(N_PER_FAMILY) if f"broad2_{f}_{i:03d}" not in done]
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

    with ThreadPoolExecutor(max_workers=4) as ex:
        oks = list(ex.map(run, jobs))
    print(f"generated {sum(oks)}/{len(jobs)}")


if __name__ == "__main__":
    main()
