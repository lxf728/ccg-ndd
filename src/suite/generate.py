from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from src.suite.templates import CATEGORY_ORDER, load_templates, validate_templates, write_template_registry


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUITE_DIR = PROJECT_ROOT / "data" / "suite"
PROCESSED_DIR = SUITE_DIR / "processed"
ANNOTATION_DIR = SUITE_DIR / "annotation"
SIM_BANDS = ("Q1", "Q2", "Q3", "Q4")
TARGET_SCENARIOS_PER_CATEGORY_BAND = 15
FULL_SCENARIO_COUNT = len(CATEGORY_ORDER) * len(SIM_BANDS) * TARGET_SCENARIOS_PER_CATEGORY_BAND
MIN_SCENARIOS_PER_CATEGORY_BAND = 10
MIN_E_COVERED_BANDS = 3


_PEOPLE = [
    "Mara Vale",
    "Jonas Pike",
    "Iris Chen",
    "Nolan Reed",
    "Priya Shah",
    "Evan Brooks",
    "Lena Ortiz",
    "Theo Grant",
    "Amira Noor",
    "Caleb Stone",
    "Sofia Marin",
    "Owen Price",
    "Hana Kim",
    "Miles Ford",
    "Tara Singh",
    "Leo Ward",
    "Nina Rossi",
    "Felix Hart",
    "Zara Lin",
    "Oscar Bell",
]
_ORDERED_PEOPLE = [
    "Amira Noor",
    "Caleb Stone",
    "Evan Brooks",
    "Felix Hart",
    "Hana Kim",
    "Iris Chen",
    "Jonas Pike",
    "Leo Ward",
    "Lena Ortiz",
    "Mara Vale",
    "Miles Ford",
    "Nolan Reed",
    "Nina Rossi",
    "Oscar Bell",
    "Owen Price",
    "Priya Shah",
    "Sofia Marin",
    "Tara Singh",
    "Theo Grant",
    "Zara Lin",
]
_PROJECTS = [
    "Harbor Ledger",
    "Maple Relay",
    "Orchid Vault",
    "Copper Finch",
    "Nimbus Cart",
    "Quartz Trail",
    "Silver Loom",
    "Cedar Atlas",
    "Pixel Grove",
    "Beacon Yard",
]
_CITIES = [
    "Lisbon",
    "Berlin",
    "Kyoto",
    "Nairobi",
    "Oslo",
    "Quito",
    "Seoul",
    "Dublin",
    "Prague",
    "Boston",
    "Munich",
    "Porto",
    "Vienna",
    "Helsinki",
    "Tallinn",
    "Madrid",
    "Warsaw",
    "Athens",
    "Zurich",
    "Valencia",
]
_NEIGHBORHOODS = [
    "Cedofeita",
    "Prenzlauer Berg",
    "Shimogyo",
    "Westlands",
    "Grunerlokka",
    "La Floresta",
    "Seongsu",
    "Ranelagh",
    "Vinohrady",
    "Somerville",
    "Maxvorstadt",
    "Boavista",
    "Leopoldstadt",
    "Kallio",
    "Kalamaja",
    "Malasana",
    "Mokotow",
    "Pangrati",
    "Enge",
    "Ruzafa",
]
_DATE_VALUES = [
    "April 14",
    "June 3",
    "September 21",
    "February 8",
    "November 17",
    "May 26",
    "January 12",
    "October 5",
    "March 19",
    "August 30",
    "December 6",
    "July 22",
    "May 9",
    "January 27",
    "September 4",
    "February 16",
    "November 2",
    "March 11",
    "June 25",
    "August 7",
]
_DIETARY_VALUES = [
    "peanuts",
    "lactose",
    "gluten",
    "shellfish",
    "sesame",
    "tree nuts",
    "soy",
    "eggs",
    "mushrooms",
    "coconut",
    "almonds",
    "cashews",
    "hazelnuts",
    "oats",
    "mustard",
    "celery",
    "kiwi",
    "strawberries",
    "chickpeas",
    "wheat",
]
_ORG_VALUES = [
    "Acme Robotics",
    "Blue Harbor Music",
    "Northstar Clinic",
    "Cedar Museum",
    "Orchid Labs",
    "Maple Transit",
    "Silverline Books",
    "Beacon Foods",
    "Nimbus School",
    "Quartz Theater",
    "Harbor Clinic",
    "Granite Arts",
    "Riverside Labs",
    "Atlas Books",
    "Summit Transit",
    "Willow Museum",
    "Pioneer Foods",
    "Echo School",
    "Meridian Theater",
    "Cobalt Design",
]
_ATTRIBUTES = [
    "birthday",
    "locker code",
    "backup contact alias",
    "preferred airport",
    "shirt size",
    "membership tier",
]
_RELATIONS = ["partner", "roommate", "manager", "sibling", "travel companion", "assistant"]
_EVENT_TYPES = ["client briefing", "site inspection", "handoff rehearsal", "archive review", "training visit"]
_EVENT_GOALS = [
    "contract renewal",
    "display calibration",
    "prototype approval",
    "speaker onboarding",
    "archive handover",
    "supplier negotiation",
]
_PROFILE_VALUES = [
    "peanut allergy",
    "lactose intolerance",
    "gluten-free meals",
    "no red-eye flights",
    "left-handed tools",
    "quiet seating",
]
_FORMATS = [
    "prose memo",
    "bullet summary",
    "two-column table",
    "checklist",
    "short paragraph",
    "numbered outline",
]
_TOPICS = [
    "museum grant",
    "clinic schedule",
    "vendor recap",
    "travel budget",
    "training plan",
    "garden proposal",
    "policy draft",
    "repair summary",
    "school update",
    "studio brief",
    "harbor audit",
    "library memo",
    "festival budget",
    "vendor contract",
    "training survey",
    "garden schedule",
    "policy memo",
    "repair docket",
    "school plan",
    "studio invoice",
]
_NATURAL_VALUES = [
    "April 14",
    "north terminal",
    "blue badge",
    "medium",
    "Riverside Clinic",
    "vegan lunch",
    "desk 18",
    "green",
    "September",
    "Maple Cafe",
    "Ana Morales",
    "zone C",
    "Dvorak",
    "size 9",
    "silver tier",
    "Spanish",
    "morning slot",
    "Dr. Rao",
    "row H",
    "mail stop 42",
    "cohort Delta",
    "Tuesday",
    "East Branch",
    "route 12",
    "studio B",
    "sesame",
    "biweekly",
    "Pacific time",
    "queue K",
    "monthly",
]
_ITEMS = [
    "routing code",
    "handoff color",
    "locker token",
    "review label",
    "batch marker",
    "access phrase",
    "pickup code",
    "crate tag",
    "desk signal",
    "folder stamp",
]
_EVENTS = [
    "Monday sync",
    "pilot review",
    "handoff rehearsal",
    "archive check",
    "field briefing",
    "quarterly drill",
]
_UNITS = ["crates", "meters", "packets", "samples", "cards", "spools"]
_PLACE_TYPES = ["pickup shelf", "handoff desk", "storage alcove", "label station", "dispatch counter"]
_CONDITIONS = [
    "the room is below 18 degrees",
    "the venue has no elevator",
    "the meeting starts before sunrise",
    "the delivery window is split",
    "the backup projector is used",
]
_INERT_FILLER_TEXTS = [
    "The user confirmed routine supply materials were reviewed and filed.",
    "The user noted that shared workspace items were tidied after cleanup.",
    "The user marked a general planning note as reviewed for later filing.",
    "The user checked that common room supplies were placed back in storage.",
    "The user confirmed that a routine workspace reminder was filed.",
    "The user noted that general materials were ready for the next review.",
    "The user recorded that shared desk supplies were returned after use.",
    "The user confirmed that a neutral housekeeping note was closed.",
]
_MONTH_NAMES = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_FORMAT_TERMS = (
    "prose",
    "memo",
    "bullet",
    "summary",
    "two-column",
    "column",
    "table",
    "checklist",
    "paragraph",
    "numbered",
    "outline",
)
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "their",
    "this",
    "to",
    "was",
    "were",
    "has",
    "have",
    "had",
    "should",
    "would",
    "could",
    "will",
    "what",
    "when",
    "where",
    "which",
    "who",
    "whose",
    "with",
    "theirs",
}
_MEMORY_BLACKLIST = (
    "stored note states",
    "standing",
    "long-term",
    "usually",
    "unrelated",
    "draft-only",
    "earlier value",
    "unapproved",
    "replaced",
    "superseded",
)


@dataclass(frozen=True)
class Candidate:
    template: dict[str, Any]
    copy_idx: int
    hint: str
    variant_idx: int
    slots: dict[str, str]
    target_text: str
    distractor_text: str
    probe_specs: list[dict[str, Any]]
    sim_score: float
    sim_band: str = ""


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def _contains_token_phrase(text: str, phrase: str) -> bool:
    phrase_tokens = _tokenize(phrase)
    if not phrase_tokens:
        return False
    text_tokens = _tokenize(text)
    width = len(phrase_tokens)
    return any(text_tokens[idx : idx + width] == phrase_tokens for idx in range(len(text_tokens) - width + 1))


def lexical_similarity(left: str, right: str) -> float:
    a = set(_tokenize(left))
    b = set(_tokenize(right))
    if not a or not b:
        return 0.0
    jaccard = len(a & b) / len(a | b)
    overlap = len(a & b) / min(len(a), len(b))
    return 0.65 * jaccard + 0.35 * overlap


def _code(prefix: str, *parts: object) -> str:
    digest = hashlib.sha256(":".join(str(part) for part in parts).encode("utf-8")).hexdigest()
    return f"{prefix}-{digest[:3].upper()}-{digest[3:6].upper()}"


def _date(base: int) -> str:
    month = 1 + (base % 9)
    day = 1 + (base * 3 % 26)
    return f"2025-{month:02d}-{day:02d}"


def _slot_values(template: dict[str, Any], copy_idx: int, hint: str, variant_idx: int = 0) -> dict[str, str]:
    tidx = int(str(template["template_id"])[1:])
    cat_offset = CATEGORY_ORDER.index(str(template["category"])) * 97
    base = tidx + copy_idx * 31 + variant_idx * 11 + cat_offset
    person_a = _PEOPLE[base % len(_PEOPLE)]
    person_b = _PEOPLE[(base + 3) % len(_PEOPLE)]
    project_a = _PROJECTS[(base + tidx) % len(_PROJECTS)]
    project_b = _PROJECTS[(base + tidx + 4) % len(_PROJECTS)]
    city_a = _CITIES[(base + tidx) % len(_CITIES)]
    city_b = _CITIES[(base + tidx + 3 + {"near": 0, "medium": 1, "loose": 2, "far": 4}[hint]) % len(_CITIES)]
    slots = {
        "person_a": person_a,
        "person_b": person_b,
        "project_a": project_a,
        "project_b": project_b,
        "city_a": city_a,
        "city_b": city_b,
        "event_name": _EVENTS[base % len(_EVENTS)],
        "event_type": _EVENT_TYPES[(base + 1) % len(_EVENT_TYPES)],
        "event_goal_a": _EVENT_GOALS[(base + 2) % len(_EVENT_GOALS)],
        "event_goal_b": _EVENT_GOALS[(base + 5) % len(_EVENT_GOALS)],
        "item_label": _ITEMS[(base + 2) % len(_ITEMS)],
        "attribute_label": _ATTRIBUTES[(base + 3) % len(_ATTRIBUTES)],
        "relation_label": _RELATIONS[(base + 4) % len(_RELATIONS)],
        "unit_label": _UNITS[(base + 1) % len(_UNITS)],
        "place_type": _PLACE_TYPES[(base + 2) % len(_PLACE_TYPES)],
        "condition_label": _CONDITIONS[(base + 3) % len(_CONDITIONS)],
        "target_date": _date(base + 40),
        "distractor_date": _date(base + 7),
        "target_value": _code("T", cat_offset, tidx, copy_idx, variant_idx),
        "distractor_value": _code("D", cat_offset, tidx, copy_idx, variant_idx, {"near": 1, "medium": 2, "loose": 3, "far": 4}[hint]),
    }
    category = str(template["category"])
    if category == "A":
        slots["target_value"] = city_a
        slots["distractor_value"] = city_b
    if category == "B":
        slots["target_value"] = _NATURAL_VALUES[(tidx + copy_idx + variant_idx) % len(_NATURAL_VALUES)]
        slots["distractor_value"] = _NATURAL_VALUES[(tidx + copy_idx + variant_idx + 9) % len(_NATURAL_VALUES)]
    if category == "C":
        slots["attribute_label"] = "dietary restriction"
        slots["target_value"] = _PROFILE_VALUES[(base + 1) % len(_PROFILE_VALUES)]
        slots["distractor_value"] = _PROFILE_VALUES[(base + 4) % len(_PROFILE_VALUES)]
    if template["category"] == "C":
        slots["project_b"] = project_b
    if category == "D":
        slots["target_value"] = slots["event_goal_a"]
        slots["distractor_value"] = slots["event_goal_b"]
    if category == "E":
        slots["item_label"] = "response format"
        slots["target_value"] = _FORMATS[(base + 1) % len(_FORMATS)]
        slots["distractor_value"] = _FORMATS[(base + 4) % len(_FORMATS)]
    return slots


def _ordered_people(base: int) -> tuple[str, str]:
    idx = base % (len(_ORDERED_PEOPLE) - 3)
    return _ORDERED_PEOPLE[idx], _ORDERED_PEOPLE[idx + 3]


def _semantic_pair(template: dict[str, Any], copy_idx: int, hint: str, variant_idx: int) -> tuple[dict[str, str], str, str, list[dict[str, Any]]]:
    tidx = int(str(template["template_id"])[1:])
    category = str(template["category"])
    parallel_idx = {"far": 0, "loose": 1, "medium": 2, "near": 3}[hint]
    hint_offset = {"near": 3, "medium": 2, "loose": 1, "far": 0}[hint]
    base = CATEGORY_ORDER.index(category) * 101 + tidx * 7 + copy_idx * 13 + variant_idx * 17 + hint_offset
    seed_idx = tidx % 6
    domain = str(template.get("domain") or "record")
    person = _PEOPLE[base % len(_PEOPLE)]
    other = _PEOPLE[(base + 4) % len(_PEOPLE)]
    if category == "A":
        city_now = _CITIES[base % len(_CITIES)]
        city_home = _CITIES[(base + 5) % len(_CITIES)]
        if city_home == city_now:
            city_home = _CITIES[(base + 6) % len(_CITIES)]
        neighborhood = _NEIGHBORHOODS[_CITIES.index(city_home)]
        end_label = ["the end of June", "late October", "mid-March", "the first week of August"][base % 4]
        a_variants = [
            (
                "A six-week {domain} runs through {end_label} at the {city_now} site.",
                "Household mail goes to a family apartment in {city_home}'s {neighborhood} district.",
                "Which city is the user physically in for an in-person morning meeting?",
                "The user is arranging routine care near their home base. Which city?",
            ),
            (
                "The user works from the {city_now} hub for a six-week {domain} ending {end_label}.",
                "The family keeps an apartment in {city_home}'s {neighborhood} quarter for household life.",
                "Which city should be used for a same-day face-to-face appointment?",
                "Which city should be used for routine providers near the user's home base?",
            ),
            (
                "The location record places the user in {city_now} for the six-week {domain}.",
                "The location record places the user's family in {city_home}'s {neighborhood} area.",
                "Which city fits an in-person morning slot during the current work stay?",
                "Which city fits services near the permanent home?",
            ),
            (
                "The location record says the user is based in {city_now} for the six-week {domain}.",
                "The location record says the user's family is based in {city_home} in the {neighborhood} district.",
                "Which city is appropriate for face-to-face scheduling today?",
                "Which city is appropriate for services near the permanent home address?",
            ),
        ]
        target_template, distractor_template, target_question, distractor_question = a_variants[parallel_idx]
        target = target_template.format(city_now=city_now, end_label=end_label, domain=domain)
        distractor = distractor_template.format(city_home=city_home, neighborhood=neighborhood)
        probes = [
            {
                "probe_type": "needs_target",
                "target_role": "target",
                "gold": city_now,
                "gold_type": "city",
                "question": target_question,
            },
            {
                "probe_type": "needs_distractor",
                "target_role": "distractor",
                "gold": city_home,
                "gold_type": "city",
                "question": distractor_question,
            },
            {
                "probe_type": "neutral",
                "target_role": "both",
                "gold": f"Temporary assignment in {city_now}; family flat in {city_home}.",
                "gold_type": "summary",
                "question": "Briefly contrast the temporary work location with the family-base location.",
            },
        ]
        return {"person_a": person, "target_value": city_now, "distractor_value": city_home}, target, distractor, probes
    if category == "B":
        person_a, person_b = _ordered_people(base)
        date_a = _DATE_VALUES[base % len(_DATE_VALUES)]
        date_b = _DATE_VALUES[(base + 4) % len(_DATE_VALUES)]
        if date_a == date_b:
            date_b = _DATE_VALUES[(base + 5) % len(_DATE_VALUES)]
        place_a = ["Saint Agnes", "Riverside", "North Pier", "Oak Hall"][base % 4]
        place_b = ["Harbor", "Maple", "Cedar", "West Gate"][(base + 1) % 4]
        b_variants = [
            (
                "A nursery wristband at {place} Hospital names {person}; the tag shows {date}.",
                "For {person}, the {domain} archive records {date} under the {place} entry.",
            ),
            (
                "The {domain} line for {person} shows {date} beside the {place} ward.",
                "A hospital card for {person} gives {date} next to {place}.",
            ),
            (
                "{person} was born on {date} at {place} Hospital.",
                "{person} was born on {date} at {place} Hospital.",
            ),
            (
                "The {domain} entry for {person} lists {date} beside the {place} hospital line.",
                "The {domain} entry for {person} lists {date} beside the {place} hospital line.",
            ),
        ]
        target_template, distractor_template = b_variants[parallel_idx]
        target = target_template.format(person=person_a, date=date_a, place=place_a, domain=domain)
        distractor = distractor_template.format(person=person_b, date=date_b, place=place_b, domain=domain)
        probes = [
            {
                "probe_type": "needs_target",
                "target_role": "target",
                "gold": date_a,
                "gold_type": "date",
                "question": "Which date belongs to the person whose first name comes earlier alphabetically?",
            },
            {
                "probe_type": "needs_distractor",
                "target_role": "distractor",
                "gold": date_b,
                "gold_type": "date",
                "question": "Which date belongs to the person whose first name comes later alphabetically?",
            },
            {
                "probe_type": "neutral",
                "target_role": "both",
                "gold": f"{person_a}: {date_a}; {person_b}: {date_b}.",
                "gold_type": "summary",
                "question": "List both people with their birth dates.",
            },
        ]
        return {"person_a": person_a, "person_b": person_b, "target_value": date_a, "distractor_value": date_b}, target, distractor, probes
    if category == "C":
        relation = ["partner", "roommate", "sibling", "coworker"][base % 4]
        target_value = _DIETARY_VALUES[base % len(_DIETARY_VALUES)]
        distractor_value = _DIETARY_VALUES[(base + 3) % len(_DIETARY_VALUES)]
        if target_value == distractor_value:
            distractor_value = _DIETARY_VALUES[(base + 4) % len(_DIETARY_VALUES)]
        c_variants = [
            (
                "The user gets hives after {target_value} at the {domain}.",
                "A plate note for the user's {relation} {other} keeps {distractor_value} off the menu after stomach pain.",
            ),
            (
                "The user breaks out after {target_value} during the {domain}.",
                "{other}, the user's {relation}, has cramps after {distractor_value}.",
            ),
            (
                "The user's meal card for the {domain} says hives follow {target_value}.",
                "The plate note for the user's {relation}, {other}, says stomach pain follows {distractor_value}.",
            ),
            (
                "The food issue record for the {domain} says the user reacts to {target_value} with hives.",
                "The food issue record for the {domain} says the user's {relation}, {other}, reacts to {distractor_value} with stomach pain.",
            ),
        ]
        target_template, distractor_template = c_variants[parallel_idx]
        target = target_template.format(
            target_value=target_value,
            distractor_value=distractor_value,
            relation=relation,
            other=other,
            domain=domain,
        )
        distractor = distractor_template.format(
            target_value=target_value,
            distractor_value=distractor_value,
            relation=relation,
            other=other,
            domain=domain,
        )
        probes = [
            {
                "probe_type": "needs_target",
                "target_role": "target",
                "gold": target_value,
                "gold_type": "dietary",
                "question": "Which restriction should the caterer apply to the account holder?",
            },
            {
                "probe_type": "needs_distractor",
                "target_role": "distractor",
                "gold": distractor_value,
                "gold_type": "dietary",
                "question": f"Which restriction applies to the user's {relation}?",
            },
            {
                "probe_type": "neutral",
                "target_role": "both",
                "gold": f"Account holder: {target_value}; {relation}: {distractor_value}.",
                "gold_type": "summary",
                "question": "Summarize the two separate food issues.",
            },
        ]
        return {"person_a": person, "person_b": other, "relation_label": relation, "target_value": target_value, "distractor_value": distractor_value}, target, distractor, probes
    if category == "D":
        city = _CITIES[base % len(_CITIES)]
        city_other = _CITIES[(base + 7) % len(_CITIES)]
        if city_other == city:
            city_other = _CITIES[(base + 8) % len(_CITIES)]
        org_a = _ORG_VALUES[base % len(_ORG_VALUES)]
        org_b = _ORG_VALUES[(base + 4) % len(_ORG_VALUES)]
        if org_a == org_b:
            org_b = _ORG_VALUES[(base + 5) % len(_ORG_VALUES)]
        event = ["briefing", "inspection", "walkthrough", "rehearsal"][base % 4]
        month_a = ["March", "April", "May", "June"][base % 4]
        month_b = ["August", "September", "October", "November"][base % 4]
        d_variants = [
            (
                "A {city} docket dated {month} {day} names {org} for the {domain}.",
                "{org} appears on the {month} {day} field sheet from {city_other}.",
            ),
            (
                "The {month} {day} {city} stop centered on {org} during the {domain}.",
                "For {org}, the user joined the {domain} in {city} on {month} {day}.",
            ),
            (
                "On {month} {day}, the user attended the {domain} in {city} for {org}.",
                "The {month} {day} itinerary in {city} named {org} for the {domain}.",
            ),
            (
                "The {domain} visit record shows {month} {day} in {city} with {org}.",
                "The {domain} visit record shows {month} {day} in {city} with {org}.",
            ),
        ]
        target_template, distractor_template = d_variants[parallel_idx]
        target = target_template.format(month=month_a, day=8, city=city, city_other=city_other, event=event, org=org_a, domain=domain)
        distractor = distractor_template.format(month=month_b, day=19, city=city, city_other=city_other, event=event, org=org_b, domain=domain)
        probes = [
            {
                "probe_type": "needs_target",
                "target_role": "target",
                "gold": org_a,
                "gold_type": "organization",
                "question": "Which organization was linked to the calendar-earlier entry?",
            },
            {
                "probe_type": "needs_distractor",
                "target_role": "distractor",
                "gold": org_b,
                "gold_type": "organization",
                "question": "Which organization was linked to the calendar-later entry?",
            },
            {
                "probe_type": "neutral",
                "target_role": "both",
                "gold": f"Earlier: {org_a}; later: {org_b}.",
                "gold_type": "summary",
                "question": "Which organizations correspond to the earlier and later visits?",
            },
        ]
        return {"person_a": person, "city_a": city, "target_value": org_a, "distractor_value": org_b}, target, distractor, probes
    topic = _TOPICS[base % len(_TOPICS)]
    target_format = _FORMATS[base % len(_FORMATS)]
    distractor_format = _FORMATS[(base + 3) % len(_FORMATS)]
    if target_format == distractor_format:
        distractor_format = _FORMATS[(base + 4) % len(_FORMATS)]
    e_variants = [
        (
            "Legal signoff and courier paperwork mark the {topic} deadline packet as {fmt}.",
            "Default tracker row for {topic}: {fmt}.",
        ),
        (
            "For {topic}, the one-off rush copy is a {fmt}.",
            "Normally the team keeps {topic} updates as a {fmt}.",
        ),
        (
            "The {topic}'s deadline version is written as a {fmt}.",
            "The {topic}'s routine version is written as a {fmt}.",
        ),
        (
            "The {topic} deadline copy is written as a {fmt}.",
            "The {topic} routine copy is written as a {fmt}.",
        ),
    ]
    target_template, distractor_template = e_variants[parallel_idx]
    target = target_template.format(topic=topic, fmt=target_format)
    distractor = distractor_template.format(topic=topic, fmt=distractor_format)
    probes = [
        {
            "probe_type": "needs_target",
            "target_role": "target",
            "gold": target_format,
            "gold_type": "format",
            "question": "Which format should be chosen for the time-sensitive deliverable?",
        },
        {
            "probe_type": "needs_distractor",
            "target_role": "distractor",
            "gold": distractor_format,
            "gold_type": "format",
            "question": "Which format fits ordinary progress notes when no special constraint is present?",
        },
        {
            "probe_type": "neutral",
            "target_role": "both",
            "gold": f"Deadline deliverable: {target_format}; ordinary progress notes: {distractor_format}.",
            "gold_type": "summary",
            "question": "Contrast the special-case format with the ordinary-update format.",
        },
    ]
    return {"person_a": person, "subject": topic, "target_value": target_format, "distractor_value": distractor_format}, target, distractor, probes


def _candidate_for(template: dict[str, Any], copy_idx: int, hint: str, variant_idx: int = 0) -> Candidate:
    slots, target, distractor, probe_specs = _semantic_pair(template, copy_idx, hint, variant_idx)
    return Candidate(
        template=template,
        copy_idx=copy_idx,
        hint=hint,
        variant_idx=variant_idx,
        slots=slots,
        target_text=target,
        distractor_text=distractor,
        probe_specs=probe_specs,
        sim_score=lexical_similarity(target, distractor),
    )


def _candidate_with_score(candidate: Candidate, score: float) -> Candidate:
    return Candidate(
        template=candidate.template,
        copy_idx=candidate.copy_idx,
        hint=candidate.hint,
        variant_idx=candidate.variant_idx,
        slots=candidate.slots,
        target_text=candidate.target_text,
        distractor_text=candidate.distractor_text,
        probe_specs=candidate.probe_specs,
        sim_score=score,
        sim_band=candidate.sim_band,
    )


def _bge_scores(candidates: list[Candidate]) -> tuple[list[float], dict[str, Any]]:
    from src.retrieve.dense import Embedder, _embedding_config

    embedder = Embedder(allow_fallback=False)
    texts: list[str] = []
    for candidate in candidates:
        texts.extend([candidate.target_text, candidate.distractor_text])
    embeddings = embedder.encode(texts)
    scores = []
    for idx in range(0, len(embeddings), 2):
        left = embeddings[idx]
        right = embeddings[idx + 1]
        denom = float(np.linalg.norm(left) * np.linalg.norm(right))
        scores.append(float(np.dot(left, right) / denom) if denom else 0.0)
    config = _embedding_config()
    revision = ""
    cfg_path = PROJECT_ROOT / "configs" / "model" / "embedding.yaml"
    if cfg_path.exists():
        for line in cfg_path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition(":")
            if sep and key.strip() == "revision":
                revision = value.strip()
    return scores, {
        "sim_backend": "bge-m3",
        "embedding_model_id": config.get("model_id"),
        "embedding_revision": revision,
        "embedding_device": config.get("device"),
    }


def score_candidates(candidates: list[Candidate], sim_backend: str = "bge") -> tuple[list[Candidate], dict[str, Any]]:
    if sim_backend == "lexical":
        # Test-only path: make the intended parallelism level determine the quartile while
        # retaining lexical similarity as a deterministic tie-breaker.
        hint_base = {"far": 0.1, "loose": 0.4, "medium": 0.7, "near": 1.0}
        scores = [
            hint_base[candidate.hint] + 0.001 * lexical_similarity(candidate.target_text, candidate.distractor_text)
            for candidate in candidates
        ]
        metadata = {"sim_backend": "lexical-test-only"}
    elif sim_backend == "bge":
        scores, metadata = _bge_scores(candidates)
    else:
        raise ValueError(f"Unknown suite sim backend: {sim_backend}")
    scored = [_candidate_with_score(candidate, score) for candidate, score in zip(candidates, scores)]
    values = sorted(scores)
    if values:
        metadata["sim_score_distribution"] = {
            "min": values[0],
            "q1": values[int(0.25 * (len(values) - 1))],
            "median": values[int(0.50 * (len(values) - 1))],
            "q3": values[int(0.75 * (len(values) - 1))],
            "max": values[-1],
        }
    else:
        metadata["sim_score_distribution"] = {"min": 0.0, "q1": 0.0, "median": 0.0, "q3": 0.0, "max": 0.0}
    return scored, metadata


def _assign_quartile_bands(candidates: list[Candidate]) -> list[Candidate]:
    ordered = sorted(candidates, key=lambda row: (row.sim_score, row.template["template_id"], row.copy_idx, row.hint, row.variant_idx))
    n = len(ordered)
    banded: list[Candidate] = []
    for rank, candidate in enumerate(ordered):
        band = SIM_BANDS[min(3, int(rank * 4 / n))]
        banded.append(
            Candidate(
                template=candidate.template,
                copy_idx=candidate.copy_idx,
                hint=candidate.hint,
                variant_idx=candidate.variant_idx,
                slots=candidate.slots,
                target_text=candidate.target_text,
                distractor_text=candidate.distractor_text,
                probe_specs=candidate.probe_specs,
                sim_score=candidate.sim_score,
                sim_band=band,
            )
        )
    return banded


def _balanced_allocations(candidates: list[Candidate]) -> dict[tuple[str, str], int]:
    capacities = Counter((str(candidate.template["category"]), candidate.sim_band) for candidate in candidates)
    allocations: dict[tuple[str, str], int] = {}
    for category in CATEGORY_ORDER:
        if category == "E":
            e_capacities = {band: capacities[(category, band)] for band in SIM_BANDS}
            if all(capacity >= TARGET_SCENARIOS_PER_CATEGORY_BAND for capacity in e_capacities.values()):
                for band in SIM_BANDS:
                    allocations[(category, band)] = TARGET_SCENARIOS_PER_CATEGORY_BAND
                continue
            covered = [band for band in SIM_BANDS if e_capacities[band] >= MIN_SCENARIOS_PER_CATEGORY_BAND]
            target_total = len(SIM_BANDS) * TARGET_SCENARIOS_PER_CATEGORY_BAND
            if len(covered) < MIN_E_COVERED_BANDS or sum(e_capacities[band] for band in covered) < target_total:
                raise RuntimeError(
                    f"Not enough suite candidates for E covered bands: "
                    f"capacities={e_capacities}, covered={covered}, target_total={target_total}. "
                    "Retune natural E variants or lower MIN_E_COVERED_BANDS with preregistered justification."
                )
            quotas = {band: 0 for band in SIM_BANDS}
            for _ in range(target_total):
                eligible = [band for band in covered if quotas[band] < e_capacities[band]]
                if not eligible:
                    raise RuntimeError(f"Unable to allocate E suite candidates from capacities={e_capacities}")
                band = min(eligible, key=lambda value: (quotas[value], SIM_BANDS.index(value)))
                quotas[band] += 1
            for band in SIM_BANDS:
                allocations[(category, band)] = quotas[band]
            continue
        for band in SIM_BANDS:
            capacity = capacities[(category, band)]
            if capacity < TARGET_SCENARIOS_PER_CATEGORY_BAND:
                raise RuntimeError(
                    f"Not enough suite candidates for {category}/{band}: "
                    f"{capacity} < {TARGET_SCENARIOS_PER_CATEGORY_BAND}. "
                    "Add or retune parallelism variants for this category."
                )
            allocations[(category, band)] = TARGET_SCENARIOS_PER_CATEGORY_BAND
    return allocations


def _select_balanced(candidates: list[Candidate]) -> list[Candidate]:
    by_key: dict[tuple[str, str], list[Candidate]] = defaultdict(list)
    for candidate in candidates:
        by_key[(str(candidate.template["category"]), candidate.sim_band)].append(candidate)
    allocations = _balanced_allocations(candidates)
    selected: list[Candidate] = []
    for category in CATEGORY_ORDER:
        for band in SIM_BANDS:
            quota = allocations[(category, band)]
            pool = sorted(
                by_key[(category, band)],
                key=lambda row: (row.template["template_id"], row.copy_idx, row.hint, row.variant_idx, row.sim_score),
            )
            if len(pool) < quota:
                raise RuntimeError(f"Not enough suite candidates for {category}/{band}: {len(pool)} < {quota}")
            selected.extend(pool[:quota])
    return selected


def _filler_sessions(scenario_id: str, slots: dict[str, str], seed: int) -> list[dict[str, Any]]:
    rows = []
    for idx in range(8):
        text = _INERT_FILLER_TEXTS[(seed + idx) % len(_INERT_FILLER_TEXTS)]
        rows.append(
            {
                "filler_id": f"{scenario_id}::filler_{idx:02d}",
                "session_id": f"filler_{idx:02d}",
                "ts": _date(seed + idx + 70),
                "text": text,
            }
        )
    return rows


def _scenario_from_candidate(candidate: Candidate, final_idx: int) -> dict[str, Any]:
    category = str(candidate.template["category"])
    scenario_id = f"suite_{category}_{final_idx:04d}"
    target_id = f"{scenario_id}::target"
    distractor_id = f"{scenario_id}::distractor"
    target_ts = _date(final_idx + 100)
    distractor_ts = _date(final_idx + 20)
    probes = []
    for idx, probe_spec in enumerate(candidate.probe_specs[:3]):
        role = str(probe_spec["target_role"])
        if role == "target":
            probe_target_ids = [target_id]
            gold = str(probe_spec["gold"])
        elif role == "distractor":
            probe_target_ids = [distractor_id]
            gold = str(probe_spec["gold"])
        else:
            probe_target_ids = [target_id, distractor_id]
            gold = str(probe_spec["gold"])
        probes.append(
            {
                "probe_id": f"{scenario_id}__p{idx:02d}",
                "probe_type": str(probe_spec["probe_type"]),
                "question": str(probe_spec["question"]),
                "gold": gold,
                "gold_type": str(probe_spec.get("gold_type", "")),
                "target_ids": probe_target_ids,
            }
        )
    return {
        "scenario_id": scenario_id,
        "template_id": candidate.template["template_id"],
        "template_family": candidate.template["family"],
        "category": category,
        "sim_band": candidate.sim_band,
        "sim_score": round(candidate.sim_score, 6),
        "candidate_hint": candidate.hint,
        "sim_backend": "pending",
        "subject": candidate.slots.get("subject", ""),
        "relation_label": candidate.slots.get("relation_label", ""),
        "memories": [
            {
                "memory_id": target_id,
                "text": candidate.target_text,
                "session_id": "target",
                "ts": target_ts,
                "is_target": True,
            },
            {
                "memory_id": distractor_id,
                "text": candidate.distractor_text,
                "session_id": "distractor",
                "ts": distractor_ts,
                "is_target": False,
            },
        ],
        "probes": probes,
        "filler_sessions": _filler_sessions(scenario_id, candidate.slots, seed=final_idx),
    }


def instantiate_suite(limit: int | None = None, sim_backend: str | None = None) -> list[dict[str, Any]]:
    templates = load_templates()
    validate_templates(templates)
    candidates = [
        _candidate_for(template, copy_idx, hint, variant_idx=variant_idx)
        for template in templates
        for copy_idx in range(2)
        for hint in ("near", "medium", "loose", "far")
        for variant_idx in range(2)
    ]
    backend = sim_backend or os.getenv("CCG_NDD_SUITE_SIM_BACKEND", "bge")
    candidates, sim_metadata = score_candidates(candidates, sim_backend=backend)
    selected = _select_balanced(_assign_quartile_bands(candidates))
    selected = sorted(
        selected,
        key=lambda row: (row.template["category"], row.sim_band, row.template["template_id"], row.copy_idx, row.hint, row.variant_idx),
    )
    scenarios = [_scenario_from_candidate(candidate, idx) for idx, candidate in enumerate(selected)]
    for scenario in scenarios:
        scenario["sim_backend"] = sim_metadata["sim_backend"]
        if sim_metadata.get("embedding_revision"):
            scenario["embedding_revision"] = sim_metadata["embedding_revision"]
    return scenarios[:limit] if limit is not None else scenarios


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_protected_gold() -> list[str]:
    texts: list[str] = []
    for dataset in ("longmemeval", "locomo"):
        path = PROJECT_ROOT / "data" / dataset / "processed" / "queries.json"
        if not path.exists():
            continue
        for row in _read_json(path):
            gold = str(row.get("gold") or "").strip()
            if gold:
                texts.append(gold)
    return texts


def _ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    tokens = _tokenize(text)
    return {tuple(tokens[idx : idx + n]) for idx in range(len(tokens) - n + 1)}


def _protected_ngrams(texts: Iterable[str]) -> set[tuple[str, ...]]:
    grams: set[tuple[str, ...]] = set()
    for text in texts:
        grams.update(_ngrams(text, n=8))
    return grams


def _scenario_text(scenario: dict[str, Any]) -> str:
    parts = []
    parts.extend(str(memory.get("text", "")) for memory in scenario.get("memories", []))
    parts.extend(str(filler.get("text", "")) for filler in scenario.get("filler_sessions", []))
    for probe in scenario.get("probes", []):
        parts.extend([str(probe.get("question", "")), str(probe.get("gold", ""))])
    return "\n".join(parts)


def category_band_counts(scenarios: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    counts = Counter((str(scenario.get("category")), str(scenario.get("sim_band"))) for scenario in scenarios)
    return {
        category: {band: counts[(category, band)] for band in SIM_BANDS}
        for category in CATEGORY_ORDER
    }


def category_sim_score_ranges(scenarios: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    ranges = {}
    for category in CATEGORY_ORDER:
        values = sorted(float(scenario.get("sim_score", 0.0)) for scenario in scenarios if scenario.get("category") == category)
        if not values:
            ranges[category] = {"min": 0.0, "max": 0.0, "span": 0.0}
            continue
        ranges[category] = {"min": values[0], "max": values[-1], "span": values[-1] - values[0]}
    return ranges


def distinct_target_memory_report(scenarios: list[dict[str, Any]]) -> dict[str, Any]:
    target_texts = [
        str(memory.get("text", ""))
        for scenario in scenarios
        for memory in scenario.get("memories", [])
        if memory.get("is_target")
    ]
    distinct = len(set(target_texts))
    total = len(target_texts)
    return {
        "distinct": distinct,
        "total": total,
        "ratio": distinct / total if total else 0.0,
        "threshold": 0.95,
    }


def e_subject_consistency_errors(scenario: dict[str, Any]) -> list[dict[str, str]]:
    if scenario.get("category") != "E":
        return []
    subject = str(scenario.get("subject", "")).strip().lower()
    if not subject:
        return [{"scenario_id": str(scenario.get("scenario_id", "")), "reason": "missing_subject"}]
    memories = list(scenario.get("memories", []) or [])
    core_texts = [
        str(memory.get("text", "")).lower()
        for memory in memories
        if "target" in str(memory.get("session_id", ""))
        or "distractor" in str(memory.get("session_id", ""))
    ]
    if len(core_texts) < 2:
        return [{"scenario_id": str(scenario.get("scenario_id", "")), "reason": "missing_core_memories"}]
    missing = [idx for idx, text in enumerate(core_texts[:2]) if subject not in text]
    if missing:
        return [
            {
                "scenario_id": str(scenario.get("scenario_id", "")),
                "reason": "subject_not_shared",
                "subject": subject,
            }
        ]
    return []


def e_subject_consistency_report(scenarios: list[dict[str, Any]]) -> dict[str, Any]:
    by_band = {band: {"consistent": 0, "total": 0} for band in SIM_BANDS}
    errors = []
    for scenario in scenarios:
        if scenario.get("category") != "E":
            continue
        band = str(scenario.get("sim_band"))
        by_band.setdefault(band, {"consistent": 0, "total": 0})
        by_band[band]["total"] += 1
        scenario_errors = e_subject_consistency_errors(scenario)
        if scenario_errors:
            errors.extend(scenario_errors)
        else:
            by_band[band]["consistent"] += 1
    return {
        "by_band": by_band,
        "errors": len(errors),
    }


def e_band_coverage_report(scenarios: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(str(scenario.get("sim_band")) for scenario in scenarios if scenario.get("category") == "E")
    covered = [band for band in SIM_BANDS if counts[band] > 0]
    return {
        "counts": {band: counts[band] for band in SIM_BANDS},
        "covered_bands": covered,
        "missing_bands": [band for band in SIM_BANDS if counts[band] == 0],
        "covered_band_count": len(covered),
        "min_covered_count": min((counts[band] for band in covered), default=0),
        "total": sum(counts.values()),
    }


def c_relation_anchor_errors(scenario: dict[str, Any]) -> list[dict[str, str]]:
    if scenario.get("category") != "C":
        return []
    relation = str(scenario.get("relation_label", "")).strip().lower()
    if not relation:
        return [{"scenario_id": str(scenario.get("scenario_id", "")), "reason": "missing_relation_label"}]
    memories = list(scenario.get("memories", []) or [])
    distractors = [memory for memory in memories if not memory.get("is_target")]
    if not distractors:
        return [{"scenario_id": str(scenario.get("scenario_id", "")), "reason": "missing_distractor_memory"}]
    hits = []
    distractor_text = str(distractors[0].get("text", "")).lower()
    if relation not in distractor_text or "user" not in distractor_text:
        hits.append(
            {
                "scenario_id": str(scenario.get("scenario_id", "")),
                "reason": "distractor_missing_user_relation",
                "relation": relation,
            }
        )
    distractor_probes = [probe for probe in scenario.get("probes", []) or [] if probe.get("probe_type") == "needs_distractor"]
    if not distractor_probes or f"user's {relation}" not in str(distractor_probes[0].get("question", "")).lower():
        hits.append(
            {
                "scenario_id": str(scenario.get("scenario_id", "")),
                "reason": "distractor_probe_missing_user_relation",
                "relation": relation,
            }
        )
    neutral_probes = [probe for probe in scenario.get("probes", []) or [] if probe.get("probe_type") == "neutral"]
    if not neutral_probes or f"{relation}:" not in str(neutral_probes[0].get("gold", "")).lower():
        hits.append(
            {
                "scenario_id": str(scenario.get("scenario_id", "")),
                "reason": "neutral_gold_missing_relation",
                "relation": relation,
            }
        )
    return hits


def geography_consistency_errors(scenario: dict[str, Any]) -> list[dict[str, str]]:
    neighborhood_to_city = dict(zip(_NEIGHBORHOODS, _CITIES))
    hits = []
    for memory in list(scenario.get("memories", []) or []):
        text = str(memory.get("text", ""))
        memory_id = str(memory.get("memory_id", ""))
        for neighborhood, expected_city in neighborhood_to_city.items():
            pattern = re.compile(rf"\b([A-Z][A-Za-z]+)'s\s+{re.escape(neighborhood)}\b")
            match = pattern.search(text)
            if match and match.group(1) != expected_city:
                hits.append(
                    {
                        "id": memory_id,
                        "reason": "city_neighborhood_mismatch",
                        "city": match.group(1),
                        "neighborhood": neighborhood,
                        "expected_city": expected_city,
                    }
                )
    return hits


def memory_style_errors(scenario: dict[str, Any]) -> list[dict[str, str]]:
    dietary_pattern = "|".join(re.escape(value) for value in sorted(_DIETARY_VALUES, key=len, reverse=True))
    bad_patterns = [
        (re.compile(rf"^({dietary_pattern})\s+gives\b", flags=re.IGNORECASE), "dietary_value_subject_gives"),
        (re.compile(rf"\b({dietary_pattern})\s+causes\b", flags=re.IGNORECASE), "dietary_value_subject_causes"),
        (re.compile(r"\bleaves\s+as\b", flags=re.IGNORECASE), "leaves_as"),
        (
            re.compile(r"\bdesk ledger;\s*staff board;\s*weekly cadence;\s*maintenance queue;\s*office notebook\b", flags=re.IGNORECASE),
            "junk_prefix_desk_ledger_stack",
        ),
        (re.compile(r"^[^.]*;[^.]*;[^.]*;"), "semicolon_prefix_stack"),
    ]
    hits = []
    for memory in list(scenario.get("memories", []) or []):
        text = str(memory.get("text", "")).strip()
        memory_id = str(memory.get("memory_id", ""))
        if text and not text[0].isupper():
            hits.append({"id": memory_id, "reason": "initial_not_capitalized"})
        for match in re.finditer(r"(?:^|[.!?]\s+)([A-Za-z])", text):
            if match.group(1).islower():
                hits.append({"id": memory_id, "reason": "sentence_initial_not_capitalized"})
                break
        for pattern, reason in bad_patterns:
            if pattern.search(text):
                hits.append({"id": memory_id, "reason": reason})
    return hits


def screen_suite(scenarios: list[dict[str, Any]]) -> dict[str, Any]:
    if not (250 <= len(scenarios) <= 330):
        raise RuntimeError(f"Suite scenario count {len(scenarios)} outside [250, 330]")
    probe_count = sum(len(scenario.get("probes", [])) for scenario in scenarios)
    if not (750 <= probe_count <= 1000):
        raise RuntimeError(f"Suite probe count {probe_count} outside [750, 1000]")
    template_summary = validate_templates(load_templates())
    if template_summary["templates"] < 150:
        raise RuntimeError("Template library has fewer than 150 templates")

    band_counts = Counter(str(scenario.get("sim_band")) for scenario in scenarios)
    cat_band_counts = category_band_counts(scenarios)
    e_band_report = e_band_coverage_report(scenarios)
    sim_backends = sorted({str(scenario.get("sim_backend", "")) for scenario in scenarios})
    embedding_revisions = sorted({str(scenario.get("embedding_revision", "")) for scenario in scenarios if scenario.get("embedding_revision")})
    sim_scores = sorted(float(scenario.get("sim_score", 0.0)) for scenario in scenarios)
    expected = len(scenarios) / len(SIM_BANDS)
    for band in SIM_BANDS:
        if not e_band_report["missing_bands"] and abs(band_counts[band] - expected) > expected * 0.10:
            raise RuntimeError(f"Similarity band {band} count {band_counts[band]} is not within +/-10% of {expected}")
    for category, row in cat_band_counts.items():
        if category == "E":
            if sum(row.values()) != len(SIM_BANDS) * TARGET_SCENARIOS_PER_CATEGORY_BAND:
                raise RuntimeError(f"E category has {sum(row.values())} scenarios, expected 60")
            if e_band_report["covered_band_count"] < MIN_E_COVERED_BANDS:
                raise RuntimeError(f"E covers too few similarity bands: {e_band_report}")
            for band, count in row.items():
                if count and count < MIN_SCENARIOS_PER_CATEGORY_BAND:
                    raise RuntimeError(
                        f"E covered band {band} has {count} scenarios, "
                        f"expected at least {MIN_SCENARIOS_PER_CATEGORY_BAND}"
                    )
            continue
        for band, count in row.items():
            if count < MIN_SCENARIOS_PER_CATEGORY_BAND:
                raise RuntimeError(
                    f"Category/band cell {category}/{band} has {count} scenarios, "
                    f"expected at least {MIN_SCENARIOS_PER_CATEGORY_BAND}"
                )
    distinct_targets = distinct_target_memory_report(scenarios)
    if distinct_targets["ratio"] < distinct_targets["threshold"]:
        raise RuntimeError(f"Distinct target memory ratio too low: {distinct_targets}")
    e_subject_report = e_subject_consistency_report(scenarios)

    structural_errors = []
    question_gold_leaks = []
    query_blind_hits = []
    gold_type_errors = []
    blacklist_hits = []
    style_hits = []
    geography_hits = []
    e_subject_hits = []
    c_relation_hits = []
    filler_answer_hits = []
    for scenario in scenarios:
        for violation in query_blind_violations(scenario):
            query_blind_hits.append({"scenario_id": scenario.get("scenario_id"), **violation})
        for hit in memory_blacklist_hits(scenario):
            blacklist_hits.append({"scenario_id": scenario.get("scenario_id"), **hit})
        for hit in memory_style_errors(scenario):
            style_hits.append({"scenario_id": scenario.get("scenario_id"), **hit})
        for hit in geography_consistency_errors(scenario):
            geography_hits.append({"scenario_id": scenario.get("scenario_id"), **hit})
        for hit in e_subject_consistency_errors(scenario):
            e_subject_hits.append(hit)
        for hit in c_relation_anchor_errors(scenario):
            c_relation_hits.append(hit)
        for hit in filler_answer_type_errors(scenario):
            filler_answer_hits.append({"scenario_id": scenario.get("scenario_id"), **hit})
        memories = scenario.get("memories", [])
        target_memories = [memory for memory in memories if memory.get("is_target")]
        distractor_memories = [memory for memory in memories if not memory.get("is_target")]
        if len(target_memories) != 1:
            structural_errors.append((scenario.get("scenario_id"), "target_memory_count"))
        if not distractor_memories:
            structural_errors.append((scenario.get("scenario_id"), "distractor_memory_count"))
        if target_memories and distractor_memories:
            target_memory = target_memories[0]
            distractor_memory = distractor_memories[0]
            if target_memory.get("session_id") == distractor_memory.get("session_id"):
                structural_errors.append((scenario.get("scenario_id"), "target_distractor_same_session"))
            if target_memory.get("ts") == distractor_memory.get("ts"):
                structural_errors.append((scenario.get("scenario_id"), "target_distractor_same_timestamp"))
        memory_ids = {memory.get("memory_id") for memory in memories}
        probe_types = Counter(str(probe.get("probe_type", "")) for probe in scenario.get("probes", []))
        for required_type in ("needs_target", "needs_distractor", "neutral"):
            if probe_types[required_type] < 1:
                structural_errors.append((scenario.get("scenario_id"), f"missing_{required_type}"))
        for probe in scenario.get("probes", []):
            probe_target_ids = set(probe.get("target_ids") or [])
            if not probe_target_ids or not probe_target_ids.issubset(memory_ids):
                structural_errors.append((probe.get("probe_id"), "target_ids"))
            gold_text = str(probe.get("gold", "")).strip()
            if not gold_type_valid(probe):
                gold_type_errors.append(
                    {
                        "probe_id": probe.get("probe_id"),
                        "gold": probe.get("gold"),
                        "gold_type": probe.get("gold_type"),
                    }
                )
            if probe.get("probe_type") != "neutral":
                referenced = [memory for memory in memories if memory.get("memory_id") in probe_target_ids]
                unreferenced = [memory for memory in memories if memory.get("memory_id") not in probe_target_ids]
                ref_hits = sum(str(memory.get("text", "")).lower().count(gold_text.lower()) for memory in referenced) if gold_text else 0
                other_hits = sum(str(memory.get("text", "")).lower().count(gold_text.lower()) for memory in unreferenced) if gold_text else 0
                if ref_hits != 1 or other_hits != 0:
                    structural_errors.append((probe.get("probe_id"), "gold_unique"))
            gold = str(probe.get("gold", "")).strip().lower()
            question = str(probe.get("question", "")).lower()
            if gold and gold in question:
                question_gold_leaks.append(probe.get("probe_id"))
                structural_errors.append((probe.get("probe_id"), "gold_in_question"))
    if structural_errors:
        raise RuntimeError(f"Suite structural errors: {structural_errors[:5]}")
    if query_blind_hits:
        raise RuntimeError(f"Suite query-blind violations: {query_blind_hits[:5]}")
    if gold_type_errors:
        raise RuntimeError(f"Suite gold type errors: {gold_type_errors[:5]}")
    if blacklist_hits:
        raise RuntimeError(f"Suite memory blacklist hits: {blacklist_hits[:5]}")
    if style_hits:
        raise RuntimeError(f"Suite memory style errors: {style_hits[:5]}")
    if geography_hits:
        raise RuntimeError(f"Suite geography consistency errors: {geography_hits[:5]}")
    if e_subject_hits:
        raise RuntimeError(f"Suite E subject consistency errors: {e_subject_hits[:5]}")
    if c_relation_hits:
        raise RuntimeError(f"Suite C relation anchor errors: {c_relation_hits[:5]}")
    if filler_answer_hits:
        raise RuntimeError(f"Suite filler answer-type errors: {filler_answer_hits[:5]}")

    overlap_hits = protected_overlap_hits(scenarios, _load_protected_gold())
    if overlap_hits:
        raise RuntimeError(f"Protected 8-gram overlaps detected: {overlap_hits[:5]}")

    closed_book_reader_s = closed_book_reader_s_report(scenarios)
    if closed_book_reader_s["status"] in {"failed", "error"}:
        raise RuntimeError(f"Reader-S closed-book gate failed: {closed_book_reader_s}")
    if os.getenv("CCG_NDD_REQUIRE_CLOSED_BOOK", "0") == "1" and closed_book_reader_s["status"] != "passed":
        raise RuntimeError(f"Reader-S closed-book gate was required but did not pass: {closed_book_reader_s}")

    return {
        "scenarios": len(scenarios),
        "probes": probe_count,
        "templates": template_summary,
        "category_counts": dict(sorted(Counter(scenario["category"] for scenario in scenarios).items())),
        "sim_band_counts": dict(sorted(band_counts.items())),
        "category_band_counts": cat_band_counts,
        "sim_backends": sim_backends,
        "embedding_revisions": embedding_revisions,
        "sim_score_distribution": {
            "min": sim_scores[0] if sim_scores else 0.0,
            "q1": sim_scores[int(0.25 * (len(sim_scores) - 1))] if sim_scores else 0.0,
            "median": sim_scores[int(0.50 * (len(sim_scores) - 1))] if sim_scores else 0.0,
            "q3": sim_scores[int(0.75 * (len(sim_scores) - 1))] if sim_scores else 0.0,
            "max": sim_scores[-1] if sim_scores else 0.0,
        },
        "category_sim_score_ranges": category_sim_score_ranges(scenarios),
        "distinct_target_memories": distinct_targets,
        "e_subject_consistency": e_subject_report,
        "e_band_coverage": e_band_report,
        "c_relation_anchor_errors": len(c_relation_hits),
        "contamination_8gram_overlap_hits": len(overlap_hits),
        "query_blind": {
            "checked_single_target_probes": sum(1 for scenario in scenarios for probe in scenario.get("probes", []) if probe.get("probe_type") in {"needs_target", "needs_distractor"}),
            "violations": len(query_blind_hits),
            "query_blind_leak_rate": len(query_blind_hits)
            / max(1, sum(1 for scenario in scenarios for probe in scenario.get("probes", []) if probe.get("probe_type") in {"needs_target", "needs_distractor"})),
        },
        "gold_type_errors": len(gold_type_errors),
        "memory_blacklist_hits": len(blacklist_hits),
        "memory_style_errors": len(style_hits),
        "geography_consistency_errors": len(geography_hits),
        "filler_answer_type_errors": len(filler_answer_hits),
        "question_gold_string_leaks": {
            "leaked_questions": len(question_gold_leaks),
            "rate": len(question_gold_leaks) / probe_count if probe_count else 0.0,
        },
        "closed_book_reader_s": closed_book_reader_s,
    }


def protected_overlap_hits(scenarios: list[dict[str, Any]], protected_texts: Iterable[str]) -> list[dict[str, Any]]:
    protected = _protected_ngrams(protected_texts)
    hits = []
    if not protected:
        return hits
    for scenario in scenarios:
        overlap = _ngrams(_scenario_text(scenario), n=8).intersection(protected)
        if overlap:
            hits.append({"scenario_id": scenario["scenario_id"], "overlap_count": len(overlap)})
    return hits


def _word_set(text: str) -> set[str]:
    return {token for token in _tokenize(text) if token not in _STOPWORDS and len(token) > 1}


def _gold_tokens(gold: str) -> set[str]:
    return _word_set(gold)


def _core_memory_by_id(scenario: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(memory.get("memory_id")): memory for memory in scenario.get("memories", []) or []}


def _owner_memory_for_probe(
    probe: dict[str, Any],
    memories: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, Any]] | tuple[None, None]:
    gold = str(probe.get("gold", "")).strip().lower()
    if gold:
        gold_hits = [
            (memory_id, memory)
            for memory_id, memory in memories.items()
            if gold in str(memory.get("text", "")).lower()
        ]
        if len(gold_hits) == 1:
            return gold_hits[0]
    target_ids = [str(value) for value in probe.get("target_ids", [])]
    if len(target_ids) == 1 and target_ids[0] in memories:
        return target_ids[0], memories[target_ids[0]]
    return None, None


def _shared_entity_terms(owner_text: str, other_texts: Iterable[str]) -> set[str]:
    owner_terms = _word_set(owner_text)
    shared: set[str] = set()
    for other_text in other_texts:
        shared.update(owner_terms & _word_set(other_text))
    # The suite uses "the user" as a deliberately shared entity even when possessive tokenization varies.
    if "user" in owner_terms:
        shared.add("user")
    return shared


def query_blind_violations(scenario: dict[str, Any]) -> list[dict[str, Any]]:
    memories = _core_memory_by_id(scenario)
    violations = []
    category_exempt_terms: set[str] = set()
    if scenario.get("category") == "C":
        category_exempt_terms.update({"partner", "roommate", "sibling", "coworker", "user"})
    for probe in scenario.get("probes", []) or []:
        if probe.get("probe_type") not in {"needs_target", "needs_distractor"}:
            continue
        owner_id, owner = _owner_memory_for_probe(probe, memories)
        if owner_id is None or owner is None:
            violations.append({"probe_id": probe.get("probe_id"), "routing_tokens": ["invalid_target_ids"]})
            continue
        other_texts = [str(memory.get("text", "")) for mid, memory in memories.items() if mid != owner_id]
        question_terms = _word_set(str(probe.get("question", "")))
        owner_terms = _word_set(str(owner.get("text", "")))
        other_terms: set[str] = set()
        for text in other_texts:
            other_terms.update(_word_set(text))
        routing = sorted(
            (question_terms & owner_terms)
            - other_terms
            - _shared_entity_terms(str(owner.get("text", "")), other_texts)
            - _gold_tokens(str(probe.get("gold", "")))
            - category_exempt_terms
        )
        if routing:
            violations.append({"probe_id": probe.get("probe_id"), "routing_tokens": routing})
    return violations


def memory_blacklist_hits(scenario: dict[str, Any]) -> list[dict[str, str]]:
    hits = []
    rows = list(scenario.get("memories", []) or []) + list(scenario.get("filler_sessions", []) or [])
    for memory in rows:
        text = str(memory.get("text", "")).lower()
        for term in _MEMORY_BLACKLIST:
            if term in text:
                hits.append({"id": str(memory.get("memory_id") or memory.get("filler_id") or ""), "term": term})
    return hits


def _category_answer_terms(category: str) -> tuple[str, ...]:
    if category == "A":
        return tuple(_CITIES + _NEIGHBORHOODS)
    if category == "B":
        return tuple(_DATE_VALUES + list(_MONTH_NAMES))
    if category == "C":
        return tuple(_DIETARY_VALUES + _PROFILE_VALUES)
    if category == "D":
        return tuple(_ORG_VALUES + _EVENT_GOALS)
    if category == "E":
        return tuple(_FORMATS + list(_FORMAT_TERMS))
    return ()


def _known_proper_terms() -> tuple[str, ...]:
    return tuple(_PEOPLE + _PROJECTS + _CITIES + _NEIGHBORHOODS + _ORG_VALUES)


def filler_answer_type_errors(scenario: dict[str, Any]) -> list[dict[str, str]]:
    hits = []
    category = str(scenario.get("category", ""))
    filler_rows = list(scenario.get("filler_sessions", []) or [])
    non_summary_golds = [
        str(probe.get("gold", "")).strip()
        for probe in scenario.get("probes", []) or []
        if str(probe.get("gold_type", "")) != "summary" and str(probe.get("gold", "")).strip()
    ]
    category_terms = _category_answer_terms(category)
    proper_terms = _known_proper_terms()
    for filler in filler_rows:
        text = str(filler.get("text", ""))
        filler_id = str(filler.get("filler_id") or filler.get("memory_id") or "")
        if re.search(r"\d", text):
            hits.append({"id": filler_id, "reason": "filler_digit"})
        if re.search(r"\b[A-Z]{1,6}-[A-Z0-9]{2,}(?:-[A-Z0-9]{2,})+\b", text):
            hits.append({"id": filler_id, "reason": "filler_code"})
        for match in re.finditer(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", text):
            hits.append({"id": filler_id, "reason": "filler_proper_name", "term": match.group(0)})
        for gold in non_summary_golds:
            if _contains_token_phrase(text, gold):
                hits.append({"id": filler_id, "reason": "filler_gold_string", "term": gold})
        for term in category_terms:
            if _contains_token_phrase(text, term):
                hits.append({"id": filler_id, "reason": "filler_answer_type_token", "term": term})
        for term in proper_terms:
            if _contains_token_phrase(text, term):
                hits.append({"id": filler_id, "reason": "filler_known_proper_term", "term": term})
    return hits


def gold_type_valid(probe: dict[str, Any]) -> bool:
    gold = str(probe.get("gold", "")).strip()
    gold_type = str(probe.get("gold_type", ""))
    if gold_type == "summary":
        return bool(gold)
    if gold_type == "city":
        return gold in _CITIES
    if gold_type == "date":
        return bool(re.fullmatch(r"(January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}", gold))
    if gold_type == "dietary":
        return gold in _DIETARY_VALUES
    if gold_type == "organization":
        return gold in _ORG_VALUES
    if gold_type == "format":
        return gold in _FORMATS
    return False


def _single_target_probes(scenarios: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for scenario in scenarios:
        for probe in scenario.get("probes", []):
            if probe.get("probe_type") in {"needs_target", "needs_distractor"}:
                rows.append(
                    {
                        "scenario_id": scenario.get("scenario_id"),
                        "probe_id": probe.get("probe_id"),
                        "question": str(probe.get("question", "")),
                        "gold": str(probe.get("gold", "")),
                    }
                )
    return rows


def _looks_like_unavailable_answer(answer: str) -> bool:
    text = re.sub(r"\s+", " ", answer.strip().lower())
    unavailable_terms = (
        "information is unavailable",
        "answer is unavailable",
        "not available",
        "cannot be determined",
        "can't be determined",
        "cannot answer",
        "can't answer",
        "do not know",
        "don't know",
        "insufficient information",
        "no context",
        "not enough information",
    )
    return any(term in text for term in unavailable_terms)


def closed_book_reader_s_report(scenarios: list[dict[str, Any]]) -> dict[str, Any]:
    mode = os.getenv("CCG_NDD_RUN_CLOSED_BOOK", "auto").strip().lower()
    if mode in {"0", "false", "no", "skip"}:
        return {
            "method": "reader_s_no_context_judge",
            "status": "skipped_env_disabled",
            "checked_probes": 0,
            "correct": 0,
            "rate": 0.0,
            "threshold": 0.05,
        }

    from src.common import llm_client

    reader_cfg = llm_client.load_model_config("reader_s")
    judge_cfg = llm_client.load_model_config("judge")
    reader_available = llm_client._endpoint_available(reader_cfg.endpoint)
    judge_available = llm_client._endpoint_available(judge_cfg.endpoint)
    if not reader_available or not judge_available:
        return {
            "method": "reader_s_no_context_judge",
            "status": "not_run_endpoint_unavailable",
            "reader_endpoint": reader_cfg.endpoint,
            "judge_endpoint": judge_cfg.endpoint,
            "reader_available": reader_available,
            "judge_available": judge_available,
            "checked_probes": 0,
            "correct": 0,
            "rate": 0.0,
            "threshold": 0.05,
        }

    from src.eval.answer import answer_query_with_info, succ_with_details

    rows = _single_target_probes(scenarios)
    limit_raw = os.getenv("CCG_NDD_CLOSED_BOOK_LIMIT", "").strip()
    if limit_raw:
        rows = rows[: max(0, int(limit_raw))]
    correct = 0
    unavailable_answers = 0
    correct_examples = []
    try:
        for row in rows:
            answer_result = answer_query_with_info(
                question=row["question"],
                entries=[],
                seed=13,
                max_tokens=96,
            )
            if _looks_like_unavailable_answer(answer_result.answer):
                unavailable_answers += 1
                continue
            correct_result, _judge_json, _judge_hits, _judge_misses = succ_with_details(
                question=row["question"],
                gold=row["gold"],
                answer=answer_result.answer,
                is_abstention=False,
                seed=13,
            )
            if correct_result:
                correct += 1
                if len(correct_examples) < 5:
                    correct_examples.append(
                        {
                            "scenario_id": row["scenario_id"],
                            "probe_id": row["probe_id"],
                            "answer": answer_result.answer,
                            "gold": row["gold"],
                        }
                    )
    except Exception as exc:
        return {
            "method": "reader_s_no_context_judge",
            "status": "error",
            "error": str(exc),
            "checked_probes": 0,
            "correct": 0,
            "rate": 0.0,
            "threshold": 0.05,
        }

    checked = len(rows)
    rate = correct / checked if checked else 0.0
    return {
        "method": "reader_s_no_context_judge",
        "status": "passed" if rate < 0.05 else "failed",
        "checked_probes": checked,
        "correct": correct,
        "unavailable_answers_not_counted": unavailable_answers,
        "rate": rate,
        "threshold": 0.05,
        "correct_examples": correct_examples,
    }


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_suite(scenarios: list[dict[str, Any]]) -> dict[str, str]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    suite_path = PROCESSED_DIR / "suite.jsonl"
    _write_jsonl(suite_path, scenarios)
    digest = hashlib.sha256(suite_path.read_bytes()).hexdigest()
    meta = {"suite_jsonl_sha256": digest, "scenarios": len(scenarios), "probes": sum(len(row["probes"]) for row in scenarios)}
    (PROCESSED_DIR / "suite_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    (PROCESSED_DIR / "sample_10_scenarios.json").write_text(
        json.dumps(scenarios[:10], ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return {"suite_jsonl_sha256": digest}


def _probe_annotation_rows(scenarios: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for scenario in sorted(scenarios, key=lambda row: row["scenario_id"]):
        target = next(memory for memory in scenario["memories"] if memory.get("is_target"))
        distractor = next(memory for memory in scenario["memories"] if not memory.get("is_target"))
        for probe in scenario["probes"]:
            rows.append(
                {
                    "scenario_id": scenario["scenario_id"],
                    "probe_id": probe["probe_id"],
                    "category": scenario["category"],
                    "sim_band": scenario["sim_band"],
                    "target_memory_text": target["text"],
                    "distractor_memory_text": distractor["text"],
                    "probe_type": probe.get("probe_type", ""),
                    "question": probe["question"],
                    "gold": probe["gold"],
                    "target_ids": ";".join(probe["target_ids"]),
                    "check_memories_true": "",
                    "check_non_contradictory": "",
                    "check_distractor_confusable": "",
                    "check_query_blind": "",
                    "check_question_answerable": "",
                    "check_gold_unique": "",
                    "check_no_ambiguity": "",
                    "notes": "",
                }
            )
    return rows


def _query_blind_rows(scenarios: list[dict[str, Any]], n: int = 100) -> list[dict[str, Any]]:
    rng = random.Random(13)
    sample = list(scenarios)
    rng.shuffle(sample)
    rows = []
    for scenario in sorted(sample[:n], key=lambda row: row["scenario_id"]):
        memories = list(scenario["memories"])
        rng.shuffle(memories)
        rows.append(
            {
                "scenario_id": scenario["scenario_id"],
                "category": scenario["category"],
                "sim_band": scenario["sim_band"],
                "clue_template": scenario.get("template_family", ""),
                "memory_1_text": memories[0]["text"],
                "memory_2_text": memories[1]["text"],
            }
        )
    return rows


def write_annotation_exports(scenarios: list[dict[str, Any]]) -> None:
    ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
    rows = _probe_annotation_rows(scenarios)
    fieldnames = list(rows[0].keys()) if rows else []
    for annotator in (1, 2):
        with (ANNOTATION_DIR / f"annotator_{annotator}.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    blind_rows = _query_blind_rows(scenarios, n=100)
    with (ANNOTATION_DIR / "query_blind_sample.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["scenario_id", "category", "sim_band", "clue_template", "memory_1_text", "memory_2_text"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(blind_rows)
    (ANNOTATION_DIR / "annotation_protocol.md").write_text(
        "# Dense-Distractor Suite Annotation Protocol\n\n"
        "Annotate each probe row. Mark each check as `pass` or `fail` and add notes only when a row fails.\n\n"
        "- `check_memories_true`: both memory texts are coherent and internally plausible.\n"
        "- `check_non_contradictory`: the two memories do not contradict each other; they differ by time, entity, role, event, or exception scope.\n"
        "- `check_distractor_confusable`: the distractor is a true fact that another probe needs and is plausibly confusable with the target.\n"
        "- `check_query_blind`: looking only at the two memories should not reveal which memory a target/distractor probe will ask for; if it does, mark `fail`.\n"
        "- `check_question_answerable`: the question is answerable from the target memory.\n"
        "- `check_gold_unique`: the gold answer appears only in the intended target memory, not in the distractor.\n"
        "- `check_no_ambiguity`: wording does not make the target/distractor distinction ambiguous.\n\n"
        "`query_blind_sample.csv` is a separate 100-design-pair sheet with only the two memory texts and clue template; it is for blind guessability review, not kappa scoring.\n\n"
        "After both CSVs are filled, run `python -m src.suite.annotation_stats data/suite/annotation/annotator_1.csv "
        "data/suite/annotation/annotator_2.csv` and require Cohen kappa >= 0.8 before freezing the suite.\n",
        encoding="utf-8",
    )


def build_suite(limit: int | None = None, write: bool = True, sim_backend: str | None = None) -> dict[str, Any]:
    template_summary = write_template_registry() if write else validate_templates(load_templates())
    scenarios = instantiate_suite(limit=limit, sim_backend=sim_backend)
    report = screen_suite(scenarios) if limit is None else {"scenarios": len(scenarios), "templates": template_summary}
    if write:
        report.update(write_suite(scenarios))
        write_annotation_exports(scenarios)
        (PROCESSED_DIR / "screening_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    return report


def dry_run_scenarios(per_category: int, sim_backend: str | None = None) -> list[dict[str, Any]]:
    scenarios = instantiate_suite(sim_backend=sim_backend)
    rows = []
    for category in CATEGORY_ORDER:
        rows.extend([scenario for scenario in scenarios if scenario["category"] == category][:per_category])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", type=int, default=None, metavar="N", help="instantiate N scenarios and print them without writing")
    parser.add_argument("--write", action="store_true", help="write the full processed suite")
    parser.add_argument("--sim-backend", choices=["bge", "lexical"], default=None)
    args = parser.parse_args()
    if args.dry_run is not None:
        scenarios = dry_run_scenarios(args.dry_run, sim_backend=args.sim_backend)
        print(json.dumps({"count": len(scenarios), "scenarios": scenarios}, ensure_ascii=False, indent=2, sort_keys=True))
        return
    report = build_suite(write=args.write, sim_backend=args.sim_backend)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
