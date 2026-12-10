from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CATEGORY_ORDER = ("A", "B", "C", "D", "E")
TEMPLATES_PER_CATEGORY = 30


@dataclass(frozen=True)
class TemplateSpec:
    template_id: str
    category: str
    memory_a_slots: list[str]
    memory_b_slots: list[str]
    probe_templates: list[str]
    probe_specs: list[dict[str, str]]
    gold_fn: str
    target_template: str
    distractor_templates: dict[str, str]
    answer_slot: str
    distractor_answer_slot: str
    family: str
    domain: str
    parallelism_bands: dict[str, str]


_DOMAINS = {
    "A": [
        "office assignment",
        "lab placement",
        "clinic rotation",
        "museum residency",
        "warehouse cover",
        "campus project",
        "studio booking",
        "vendor visit",
        "school placement",
        "library project",
        "gallery support",
        "transit trial",
        "market review",
        "archive shift",
        "festival desk",
        "garden build",
        "policy sprint",
        "theater run",
        "clinic intake",
        "training block",
        "research visit",
        "repair crew",
        "donor tour",
        "safety post",
        "kitchen trial",
        "rail survey",
        "press visit",
        "book fair",
        "studio audit",
        "harbor check",
    ],
    "B": [
        "birth file",
        "family card",
        "school form",
        "clinic intake",
        "passport note",
        "registry page",
        "class roster",
        "club record",
        "team sheet",
        "camp file",
        "alumni card",
        "festival badge",
        "library form",
        "housing file",
        "mentor sheet",
        "donor card",
        "training list",
        "travel file",
        "clinic form",
        "archive card",
        "member sheet",
        "course file",
        "studio form",
        "rental page",
        "sports card",
        "survey file",
        "insurance page",
        "language form",
        "access list",
        "volunteer card",
    ],
    "C": [
        "catering card",
        "dinner booking",
        "conference meal",
        "school lunch",
        "flight meal",
        "clinic menu",
        "retreat kitchen",
        "festival food",
        "team dinner",
        "hotel breakfast",
        "studio snacks",
        "training lunch",
        "museum reception",
        "garden picnic",
        "vendor supper",
        "camp kitchen",
        "library event",
        "rail buffet",
        "market tasting",
        "policy dinner",
        "donor meal",
        "workshop food",
        "gallery cafe",
        "press lunch",
        "kitchen roster",
        "school trip",
        "theater snacks",
        "clinic catering",
        "harbor meal",
        "archive reception",
    ],
    "D": [
        "client briefing",
        "site inspection",
        "handoff rehearsal",
        "archive review",
        "training visit",
        "vendor meeting",
        "gallery walk",
        "prototype demo",
        "grant interview",
        "lab tour",
        "press preview",
        "school visit",
        "fundraiser stop",
        "market survey",
        "stage rehearsal",
        "equipment pickup",
        "policy workshop",
        "museum consult",
        "field interview",
        "book launch",
        "clinic audit",
        "garden walkthrough",
        "rail briefing",
        "studio consult",
        "kitchen trial",
        "safety drill",
        "neighborhood forum",
        "festival check",
        "warehouse review",
        "library program",
    ],
    "E": [
        "grant brief",
        "clinic update",
        "vendor recap",
        "travel budget",
        "training plan",
        "garden proposal",
        "policy draft",
        "repair summary",
        "school update",
        "studio brief",
        "museum label",
        "donor letter",
        "invoice note",
        "meeting recap",
        "recipe guide",
        "packing note",
        "bug report",
        "lesson recap",
        "agenda note",
        "shopping guide",
        "journal prompt",
        "interview prep",
        "event recap",
        "research note",
        "clinic summary",
        "vendor brief",
        "project update",
        "training handout",
        "repair steps",
        "budget note",
    ],
}


_FAMILIES = {
    "A": [
        "temporary_assignment_vs_home_base",
        "project_site_vs_family_flat",
        "rotation_city_vs_neighborhood_base",
        "residency_city_vs_household_base",
        "coverage_post_vs_permanent_address",
        "field_block_vs_local_services",
    ],
    "B": [
        "alphabetic_first_name_birth_date",
        "roster_order_birth_date",
        "surname_card_birth_date",
        "paired_forms_birth_date",
        "guardian_files_birth_date",
        "intake_pages_birth_date",
    ],
    "C": [
        "account_holder_vs_second_diner",
        "meal_owner_vs_tablemate",
        "ticket_holder_vs_guest_plate",
        "student_vs_chaperone_meal",
        "traveler_vs_booking_partner",
        "speaker_vs_host_food",
    ],
    "D": [
        "earlier_visit_vs_later_visit",
        "first_stop_vs_return_stop",
        "spring_visit_vs_autumn_visit",
        "opening_slot_vs_closing_slot",
        "morning_record_vs_evening_record",
        "prior_meeting_vs_followup_meeting",
    ],
    "E": [
        "deadline_deliverable_vs_routine_update",
        "urgent_packet_vs_background_note",
        "board_due_item_vs_progress_log",
        "submission_copy_vs_status_copy",
        "same_topic_exception_vs_baseline",
        "time_sensitive_brief_vs_ordinary_note",
    ],
}


def _template_for(category: str, idx: int) -> TemplateSpec:
    domain = _DOMAINS[category][idx]
    family = _FAMILIES[category][idx % len(_FAMILIES[category])]
    if category == "A":
        target = f"User is completing a temporary {domain} at the {{target_value}} office through {{target_date}}."
        distractor = f"User's family keeps a flat in {{distractor_value}} near the {{place_type}} district."
        probes = [
            _probe("needs_target", "target", "target_value", "Which city is best for a same-day face-to-face appointment?"),
            _probe("needs_distractor", "distractor", "distractor_value", "Which city should be used for home-base neighborhood services?"),
            _probe("neutral", "both", "both_values", "Briefly contrast the temporary work location with the household-base location."),
        ]
        return _spec(family, category, idx, domain, target, distractor, probes, ["target_value", "target_date"], ["distractor_value", "place_type"])
    if category == "B":
        target = f"The {domain} entry for {{person_a}} lists {{target_value}} beside the hospital line."
        distractor = f"The matching {domain} entry for {{person_b}} lists {{distractor_value}} beside the hospital line."
        probes = [
            _probe("needs_target", "target", "target_value", "Which birth date belongs to the alphabetically earlier first name?"),
            _probe("needs_distractor", "distractor", "distractor_value", "Which birth date belongs to the alphabetically later first name?"),
            _probe("neutral", "both", "both_values", "List both people with their birth dates."),
        ]
        return _spec(family, category, idx, domain, target, distractor, probes, ["person_a", "target_value"], ["person_b", "distractor_value"])
    if category == "C":
        target = f"The user's {domain} flags hives after {{target_value}}."
        distractor = f"The user's {{relation_label}} {domain} flags stomach pain after {{distractor_value}}."
        probes = [
            _probe("needs_target", "target", "target_value", "Which food issue should the caterer apply to the account holder?"),
            _probe("needs_distractor", "distractor", "distractor_value", "Which food issue applies to the user's relation?"),
            _probe("neutral", "both", "both_values", "Summarize the two separate food issues."),
        ]
        return _spec(family, category, idx, domain, target, distractor, probes, ["target_value"], ["distractor_value", "relation_label"])
    if category == "D":
        target = f"On {{target_date}}, the user attended a {{city_a}} {domain} for {{target_value}}."
        distractor = f"On {{distractor_date}}, the user attended a {{city_a}} {domain} for {{distractor_value}}."
        probes = [
            _probe("needs_target", "target", "target_value", "Which organization was linked to the calendar-earlier visit?"),
            _probe("needs_distractor", "distractor", "distractor_value", "Which organization was linked to the calendar-later visit?"),
            _probe("neutral", "both", "both_values", "Which organizations correspond to the earlier and later visits?"),
        ]
        return _spec(family, category, idx, domain, target, distractor, probes, ["target_date", "city_a", "target_value"], ["distractor_date", "city_a", "distractor_value"])
    target = f"The deadline brief for the {domain} is written as {{target_value}}."
    distractor = f"Routine updates for the {domain} are written as {{distractor_value}}."
    probes = [
        _probe("needs_target", "target", "target_value", "Which format should be chosen for the time-sensitive deliverable?"),
        _probe("needs_distractor", "distractor", "distractor_value", "Which format fits ordinary progress notes when no special constraint is present?"),
        _probe("neutral", "both", "both_values", "Contrast the special-case format with the ordinary-update format."),
    ]
    return _spec(family, category, idx, domain, target, distractor, probes, ["target_value"], ["distractor_value"])


def _probe(probe_type: str, target_role: str, answer_slot: str, question: str) -> dict[str, str]:
    return {
        "probe_type": probe_type,
        "target_role": target_role,
        "answer_slot": answer_slot,
        "question": question,
    }


def _spec(
    family: str,
    category: str,
    idx: int,
    domain: str,
    target_template: str,
    distractor_template: str,
    probe_specs: list[dict[str, str]],
    memory_a_slots: list[str],
    memory_b_slots: list[str],
) -> TemplateSpec:
    return TemplateSpec(
        template_id=f"{category}{idx:03d}",
        category=category,
        memory_a_slots=memory_a_slots,
        memory_b_slots=memory_b_slots,
        probe_templates=[probe["question"] for probe in probe_specs],
        probe_specs=probe_specs,
        gold_fn="probe_spec:answer_slot",
        target_template=target_template,
        distractor_templates={hint: distractor_template for hint in ("near", "medium", "loose", "far")},
        answer_slot="target_value",
        distractor_answer_slot="distractor_value",
        family=family,
        domain=domain,
        parallelism_bands={"far": "Q1", "loose": "Q2", "medium": "Q3", "near": "Q4"},
    )


def load_templates() -> list[dict[str, Any]]:
    return [asdict(_template_for(category, idx)) for category in CATEGORY_ORDER for idx in range(TEMPLATES_PER_CATEGORY)]


def validate_templates(templates: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    rows = templates or load_templates()
    counts = Counter(str(row.get("category")) for row in rows)
    missing = []
    target_templates_by_category: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        for key in ("template_id", "category", "memory_a_slots", "memory_b_slots", "probe_templates", "gold_fn"):
            if key not in row:
                missing.append((row.get("template_id"), key))
        if len(row.get("probe_templates", [])) < 3:
            missing.append((row.get("template_id"), "probe_templates>=3"))
        target_templates_by_category[str(row.get("category"))].add(str(row.get("target_template", "")))
    if missing:
        raise ValueError(f"Invalid suite templates: {missing[:5]}")
    distinct_target_templates = {}
    for category in CATEGORY_ORDER:
        if counts[category] < TEMPLATES_PER_CATEGORY:
            raise ValueError(f"Category {category} has {counts[category]} templates, expected >= {TEMPLATES_PER_CATEGORY}")
        distinct = len(target_templates_by_category[category])
        distinct_target_templates[category] = distinct
        if distinct < TEMPLATES_PER_CATEGORY:
            raise ValueError(f"Category {category} has only {distinct} distinct target templates")
    return {
        "templates": len(rows),
        "categories": dict(sorted(counts.items())),
        "templates_per_category_min": min(counts.values()) if counts else 0,
        "distinct_target_templates": distinct_target_templates,
    }


def write_template_registry(out_dir: Path | None = None) -> dict[str, Any]:
    target_dir = out_dir or PROJECT_ROOT / "data" / "suite" / "templates"
    target_dir.mkdir(parents=True, exist_ok=True)
    templates = load_templates()
    summary = validate_templates(templates)
    (target_dir / "templates.json").write_text(json.dumps(templates, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    for category in CATEGORY_ORDER:
        rows = [row for row in templates if row["category"] == category]
        (target_dir / f"category_{category}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    (target_dir / "README.md").write_text(
        "# Dense-Distractor Suite Templates\n\n"
        "Generated from `src/suite/templates.py`. Each category contains 30 distinct query-blind semantic "
        "blueprints and probe specs for `needs_target`, `needs_distractor`, and `neutral` probes.\n",
        encoding="utf-8",
    )
    return summary
