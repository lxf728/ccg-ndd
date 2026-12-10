from __future__ import annotations

from pathlib import Path

from src.common import llm_client
from src.repair.ndd import parse_ndd_output


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SCHEMA_BY_CATEGORY = {
    "A": "same_entity_different_temporal_scope",
    "B": "same_attribute_different_subject",
    "C": "same_role_different_subject",
    "D": "same_event_type_different_time",
    "E": "long_term_preference_vs_one_off_constraint",
}


def build_schema_prompt(
    text_i: str,
    text_j: str,
    ts_i: str,
    ts_j: str,
    schema_type: str,
    T: int = 40,
) -> str:
    template = (PROJECT_ROOT / "prompts" / "ndd_schema.txt").read_text(encoding="utf-8")
    return (
        template.replace("{schema_type}", schema_type)
        .replace("{text_a}", text_i)
        .replace("{text_b}", text_j)
        .replace("{ts_a}", ts_i)
        .replace("{ts_b}", ts_j)
        .replace("{T}", str(T))
    )


def generate_schema_cues(
    text_i: str,
    text_j: str,
    ts_i: str,
    ts_j: str,
    schema_type: str,
    T: int = 40,
    seed: int = 13,
    model_role: str = "reader_s",
) -> tuple[str, str]:
    raw, _cache_hit, _usage = llm_client.chat_with_info(
        model_role,
        [{"role": "user", "content": build_schema_prompt(text_i, text_j, ts_i, ts_j, schema_type, T=T)}],
        seed=seed,
        max_tokens=max(96, T * 4),
    )
    return parse_ndd_output(raw, T=T)
