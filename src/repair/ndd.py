from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from src.common import llm_client
from src.common.tokens import count_tokens


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class NDDCues:
    cue_i: str
    cue_j: str
    raw_output: str
    cache_hit: bool
    usage: dict[str, object]


def build_ndd_prompt(text_i: str, text_j: str, ts_i: str, ts_j: str, T: int = 25) -> str:
    template = (PROJECT_ROOT / "prompts" / "ndd_blind.txt").read_text(encoding="utf-8")
    return (
        template.replace("{text_a}", text_i)
        .replace("{text_b}", text_j)
        .replace("{ts_a}", ts_i)
        .replace("{ts_b}", ts_j)
        .replace("{T}", str(T))
    )


def _clip_tokens(text: str, T: int) -> str:
    tokens = re.findall(r"\w+|[^\w\s]", text.strip(), flags=re.UNICODE)
    if len(tokens) <= T:
        return text.strip()
    return " ".join(tokens[:T]).strip()


def parse_ndd_output(raw: str, T: int = 25) -> tuple[str, str]:
    text = re.sub(r"\s+", " ", raw.strip())
    match = re.search(r"CUE_A\s*:\s*(.*?)\s*(?:/|;|\n)?\s*CUE_B\s*:\s*(.*)", text, flags=re.IGNORECASE)
    if match:
        return _clip_tokens(match.group(1).strip(" -"), T), _clip_tokens(match.group(2).strip(" -"), T)
    parts = [part.strip(" -") for part in re.split(r"\s*/\s*|\s*\|\s*", text, maxsplit=1)]
    if len(parts) == 2 and all(parts):
        return _clip_tokens(parts[0], T), _clip_tokens(parts[1], T)
    return _clip_tokens(text, T), _clip_tokens(text, T)


def generate_ndd_cues(text_i: str, text_j: str, ts_i: str, ts_j: str, T: int = 25, seed: int = 13) -> NDDCues:
    prompt = build_ndd_prompt(text_i=text_i, text_j=text_j, ts_i=ts_i, ts_j=ts_j, T=T)
    raw, cache_hit, usage = llm_client.chat_with_info(
        "reader_s",
        [{"role": "user", "content": prompt}],
        seed=seed,
        max_tokens=max(64, T * 4),
    )
    cue_i, cue_j = parse_ndd_output(raw, T=T)
    if count_tokens(cue_i, allow_fallback=True) > T or count_tokens(cue_j, allow_fallback=True) > T:
        cue_i, cue_j = _clip_tokens(cue_i, T), _clip_tokens(cue_j, T)
    return NDDCues(cue_i=cue_i, cue_j=cue_j, raw_output=raw, cache_hit=cache_hit, usage=usage)
