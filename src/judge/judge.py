from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.common import llm_client


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROMPT_FILES = [
    PROJECT_ROOT / "prompts" / "judge_v1.txt",
    PROJECT_ROOT / "prompts" / "judge_v2.txt",
    PROJECT_ROOT / "prompts" / "judge_v3.txt",
]


def _fill_template(template: str, values: dict[str, str]) -> str:
    for key, value in values.items():
        template = template.replace("{" + key + "}", value)
    return template


@dataclass(frozen=True)
class JudgeVote:
    prompt_name: str
    raw_output: str
    parsed: str
    cache_hit: bool


@dataclass(frozen=True)
class JudgeResult:
    correct: bool
    votes: list[JudgeVote]
    invalid_count: int


def parse_judge_output(text: str) -> str:
    tokens = set(re.findall(r"\b(CORRECT|INCORRECT)\b", text.upper()))
    if tokens == {"CORRECT"}:
        return "CORRECT"
    if tokens == {"INCORRECT"}:
        return "INCORRECT"
    return "INVALID"


def judge_with_details(
    question: str,
    gold: str,
    model_answer: str,
    is_abstention: bool = False,
    seed: int = 13,
) -> JudgeResult:
    votes: list[JudgeVote] = []
    for prompt_path in PROMPT_FILES:
        template = prompt_path.read_text(encoding="utf-8")
        user_prompt = _fill_template(template, {"q": question, "gold": gold, "a": model_answer})
        if is_abstention:
            user_prompt += "\nThis is an abstention-type question."
        output, cache_hit, _ = llm_client.chat_with_info(
            "judge",
            [{"role": "user", "content": user_prompt}],
            seed=seed,
            max_tokens=4,
        )
        parsed = parse_judge_output(output)
        votes.append(JudgeVote(prompt_path.stem, output, parsed, cache_hit))

    correct_votes = sum(1 for vote in votes if vote.parsed == "CORRECT")
    incorrect_votes = sum(1 for vote in votes if vote.parsed in {"INCORRECT", "INVALID"})
    invalid_count = sum(1 for vote in votes if vote.parsed == "INVALID")
    return JudgeResult(correct=correct_votes > incorrect_votes, votes=votes, invalid_count=invalid_count)


def judge(question: str, gold: str, model_answer: str, is_abstention: bool = False) -> bool:
    return judge_with_details(question, gold, model_answer, is_abstention).correct


def result_to_jsonable(result: JudgeResult) -> dict[str, Any]:
    return {
        "correct": result.correct,
        "invalid_count": result.invalid_count,
        "votes": [
            {
                "prompt_name": vote.prompt_name,
                "raw_output": vote.raw_output,
                "parsed": vote.parsed,
                "cache_hit": vote.cache_hit,
            }
            for vote in result.votes
        ],
    }
