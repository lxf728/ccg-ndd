from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable

from src.common import llm_client
from src.judge.judge import judge_with_details, result_to_jsonable


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    cache_hit: bool
    usage: dict[str, Any]


@dataclass(frozen=True)
class SuccResult:
    correct: bool
    answer: str
    answer_cache_hit: bool
    judge: dict[str, Any]
    cache_hits: int
    cache_misses: int


def _timestamp_key(value: Any) -> tuple[int, str]:
    text = str(value or "")
    if not text:
        return (1, "")
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
        "%m/%d/%Y",
        "%B %d, %Y",
        "%Y/%m/%d (%a) %H:%M",
        "%I:%M %p on %d %B, %Y",
    ):
        try:
            return (0, datetime.strptime(text, fmt).isoformat())
        except ValueError:
            pass
    return (0, text)


def _intish(value: Any) -> int:
    try:
        return int(str(value))
    except ValueError:
        return 10**9


def sort_entries_for_reader(entries: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [dict(entry) for entry in entries]
    if any("retrieval_score" in row for row in rows):
        return sorted(rows, key=lambda row: (-float(row.get("retrieval_score", 0.0)), str(row.get("entry_id", ""))))
    return sorted(
        rows,
        key=lambda row: (
            _timestamp_key(row.get("timestamp")),
            str(row.get("session_id", "")),
            _intish(row.get("round_id")),
            _intish(row.get("chunk_idx")),
            str(row.get("entry_id", "")),
        ),
    )


def reader_prompt(question: str, entries: Iterable[dict[str, Any]]) -> str:
    template = (PROJECT_ROOT / "prompts" / "reader_qa.txt").read_text(encoding="utf-8")
    context = "\n\n".join(
        f"[{idx}] ({entry.get('timestamp', '')}) {entry.get('text', '')}"
        for idx, entry in enumerate(sort_entries_for_reader(entries), 1)
    )
    return template.replace("{context}", context).replace("{question}", question)


def answer_query_with_info(
    question: str,
    entries: Iterable[dict[str, Any]],
    seed: int,
    reader_role: str = "reader_s",
    max_tokens: int = 128,
) -> AnswerResult:
    output, cache_hit, usage = llm_client.chat_with_info(
        reader_role,
        [{"role": "user", "content": reader_prompt(question, entries)}],
        seed=seed,
        max_tokens=max_tokens,
    )
    return AnswerResult(answer=output, cache_hit=cache_hit, usage=usage)


def answer_query(
    question: str,
    entries: Iterable[dict[str, Any]],
    seed: int,
    reader_role: str = "reader_s",
    max_tokens: int = 128,
) -> str:
    return answer_query_with_info(question, entries, seed=seed, reader_role=reader_role, max_tokens=max_tokens).answer


def succ_with_details(
    question: str,
    gold: str,
    answer: str,
    is_abstention: bool,
    seed: int = 13,
) -> tuple[bool, dict[str, Any], int, int]:
    judgment = judge_with_details(question, gold, answer, is_abstention=is_abstention, seed=seed)
    judge_json = result_to_jsonable(judgment)
    hits = sum(1 for vote in judgment.votes if vote.cache_hit)
    misses = len(judgment.votes) - hits
    return judgment.correct, judge_json, hits, misses


def succ(question: str, gold: str, answer: str, is_abstention: bool) -> bool:
    return succ_with_details(question, gold, answer, is_abstention=is_abstention)[0]


def answer_and_judge(
    question: str,
    gold: str,
    entries: Iterable[dict[str, Any]],
    is_abstention: bool,
    seed: int,
    reader_role: str = "reader_s",
    max_tokens: int = 128,
) -> SuccResult:
    answer_result = answer_query_with_info(question, entries, seed=seed, reader_role=reader_role, max_tokens=max_tokens)
    correct, judge_json, judge_hits, judge_misses = succ_with_details(
        question=question,
        gold=gold,
        answer=answer_result.answer,
        is_abstention=is_abstention,
        seed=seed,
    )
    hits = int(answer_result.cache_hit) + judge_hits
    misses = int(not answer_result.cache_hit) + judge_misses
    return SuccResult(
        correct=correct,
        answer=answer_result.answer,
        answer_cache_hit=answer_result.cache_hit,
        judge=judge_json,
        cache_hits=hits,
        cache_misses=misses,
    )


def run_batch(
    jobs: Iterable[Any],
    fn: Callable[[Any], Any],
    max_workers: int = 16,
) -> list[Any]:
    job_list = list(jobs)
    if not job_list:
        return []
    results: list[Any] = [None] * len(job_list)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_to_idx = {pool.submit(fn, job): idx for idx, job in enumerate(job_list)}
        for future in as_completed(future_to_idx):
            results[future_to_idx[future]] = future.result()
    return results
