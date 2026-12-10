#!/usr/bin/env python3
"""Shared local-vLLM client and seeded two-pass runner for open-weight runs.

The hosted stacks obtain two-pass stochasticity from provider nondeterminism at
temperature 0.  Local greedy decoding is deterministic, so the open-weight
two-pass convention here is: the reader samples at the model's recommended
non-thinking settings (temperature 0.7, top-p 0.8 for Qwen3) with a per-call
seed derived deterministically from the case key, context kind, and pass index
(CRC32).  Every call is therefore independently sampled AND exactly
reproducible from the frozen inputs alone -- unlike the hosted endpoints.  The
judge decodes greedily (temperature 0) because verdicts should not be sampled.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core

# The defaults are the original open stack (Qwen3-8B reader, Ministral judge).
# A second open reader family is selected purely through the environment so the
# drivers, seeding rule, and protocol-hash plumbing stay byte-identical; the
# reader model name and sampling settings enter each run's protocol hash, so
# states from different readers can never be mixed.
READER_MODEL = os.environ.get("CCG_LOCAL_READER_MODEL", "Qwen/Qwen3-8B")
JUDGE_MODEL = os.environ.get("CCG_LOCAL_JUDGE_MODEL", "mistralai/Ministral-8B-Instruct-2410")
READER_URL = os.environ.get("CCG_LOCAL_READER_URL", "http://127.0.0.1:8001/v1/chat/completions")
JUDGE_URL = os.environ.get("CCG_LOCAL_JUDGE_URL", "http://127.0.0.1:8002/v1/chat/completions")
READER_TEMPERATURE = float(os.environ.get("CCG_LOCAL_READER_TEMPERATURE", "0.7"))
READER_TOP_P = float(os.environ.get("CCG_LOCAL_READER_TOP_P", "0.8"))
# Qwen3 needs enable_thinking=false; other chat templates take no such kwarg.
READER_CHAT_TEMPLATE_KWARGS: dict[str, Any] = json.loads(
    os.environ.get("CCG_LOCAL_READER_CHAT_TEMPLATE_KWARGS", '{"enable_thinking": false}')
)
JUDGE_CHAT_TEMPLATE_KWARGS: dict[str, Any] = json.loads(
    os.environ.get("CCG_LOCAL_JUDGE_CHAT_TEMPLATE_KWARGS", "{}")
)


def call_seed(*parts: Any) -> int:
    return zlib.crc32("|".join(str(part) for part in parts).encode("utf-8"))


class LocalClient:
    """Route chat calls to the local vLLM servers; no proxy, no API key."""

    def __init__(self, timeout: int = 600, retries: int = 4):
        self.timeout = timeout
        self.retries = retries
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def chat(self, messages, model, seed: int | None = None, **_ignored) -> dict[str, Any]:
        if model == READER_MODEL:
            url = READER_URL
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "max_tokens": 512,
            }
            if READER_CHAT_TEMPLATE_KWARGS:
                payload["chat_template_kwargs"] = READER_CHAT_TEMPLATE_KWARGS
            if seed is None:
                payload["temperature"] = 0
            else:
                payload["temperature"] = READER_TEMPERATURE
                payload["top_p"] = READER_TOP_P
                payload["seed"] = int(seed)
        elif model == JUDGE_MODEL:
            url = JUDGE_URL
            payload = {"model": model, "messages": messages, "temperature": 0, "max_tokens": 8}
            if JUDGE_CHAT_TEMPLATE_KWARGS:
                payload["chat_template_kwargs"] = JUDGE_CHAT_TEMPLATE_KWARGS
        else:
            raise RuntimeError(f"unexpected model {model}")
        errors: list[str] = []
        for attempt in range(1, self.retries + 1):
            try:
                request = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with self.opener.open(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                content = body["choices"][0]["message"]["content"] or ""
                return {
                    "content": content,
                    "model": model,
                    "served_model": body.get("model"),
                    "usage": body.get("usage") or {},
                    "seed": seed,
                    "network_attempts": attempt,
                    "network_errors": errors,
                }
            except urllib.error.HTTPError as exc:
                body_text = exc.read().decode("utf-8", errors="replace")[:400]
                errors.append(f"HTTP {exc.code}: {body_text}")
                if exc.code == 400 and ("maximum context length" in body_text or "longer than the maximum" in body_text):
                    raise ContextTooLongError(body_text) from exc
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {str(exc)[:400]}")
            if attempt < self.retries:
                time.sleep(min(2 * attempt, 10))
        raise core.ChatCallError(
            f"{model} failed after {self.retries} attempts: {errors[-1] if errors else 'unknown'}"
        )


class ContextTooLongError(RuntimeError):
    pass


def reader_judge_pass(
    question: str,
    gold: str,
    entries: list[dict[str, Any]],
    client: LocalClient,
    pass_index: int,
    seed_key: str,
    judge_attempts: int = 2,
) -> dict[str, Any]:
    """Seeded local analogue of core.run_reader_judge_pass."""
    result: dict[str, Any] = {"pass": pass_index, "status": "error", "correct": None}
    try:
        user = core.READER_USR.replace("{context}", core.format_context(entries)).replace(
            "{question}", question
        )
        reader = client.chat(
            [{"role": "system", "content": core.READER_SYS}, {"role": "user", "content": user}],
            READER_MODEL,
            seed=call_seed(seed_key, pass_index),
        )
        result["reader_answer"] = reader["content"]
        result["reader_call"] = {k: v for k, v in reader.items() if k != "content"}
    except ContextTooLongError as exc:
        result["status"] = "too_long"
        result["error"] = str(exc)[:200]
        return result
    except Exception as exc:
        result["error"] = f"reader {type(exc).__name__}: {str(exc)[:400]}"
        return result

    judge_prompt = (
        core.JUDGE_PROMPT.replace("{question}", question)
        .replace("{gold}", gold)
        .replace("{answer}", result["reader_answer"])
    )
    attempts: list[dict[str, Any]] = []
    for attempt in range(1, judge_attempts + 1):
        try:
            judge = client.chat([{"role": "user", "content": judge_prompt}], JUDGE_MODEL)
            try:
                correct = core.parse_judge(judge["content"])
            except ValueError as exc:
                attempts.append({**judge, "parse_status": "invalid", "parse_error": str(exc)})
                continue
            attempts.append({**judge, "parse_status": "ok"})
            result["status"] = "ok"
            result["correct"] = bool(correct)
            result["judge_calls"] = [
                {k: v for k, v in item.items() if k != "content"} | {"content": item.get("content")}
                for item in attempts
            ]
            return result
        except Exception as exc:
            attempts.append({"error": f"{type(exc).__name__}: {str(exc)[:300]}"})
    result["error"] = "judge exhausted"
    result["judge_calls"] = attempts
    return result
