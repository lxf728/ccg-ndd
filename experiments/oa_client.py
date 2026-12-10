#!/usr/bin/env python3
"""Minimal client for an OpenAI-compatible chat-completions API.

Responses are cached by model, messages, temperature, output limit, and JSON
mode so exact reruns are deterministic. Configuration is environment-only:

- ``OPENAI_API_KEY``: bearer token; never written to the repository or cache.
- ``OPENAI_BASE_URL``: base URL of an OpenAI-compatible API, e.g.
  ``https://api.openai.com/v1``.
- ``https_proxy`` (optional): standard proxy variable, honored if set.
"""

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


BASE_URL = os.environ.get("OPENAI_BASE_URL", "")
BASE = BASE_URL.rstrip("/") + "/chat/completions" if BASE_URL else ""
KEY = os.environ.get("OPENAI_API_KEY", "")
PROXY = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY") or ""
CACHE = Path(__file__).resolve().parents[1] / "runs/_oa_cache"
CACHE.mkdir(parents=True, exist_ok=True)

# Some providers reject the default "Python-urllib/x.y" User-Agent; send an
# explicit neutral one.
UA = "ccg-ndd-experiments/1.0"

_opener = urllib.request.build_opener(
    urllib.request.ProxyHandler({"http": PROXY, "https": PROXY})
    if PROXY
    else urllib.request.ProxyHandler({})
)


def chat(
    messages,
    model="gpt-5.4-mini",
    temperature=0.7,
    max_tokens=2048,
    json_mode=False,
    retries=5,
):
    key_src = json.dumps(
        [model, messages, temperature, max_tokens, json_mode],
        sort_keys=True,
        ensure_ascii=False,
    )
    ck = CACHE / (hashlib.sha256(key_src.encode()).hexdigest()[:32] + ".json")
    if ck.exists():
        return json.loads(ck.read_text())["content"]
    if not BASE:
        raise RuntimeError("OPENAI_BASE_URL is required (base URL of an OpenAI-compatible API)")
    if not KEY:
        raise RuntimeError("OPENAI_API_KEY is required for an uncached API request")

    payload = {"model": model, "messages": messages, "max_tokens": max_tokens}
    if temperature is not None:
        payload["temperature"] = temperature
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                BASE,
                data=json.dumps(payload).encode(),
                headers={
                    "Authorization": f"Bearer {KEY}",
                    "Content-Type": "application/json",
                    "User-Agent": UA,
                },
            )
            with _opener.open(req, timeout=120) as response:
                data = json.loads(response.read().decode())
            content = data["choices"][0]["message"]["content"]
            ck.write_text(json.dumps({"content": content}, ensure_ascii=False))
            return content
        except urllib.error.HTTPError as exc:
            body = exc.read().decode()[:200]
            last = f"HTTP {exc.code}: {body}"
            if exc.code == 400 and "temperature" in body and "temperature" in payload:
                payload.pop("temperature", None)
                continue
            if exc.code == 400 and "response_format" in body and "response_format" in payload:
                payload.pop("response_format", None)
                continue
            time.sleep(2 * (attempt + 1))
        except Exception as exc:
            last = str(exc)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"OA chat failed after {retries}: {last}")


def chat_json(messages, **kwargs):
    """Call the API and parse a JSON object or array from its reply."""
    raw = chat(messages, json_mode=kwargs.pop("json_mode", False), **kwargs)
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.rsplit("```", 1)[0] if "```" in text else text
    text = text.strip()
    for opening, closing in (("{", "}"), ("[", "]")):
        start = text.find(opening)
        if start < 0:
            continue
        depth = 0
        for end in range(start, len(text)):
            if text[end] == opening:
                depth += 1
            elif text[end] == closing:
                depth -= 1
                if depth == 0:
                    return json.loads(text[start : end + 1])
    return json.loads(text)


if __name__ == "__main__":
    print(chat([{"role": "user", "content": "Reply with one word: ready"}], max_tokens=10))
