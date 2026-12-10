from __future__ import annotations

import json
import os
import socket
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from src.common.cache import get_or_call


PROJECT_ROOT = Path(__file__).resolve().parents[2]
_STUB_CALLS = 0
_STUB_LOCK = threading.Lock()


@dataclass(frozen=True)
class ModelConfig:
    role: str
    model_id: str
    endpoint: str
    served_model_name: str
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 13
    enable_thinking: bool | None = None


def _simple_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml

        with path.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
            return dict(loaded)
    except Exception:
        data: dict[str, Any] = {}
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            key, value = line.split(":", 1)
            data[key.strip()] = value.strip().strip("'\"")
        return data


def load_model_config(model_role: str) -> ModelConfig:
    role_to_file = {"reader": "reader_s", "reader_s": "reader_s", "judge": "judge"}
    cfg_name = role_to_file.get(model_role, model_role)
    cfg = _simple_yaml(PROJECT_ROOT / "configs" / "model" / f"{cfg_name}.yaml")
    model_id = str(cfg.get("model_id", cfg.get("served_model_name", cfg_name)))
    endpoint = os.getenv(f"CCG_NDD_{cfg_name.upper()}_ENDPOINT", str(cfg.get("endpoint", "")))
    return ModelConfig(
        role=cfg_name,
        model_id=model_id,
        endpoint=endpoint.rstrip("/"),
        served_model_name=str(cfg.get("served_model_name", model_id)),
        temperature=float(cfg.get("temperature", 0)),
        top_p=float(cfg.get("top_p", 1)),
        seed=int(cfg.get("seed", 13)),
        enable_thinking=cfg.get("enable_thinking"),
    )


def _offline_stub(role: str, messages: list[dict[str, str]]) -> tuple[str, dict[str, Any]]:
    global _STUB_CALLS
    with _STUB_LOCK:
        _STUB_CALLS += 1
    content = "\n".join(message.get("content", "") for message in messages)
    if role == "judge":
        answer = _extract_field(content, "Model answer:") or _extract_field(content, "Candidate answer:")
        gold = _extract_field(content, "Gold answer (with acceptable aliases):") or _extract_field(
            content, "Gold reference and aliases:"
        )
        if answer and gold and answer.lower().strip() in gold.lower():
            return "CORRECT", {"offline_stub": True}
        if answer and gold and gold.lower().strip() in answer.lower():
            return "CORRECT", {"offline_stub": True}
        unavailable = any(term in answer.lower() for term in ["unavailable", "do not know", "don't know"]) if answer else False
        if unavailable and "abstention" in content.lower():
            return "CORRECT", {"offline_stub": True}
        return "INCORRECT", {"offline_stub": True}
    return "The information is unavailable.", {"offline_stub": True}


def offline_stub_calls() -> int:
    with _STUB_LOCK:
        return _STUB_CALLS


def reset_offline_stub_calls() -> None:
    global _STUB_CALLS
    with _STUB_LOCK:
        _STUB_CALLS = 0


def _extract_field(text: str, label: str) -> str:
    idx = text.find(label)
    if idx < 0:
        return ""
    rest = text[idx + len(label) :].strip()
    return rest.splitlines()[0].strip()


def _call_openai_compatible(
    cfg: ModelConfig,
    messages: list[dict[str, str]],
    seed: int,
    max_tokens: int,
    timeout: float,
) -> tuple[str, dict[str, Any]]:
    if not cfg.endpoint:
        raise RuntimeError(f"No endpoint configured for role {cfg.role}")
    payload: dict[str, Any] = {
        "model": cfg.served_model_name,
        "messages": messages,
        "temperature": 0,
        "top_p": 1,
        "seed": seed,
        "max_tokens": max_tokens,
    }
    if cfg.enable_thinking is False:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    url = f"{cfg.endpoint}/chat/completions"
    response = requests.post(url, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    text = data["choices"][0]["message"]["content"]
    return str(text), dict(data.get("usage") or {})


def _endpoint_available(endpoint: str, timeout: float = 0.3) -> bool:
    parsed = urlparse(endpoint)
    host = parsed.hostname
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if not host:
        return False
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def chat_with_info(
    model_role: str,
    messages: list[dict[str, str]],
    seed: int = 13,
    max_tokens: int = 256,
    timeout: float = 60.0,
    retries: int = 2,
) -> tuple[str, bool, dict[str, Any]]:
    cfg = load_model_config(model_role)
    sampling_params = {"temperature": 0, "top_p": 1, "seed": seed, "max_tokens": max_tokens}
    key_fields = {
        "model_id": cfg.model_id,
        "served_model_name": cfg.served_model_name,
        "role": cfg.role,
        "messages": messages,
        "sampling_params": sampling_params,
    }

    def call_fn() -> tuple[str, dict[str, Any]]:
        allow_stub = os.getenv("CCG_NDD_ALLOW_OFFLINE_STUB", "0") == "1"
        if allow_stub and not _endpoint_available(cfg.endpoint):
            text, usage = _offline_stub(cfg.role, messages)
            usage["fallback_error"] = "endpoint_unavailable"
            return text, usage
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            try:
                return _call_openai_compatible(cfg, messages, seed, max_tokens, timeout)
            except Exception as exc:
                last_error = exc
                if attempt < retries:
                    time.sleep(1.5 * (attempt + 1))
        if allow_stub:
            text, usage = _offline_stub(cfg.role, messages)
            usage["fallback_error"] = repr(last_error)
            return text, usage
        raise RuntimeError(f"LLM call failed for role {cfg.role}: {last_error}") from last_error

    if os.getenv("CCG_NDD_BYPASS_CACHE", "0") == "1":
        output, usage = call_fn()
        return output, False, {
            "key_fields": key_fields,
            "offline_stub_calls": offline_stub_calls(),
            "bypass_cache": True,
            "usage": usage,
        }

    output, cache_hit = get_or_call(
        key_fields,
        call_fn,
        cache_result=lambda _output, usage: not bool(usage.get("offline_stub")),
    )
    return output, cache_hit, {"key_fields": key_fields, "offline_stub_calls": offline_stub_calls()}


def chat(
    model_role: str,
    messages: list[dict[str, str]],
    seed: int = 13,
    max_tokens: int = 256,
) -> str:
    output, _, _ = chat_with_info(model_role, messages, seed=seed, max_tokens=max_tokens)
    return output
