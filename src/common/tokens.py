from __future__ import annotations

import re
from functools import lru_cache
import os
from pathlib import Path
from typing import Iterable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_READER_MODEL = "Qwen/Qwen3-8B"


def _read_reader_model_id() -> str:
    cfg = PROJECT_ROOT / "configs" / "model" / "reader_s.yaml"
    if not cfg.exists():
        return DEFAULT_READER_MODEL
    model_id = DEFAULT_READER_MODEL
    local_path = ""
    for line in cfg.read_text(encoding="utf-8").splitlines():
        if line.startswith("model_id:"):
            model_id = line.split(":", 1)[1].strip()
        if line.startswith("local_path:"):
            local_path = line.split(":", 1)[1].strip()
    if local_path and Path(local_path).exists():
        return local_path
    return model_id


@lru_cache(maxsize=1)
def _hf_tokenizer() -> object:
    try:
        from transformers import AutoTokenizer  # type: ignore

        return AutoTokenizer.from_pretrained(_read_reader_model_id(), trust_remote_code=True)
    except Exception as exc:
        raise RuntimeError(
            "Reader tokenizer could not be loaded. Run scripts/download_models.sh and ensure "
            "configs/model/reader_s.yaml points to the locked Reader-S checkpoint. "
            "Unit tests may explicitly pass allow_fallback=True."
        ) from exc


def _fallback_tokens(text: str) -> list[str]:
    # Unicode-aware enough for mixed Chinese/English without pulling tiktoken.
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)


def _fallback_allowed(allow_fallback: bool | None) -> bool:
    if allow_fallback is not None:
        return allow_fallback
    return os.getenv("CCG_NDD_ALLOW_TOKEN_FALLBACK", "0") == "1"


def encode(text: str, allow_fallback: bool | None = None) -> list[int] | list[str]:
    if _fallback_allowed(allow_fallback):
        return _fallback_tokens(text)
    try:
        tokenizer = _hf_tokenizer()
        return list(tokenizer.encode(text, add_special_tokens=False))  # type: ignore[attr-defined]
    except RuntimeError:
        raise


def count_tokens(text: str, allow_fallback: bool | None = None) -> int:
    return len(encode(text, allow_fallback=allow_fallback))


def count_tokens_batch(
    texts: Sequence[str],
    allow_fallback: bool | None = None,
    batch_size: int = 2048,
) -> list[int]:
    if not texts:
        return []
    if _fallback_allowed(allow_fallback):
        return [len(_fallback_tokens(text)) for text in texts]
    tokenizer = _hf_tokenizer()
    counts: list[int] = []
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        encoded = tokenizer(  # type: ignore[operator]
            batch,
            add_special_tokens=False,
            padding=False,
            truncation=False,
            return_length=True,
        )
        lengths = encoded.get("length") if isinstance(encoded, dict) else None
        if lengths is not None:
            counts.extend(int(length) for length in lengths)
        else:
            counts.extend(len(ids) for ids in encoded["input_ids"])  # type: ignore[index]
    return counts


def _sentence_units(text: str) -> list[str]:
    units = re.split(r"(?<=[.!?。！？；;])\s+", text.strip())
    return [unit.strip() for unit in units if unit.strip()] or [text.strip()]


def split_text_by_tokens_with_counts(
    text: str,
    max_tokens: int = 256,
    allow_fallback: bool | None = None,
    initial_count: int | None = None,
) -> list[tuple[str, int]]:
    stripped = text.strip()
    if not stripped:
        return []
    if initial_count is None:
        initial_count = count_tokens(stripped, allow_fallback=allow_fallback)
    if initial_count <= max_tokens:
        return [(stripped, initial_count)]

    chunks: list[tuple[str, int]] = []
    current: list[str] = []

    def split_by_encoded_tokens(unit: str) -> list[tuple[str, int]]:
        if _fallback_allowed(allow_fallback):
            pieces = _fallback_tokens(unit)
            return [
                (" ".join(pieces[i : i + max_tokens]).strip(), len(pieces[i : i + max_tokens]))
                for i in range(0, len(pieces), max_tokens)
            ]
        token_ids = encode(unit, allow_fallback=allow_fallback)
        tokenizer = _hf_tokenizer()
        out: list[tuple[str, int]] = []
        for start in range(0, len(token_ids), max_tokens):
            ids = token_ids[start : start + max_tokens]
            chunk = tokenizer.decode(ids, skip_special_tokens=True).strip()  # type: ignore[attr-defined]
            if chunk:
                out.append((chunk, len(ids)))
        return out

    def split_by_words(unit: str) -> list[tuple[str, int]]:
        words = unit.split()
        if len(words) <= 1:
            return split_by_encoded_tokens(unit)
        out_chunks: list[str] = []
        buf: list[str] = []
        buf_count = 0
        for word, word_count in zip(words, count_tokens_batch(words, allow_fallback=allow_fallback)):
            if buf and buf_count + word_count > max_tokens:
                out_chunks.append(" ".join(buf))
                buf = [word]
                buf_count = word_count
            else:
                buf.append(word)
                buf_count += word_count
        if buf:
            out_chunks.append(" ".join(buf))
        exact_counts = count_tokens_batch(out_chunks, allow_fallback=allow_fallback)
        out: list[tuple[str, int]] = []
        for chunk, exact_count in zip(out_chunks, exact_counts):
            if exact_count <= max_tokens:
                out.append((chunk, exact_count))
            else:
                out.extend(split_by_encoded_tokens(chunk))
        return out

    def flush_current() -> None:
        if not current:
            return
        chunk = " ".join(current).strip()
        exact_count = count_tokens(chunk, allow_fallback=allow_fallback)
        if exact_count <= max_tokens:
            chunks.append((chunk, exact_count))
        else:
            chunks.extend(split_by_words(chunk))
        current.clear()

    current_count = 0
    units = _sentence_units(stripped)
    unit_counts = count_tokens_batch(units, allow_fallback=allow_fallback)
    for unit, unit_count in zip(units, unit_counts):
        if current and current_count + unit_count > max_tokens:
            flush_current()
            current_count = 0
        if unit_count > max_tokens:
            flush_current()
            chunks.extend(split_by_words(unit))
            current_count = 0
        else:
            current.append(unit)
            current_count += unit_count
    flush_current()
    return [(chunk, token_count) for chunk, token_count in chunks if chunk]


def split_text_by_tokens(text: str, max_tokens: int = 256, allow_fallback: bool | None = None) -> list[str]:
    return [
        chunk
        for chunk, _token_count in split_text_by_tokens_with_counts(
            text,
            max_tokens=max_tokens,
            allow_fallback=allow_fallback,
        )
    ]


def total_tokens(texts: Iterable[str], allow_fallback: bool | None = None) -> int:
    return sum(count_tokens(text, allow_fallback=allow_fallback) for text in texts)


def tokenizer_backend(allow_fallback: bool | None = None) -> str:
    if _fallback_allowed(allow_fallback):
        return "regex-fallback"
    try:
        _hf_tokenizer()
        return _read_reader_model_id()
    except RuntimeError:
        raise
