from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_PATH = PROJECT_ROOT / "data" / "cache.sqlite"

_LOCKS: dict[Path, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def canonical_json(value: Any) -> str:
    """Stable JSON representation used for content addressing."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def make_cache_key(key_fields: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(key_fields).encode("utf-8")).hexdigest()


def _lock_for(path: Path) -> threading.RLock:
    path = path.resolve()
    with _LOCKS_GUARD:
        if path not in _LOCKS:
            _LOCKS[path] = threading.RLock()
        return _LOCKS[path]


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=60, isolation_level=None, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cache (
            key TEXT PRIMARY KEY,
            key_json TEXT NOT NULL,
            output TEXT NOT NULL,
            usage_json TEXT NOT NULL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        )
        """
    )
    return conn


def _normalize_call_result(result: Any) -> tuple[str, dict[str, Any]]:
    if isinstance(result, tuple) and len(result) == 2:
        output, usage = result
        return str(output), dict(usage or {})
    return str(result), {}


def get_or_call(
    key_fields: Mapping[str, Any],
    call_fn: Callable[[], Any],
    cache_path: str | Path = DEFAULT_CACHE_PATH,
    cache_result: Callable[[str, dict[str, Any]], bool] | None = None,
) -> tuple[str, bool]:
    """Return cached output or call ``call_fn`` and cache the result.

    ``call_fn`` may return either a string or ``(string, usage_dict)``.
    The cache key is SHA256 over canonical JSON for the supplied fields.
    """
    path = Path(cache_path)
    key = make_cache_key(key_fields)
    key_json = canonical_json(key_fields)
    lock = _lock_for(path)

    with lock:
        conn = _connect(path)
        try:
            row = conn.execute("SELECT output FROM cache WHERE key = ?", (key,)).fetchone()
            if row is not None:
                return str(row[0]), True
        finally:
            conn.close()

    output, usage = _normalize_call_result(call_fn())
    if cache_result is not None and not cache_result(output, usage):
        return output, False

    with lock:
        conn = _connect(path)
        try:
            now = time.time()
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute("SELECT output FROM cache WHERE key = ?", (key,)).fetchone()
            if existing is not None:
                conn.execute("COMMIT")
                return str(existing[0]), True
            conn.execute(
                """
                INSERT INTO cache(key, key_json, output, usage_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (key, key_json, output, canonical_json(usage), now, now),
            )
            conn.execute("COMMIT")
            return output, False
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.OperationalError:
                pass
            raise
        finally:
            conn.close()


def cache_stats(cache_path: str | Path = DEFAULT_CACHE_PATH) -> dict[str, int]:
    path = Path(cache_path)
    if not path.exists():
        return {"entries": 0}
    with _lock_for(path):
        conn = _connect(path)
        try:
            row = conn.execute("SELECT COUNT(*) FROM cache").fetchone()
            return {"entries": int(row[0] if row else 0)}
        finally:
            conn.close()
