from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest.sqlite"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def config_hash(config: Any) -> str:
    return hashlib.sha256(_canonical_json(config).encode("utf-8")).hexdigest()


def git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "UNKNOWN"


def _connect(path: Path = DEFAULT_MANIFEST_PATH) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=60, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY,
            entrypoint TEXT NOT NULL,
            config_hash TEXT NOT NULL,
            config_json TEXT NOT NULL,
            git_hash TEXT NOT NULL,
            started_at REAL NOT NULL,
            ended_at REAL,
            cache_hits INTEGER DEFAULT 0,
            cache_misses INTEGER DEFAULT 0,
            status TEXT DEFAULT 'running',
            notes TEXT DEFAULT ''
        )
        """
    )
    return conn


def start_run(
    entrypoint: str,
    config: Any,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    run_id: str | None = None,
) -> str:
    rid = run_id or str(uuid.uuid4())
    cfg_json = _canonical_json(config)
    conn = _connect(Path(manifest_path))
    try:
        conn.execute(
            """
            INSERT INTO runs(run_id, entrypoint, config_hash, config_json, git_hash, started_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (rid, entrypoint, config_hash(config), cfg_json, git_hash(), time.time()),
        )
        return rid
    finally:
        conn.close()


def finish_run(
    run_id: str,
    cache_hits: int = 0,
    cache_misses: int = 0,
    status: str = "ok",
    notes: str = "",
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
) -> None:
    conn = _connect(Path(manifest_path))
    try:
        conn.execute(
            """
            UPDATE runs
            SET ended_at = ?, cache_hits = ?, cache_misses = ?, status = ?, notes = ?
            WHERE run_id = ?
            """,
            (time.time(), cache_hits, cache_misses, status, notes, run_id),
        )
    finally:
        conn.close()


def get_run(run_id: str, manifest_path: str | Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    conn = _connect(Path(manifest_path))
    try:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(run_id)
        return dict(row)
    finally:
        conn.close()


@contextmanager
def run_manifest(entrypoint: str, config: Any) -> Iterator[dict[str, Any]]:
    rid = start_run(entrypoint, config)
    state = {"run_id": rid, "cache_hits": 0, "cache_misses": 0, "status": "ok", "notes": ""}
    try:
        yield state
    except Exception as exc:
        finish_run(rid, state["cache_hits"], state["cache_misses"], "failed", repr(exc))
        raise
    else:
        finish_run(
            rid,
            int(state.get("cache_hits", 0)),
            int(state.get("cache_misses", 0)),
            str(state.get("status", "ok")),
            str(state.get("notes", "")),
        )

