from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from src.common.tokens import count_tokens
from src.store.datasets import processed_dir


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_store_entries(dataset: str) -> list[dict[str, Any]]:
    with (processed_dir(dataset) / "store.jsonl").open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _cue_line(cue: str) -> str:
    return f"NDD cue: {cue.strip()}"


def apply_edits_to_entries(entries: Iterable[dict[str, Any]], edits: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cues_by_entry: dict[str, list[str]] = defaultdict(list)
    for edit in edits:
        left_id = str(edit["left_id"])
        right_id = str(edit["right_id"])
        left_cue = str(edit.get("cue_left", "")).strip()
        right_cue = str(edit.get("cue_right", "")).strip()
        if left_cue and left_cue not in cues_by_entry[left_id]:
            cues_by_entry[left_id].append(left_cue)
        if right_cue and right_cue not in cues_by_entry[right_id]:
            cues_by_entry[right_id].append(right_cue)

    output = []
    added_tokens = 0
    edited_entries = 0
    for entry in entries:
        row = dict(entry)
        entry_id = str(row.get("entry_id", ""))
        cues = cues_by_entry.get(entry_id, [])
        if cues:
            additions = "\n".join(_cue_line(cue) for cue in cues)
            row["text"] = f"{row.get('text', '')}\n{additions}"
            row["ndd_cues"] = list(cues)
            row["token_count"] = int(row.get("token_count", 0)) + count_tokens(additions, allow_fallback=True)
            added_tokens += count_tokens(additions, allow_fallback=True)
            edited_entries += 1
        output.append(row)
    return output, {
        "edited_entries": edited_entries,
        "added_tokens": added_tokens,
        "entries": len(output),
    }


def write_store(path: Path, entries: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for entry in entries:
            fh.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")


def write_edits(path: Path, edits: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for edit in edits:
            fh.write(json.dumps(edit, ensure_ascii=False, sort_keys=True) + "\n")
