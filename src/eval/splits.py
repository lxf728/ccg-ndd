from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = PROJECT_ROOT / "data" / "splits"


def _load(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_audit(dataset: str) -> list[dict[str, Any]]:
    """Load the audit split allowed for audit, graph construction, repair, and tuning."""
    return _load(SPLIT_DIR / f"{dataset}_audit.json")


def load_test(dataset: str) -> list[dict[str, Any]]:
    """FINAL EVALUATION ONLY: do not import this from audit or repair modules."""
    return _load(SPLIT_DIR / f"{dataset}_test.json")

