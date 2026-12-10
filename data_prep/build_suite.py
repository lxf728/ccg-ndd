#!/usr/bin/env python
from __future__ import annotations

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

tmp_dir = PROJECT_ROOT / ".tmp"
tmp_dir.mkdir(parents=True, exist_ok=True)
import os

os.environ.setdefault("TMPDIR", str(tmp_dir))

from src.store.build_store import build_store
from src.suite.generate import build_suite


def main() -> None:
    suite_report = build_suite(write=True)
    store_stats = build_store("suite", allow_token_fallback=True)
    print(json.dumps({"suite": suite_report, "store": store_stats}, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
