#!/usr/bin/env python3
"""Generate BGE-M3 dense embeddings for longmemeval_m (2.7M entries).

Uses the single GPU configured in configs/model/embedding.yaml.
Expected time: ~10-15 min on H100 with batch_size=512.
Output: data/longmemeval_m/processed/emb.npy  (~11 GB, 2708638 × 1024 float32)
"""
import sys, os, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Force single GPU
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

# Temporarily patch batch_size to 512 for speed
import configs  # noqa: F401 — just to make sure imports work
import yaml
_cfg_path = ROOT / "configs" / "model" / "embedding.yaml"
_orig = yaml.safe_load(_cfg_path.read_text())
_fast = dict(_orig, batch_size="512")
_cfg_path.write_text(yaml.dump(_fast))
print("Patched batch_size → 512", flush=True)

try:
    from src.retrieve.dense import DenseIndex
    t0 = time.time()
    print(f"Building DenseIndex for longmemeval_m ({2_708_638:,} entries)...", flush=True)
    idx = DenseIndex.from_dataset("longmemeval_m", force_rebuild=False)
    elapsed = time.time() - t0
    print(f"Done in {elapsed/60:.1f} min. count={idx.count}", flush=True)
finally:
    # Restore original config
    _cfg_path.write_text(yaml.dump(_orig))
    print("Restored original batch_size", flush=True)
