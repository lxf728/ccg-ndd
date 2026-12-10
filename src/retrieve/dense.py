from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.store.datasets import processed_dir


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def _embedding_config() -> dict[str, str]:
    cfg = PROJECT_ROOT / "configs" / "model" / "embedding.yaml"
    values = {
        "model_id": "BAAI/bge-m3",
        "local_path": "",
        "device": "cuda:4",
        "batch_size": "32",
    }
    if cfg.exists():
        for line in cfg.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition(":")
            if sep and key.strip() in values:
                values[key.strip()] = value.strip()
    return values


def _embedding_model_path() -> str:
    config = _embedding_config()
    model_id = config["model_id"]
    local_path = config["local_path"]
    if local_path and Path(local_path).exists():
        return local_path
    return model_id


def _embedding_batch_size() -> int:
    try:
        return max(1, int(_embedding_config()["batch_size"]))
    except ValueError:
        return 32


def embedding_config_device() -> str:
    return _embedding_config()["device"]


def warn_if_cuda_visible_unset() -> None:
    device = embedding_config_device()
    if device.startswith("cuda") and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        print(
            f"WARNING: CUDA_VISIBLE_DEVICES is not set; embedding will use configured device {device}. "
            "Run nvidia-smi first and override CUDA_VISIBLE_DEVICES if needed.",
            file=sys.stderr,
        )


def _torch_device(torch_module: Any) -> Any:
    configured = embedding_config_device()
    if configured == "cpu" or not torch_module.cuda.is_available():
        return torch_module.device("cpu")
    if not configured.startswith("cuda"):
        return torch_module.device(configured)

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        configured_index = configured.split(":", 1)[1] if ":" in configured else ""
        visible_ids = [item.strip() for item in visible.split(",") if item.strip()]
        if configured_index and configured_index in visible_ids:
            return torch_module.device(f"cuda:{visible_ids.index(configured_index)}")
        return torch_module.device("cuda:0")

    device = torch_module.device(configured)
    if device.index is not None and device.index >= torch_module.cuda.device_count():
        raise RuntimeError(
            f"Configured embedding device {configured} is unavailable; "
            f"torch sees {torch_module.cuda.device_count()} CUDA devices."
        )
    return device


def _entries_hash(entries: list[dict[str, Any]]) -> str:
    blob = json.dumps(
        [(entry.get("entry_id"), entry.get("text")) for entry in entries],
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _hashed_embed(text: str, dim: int = 384) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for token in _tokenize(text):
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm:
        vec /= norm
    return vec


def _load_entries(dataset: str) -> list[dict[str, Any]]:
    path = processed_dir(dataset) / "store.jsonl"
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class Embedder:
    def __init__(self, allow_fallback: bool = False) -> None:
        self.backend = "hash"
        self.model: Any = None
        self.tokenizer: Any = None
        self.device: Any = None
        if allow_fallback:
            return
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            model_path = _embedding_model_path()
            self.device = _torch_device(torch)
            self.batch_size = _embedding_batch_size()
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            local_only = Path(model_path).exists()
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=local_only)
            self.model = AutoModel.from_pretrained(
                model_path,
                torch_dtype=dtype,
                local_files_only=local_only,
            ).to(self.device)
            self.model.eval()
            self.backend = "bge-m3"
        except Exception as exc:
            if not allow_fallback:
                raise RuntimeError(
                    "BGE-M3 embedder could not be loaded. Run scripts/download_models.sh first. "
                    "Unit tests may call DenseIndex.from_dataset(..., allow_fallback=True)."
                ) from exc
            self.model = None

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.model is not None:
            import torch

            vectors = []
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=8192,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                with torch.inference_mode():
                    output = self.model(**encoded)
                    dense = output.last_hidden_state[:, 0]
                    dense = torch.nn.functional.normalize(dense, p=2, dim=1)
                vectors.append(dense.float().cpu().numpy())
            arr = np.concatenate(vectors, axis=0).astype(np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / np.maximum(norms, 1e-12)
            return arr
        return np.vstack([_hashed_embed(text) for text in texts]).astype(np.float32)


@dataclass
class DenseIndex:
    dataset: str
    entries: list[dict[str, Any]]
    embeddings: np.ndarray
    embedder: Embedder

    @classmethod
    def from_dataset(cls, dataset: str, force_rebuild: bool = False, allow_fallback: bool = False) -> "DenseIndex":
        entries = _load_entries(dataset)
        out_dir = processed_dir(dataset)
        emb_path = out_dir / "emb.npy"
        meta_path = out_dir / "emb_meta.json"
        digest = _entries_hash(entries)
        embedder = Embedder(allow_fallback=allow_fallback)
        if not force_rebuild and emb_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("entries_hash") == digest and meta.get("backend") == embedder.backend:
                    return cls(dataset, entries, np.load(emb_path), embedder)
            except Exception:
                pass
        embeddings = embedder.encode([str(entry.get("text", "")) for entry in entries]) if entries else np.zeros((0, 384), dtype=np.float32)
        np.save(emb_path, embeddings)
        meta_path.write_text(
            json.dumps({"entries_hash": digest, "backend": embedder.backend, "count": len(entries)}, indent=2),
            encoding="utf-8",
        )
        return cls(dataset, entries, embeddings, embedder)

    def search(self, haystack_id: str, query: str, top_k: int = 50) -> list[tuple[dict[str, Any], float]]:
        if not self.entries:
            return []
        q_vec = self.embedder.encode([query])[0]
        mask = [idx for idx, entry in enumerate(self.entries) if str(entry.get("question_id")) == str(haystack_id)]
        if not mask:
            return []
        scores = self.embeddings[mask] @ q_vec
        scored = [
            (self.entries[mask[idx]], float(scores[idx]))
            for idx in range(len(mask))
            if not math.isnan(float(scores[idx]))
        ]
        scored.sort(key=lambda item: (-item[1], str(item[0].get("entry_id", ""))))
        return scored[:top_k]
