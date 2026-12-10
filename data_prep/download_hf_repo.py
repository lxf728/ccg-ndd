#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

from huggingface_hub import HfApi


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def include_file(repo_id: str, filename: str) -> bool:
    if filename.startswith(".git"):
        return False
    if repo_id == "BAAI/bge-m3":
        excluded_prefixes = ("imgs/", "onnx/")
        excluded_names = {".gitattributes", "README.md", "long.jpg"}
        return not filename.startswith(excluded_prefixes) and filename not in excluded_names
    if repo_id.startswith("Qwen/"):
        return filename not in {".gitattributes", "README.md", "LICENSE"}
    if repo_id.startswith("mistralai/"):
        return filename not in {".gitattributes", "README.md", "passkey_example.json", "consolidated.safetensors"}
    return filename not in {".gitattributes", "README.md", "LICENSE"}


def download_file(repo_id: str, revision: str, filename: str, out_dir: Path, endpoint: str = "https://huggingface.co") -> None:
    target = out_dir / filename
    marker = target.with_name(target.name + ".complete")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and marker.exists():
        print(f"skip {repo_id}:{filename}")
        return
    encoded = quote(filename)
    url = f"{endpoint.rstrip('/')}/{repo_id}/resolve/{revision}/{encoded}"
    print(f"download {repo_id}:{filename}")
    cmd = [
        "curl",
        "-L",
        "-C",
        "-",
        "--fail",
        "--retry",
        "5",
        "--retry-delay",
        "5",
        "--speed-time",
        "60",
        "--speed-limit",
        "1024",
        "-o",
        str(target),
        url,
    ]
    result = subprocess.run(cmd)
    if result.returncode not in {0, 33}:
        result.check_returncode()
    marker.write_text("ok\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_id")
    parser.add_argument("--repo-type", default="model")
    parser.add_argument("--out-root", default=str(PROJECT_ROOT / "models" / "hub"))
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    args = parser.parse_args()

    api = HfApi(endpoint=args.endpoint)
    info = api.model_info(args.repo_id) if args.repo_type == "model" else api.dataset_info(args.repo_id)
    revision = str(info.sha)
    files = [filename for filename in api.list_repo_files(args.repo_id, repo_type=args.repo_type, revision=revision) if include_file(args.repo_id, filename)]
    out_dir = Path(args.out_root) / args.repo_id.replace("/", "--")
    out_dir.mkdir(parents=True, exist_ok=True)
    for filename in files:
        download_file(args.repo_id, revision, filename, out_dir, endpoint=args.endpoint)
    (out_dir / "REVISION").write_text(revision + "\n", encoding="utf-8")
    print(f"{args.repo_id} revision {revision} -> {out_dir}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
