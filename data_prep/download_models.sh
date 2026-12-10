#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
export HF_HOME="${HF_HOME:-$ROOT/models}"
mkdir -p "$HF_HOME"

MANIFEST="$HF_HOME/DOWNLOAD_MANIFEST.md"
touch "$MANIFEST"

download_model() {
  local model_id="$1"
  echo "Downloading ${model_id}"
  if python data_prep/download_hf_repo.py "$model_id"; then
    echo "- [x] ${model_id}" >> "$MANIFEST"
  else
    echo "- [ ] ${model_id} (manual download required; target HF_HOME=${HF_HOME})" >> "$MANIFEST"
    return 0
  fi
}

download_model "Qwen/Qwen3-8B"
download_model "NousResearch/Meta-Llama-3.1-8B-Instruct"
download_model "mistralai/Ministral-8B-Instruct-2410"
download_model "BAAI/bge-m3"

cat >> "$MANIFEST" <<'EOF'

After successful downloads, fill the actual resolved revision hashes into:
- configs/model/reader_s.yaml
- configs/model/judge.yaml
- configs/model/embedding.yaml
EOF
