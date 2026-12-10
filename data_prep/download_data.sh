#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
export HF_HOME="${HF_HOME:-$ROOT/models}"
mkdir -p data/longmemeval/raw data/locomo/raw models

MANIFEST="models/DOWNLOAD_MANIFEST.md"
touch "$MANIFEST"

if hf download xiaowu0162/longmemeval --repo-type dataset --local-dir data/longmemeval/raw; then
  echo "- [x] xiaowu0162/longmemeval -> data/longmemeval/raw" >> "$MANIFEST"
elif curl -L -C - --retry 5 --retry-delay 5 \
  -o data/longmemeval/raw/longmemeval_s \
  https://huggingface.co/datasets/xiaowu0162/longmemeval/resolve/main/longmemeval_s; then
  echo "- [x] xiaowu0162/longmemeval longmemeval_s -> data/longmemeval/raw/longmemeval_s" >> "$MANIFEST"
else
  echo "- [ ] xiaowu0162/longmemeval dataset -> data/longmemeval/raw" >> "$MANIFEST"
fi

if [ ! -d data/locomo/raw/locomo_repo ]; then
  if git clone --depth 1 https://github.com/snap-research/locomo.git data/locomo/raw/locomo_repo; then
    found="0"
    while IFS= read -r path; do
      cp "$path" "data/locomo/raw/locomo10.json"
      found="1"
      break
    done < <(find data/locomo/raw/locomo_repo -type f -name 'locomo10.json' | sort)
    if [ "$found" = "1" ]; then
      echo "- [x] snap-research/locomo locomo10.json -> data/locomo/raw/locomo10.json" >> "$MANIFEST"
    else
      echo "- [ ] snap-research/locomo locomo10.json -> data/locomo/raw/locomo10.json" >> "$MANIFEST"
    fi
  else
    echo "- [ ] snap-research/locomo locomo10 JSON -> data/locomo/raw" >> "$MANIFEST"
  fi
fi
