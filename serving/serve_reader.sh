#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="${READER_GPU:-0}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HOME="${HF_HOME:-$ROOT/models}"

MODEL="${READER_MODEL:-$ROOT/models/hub/Qwen--Qwen3-8B}"
[ -e "$MODEL" ] || MODEL="Qwen/Qwen3-8B"

python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name Qwen/Qwen3-8B \
  --host 0.0.0.0 \
  --port 8001 \
  --gpu-memory-utilization "${READER_GPU_MEMORY_UTILIZATION:-0.9}" \
  --max-model-len "${READER_MAX_MODEL_LEN:-40960}" \
  --max-num-seqs "${READER_MAX_NUM_SEQS:-64}" \
  --seed 13 \
  --trust-remote-code
