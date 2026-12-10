#!/usr/bin/env bash
# Qwen3-8B serving as the JUDGE for the Ministral-reader chain (reader and
# judge must be different families; Ministral itself is the reader there).
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${JUDGE_GPU:-0}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${JUDGE_MODEL:-$ROOT/models/hub/Qwen--Qwen3-8B}"
[ -e "$MODEL" ] || MODEL="Qwen/Qwen3-8B"

exec python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name Qwen/Qwen3-8B \
  --host 127.0.0.1 \
  --port "${JUDGE_PORT:-8001}" \
  --gpu-memory-utilization "${JUDGE_GPU_MEMORY_UTILIZATION:-0.9}" \
  --max-model-len "${JUDGE_MAX_MODEL_LEN:-32768}" \
  --max-num-seqs "${JUDGE_MAX_NUM_SEQS:-64}" \
  --seed 13 \
  --trust-remote-code
