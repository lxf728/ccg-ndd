#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="${SUITE_GENERATOR_GPU:-0}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HOME="${HF_HOME:-$ROOT/models}"

MODEL="${SUITE_GENERATOR_MODEL:-$ROOT/models/hub/Qwen--Qwen2.5-14B-Instruct}"
[ -e "$MODEL" ] || MODEL="Qwen/Qwen2.5-14B-Instruct"

python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name Qwen/Qwen2.5-14B-Instruct \
  --host 0.0.0.0 \
  --port 8003 \
  --gpu-memory-utilization "${SUITE_GENERATOR_GPU_MEMORY_UTILIZATION:-0.9}" \
  --max-model-len "${SUITE_GENERATOR_MAX_MODEL_LEN:-32768}" \
  --max-num-seqs "${SUITE_GENERATOR_MAX_NUM_SEQS:-64}" \
  --seed 13 \
  --trust-remote-code
