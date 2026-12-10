#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="${JUDGE_GPU:-1}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HOME="${HF_HOME:-$ROOT/models}"

MODEL="${JUDGE_MODEL:-$ROOT/models/hub/mistralai--Ministral-8B-Instruct-2410}"
[ -e "$MODEL" ] || MODEL="mistralai/Ministral-8B-Instruct-2410"

python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name mistralai/Ministral-8B-Instruct-2410 \
  --host 0.0.0.0 \
  --port 8002 \
  --gpu-memory-utilization "${JUDGE_GPU_MEMORY_UTILIZATION:-0.9}" \
  --max-model-len "${JUDGE_MAX_MODEL_LEN:-32768}" \
  --max-num-seqs "${JUDGE_MAX_NUM_SEQS:-64}" \
  --seed 13
