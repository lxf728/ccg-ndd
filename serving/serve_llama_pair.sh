#!/usr/bin/env bash
# Second open reader family: Llama-3.1-8B-Instruct.
# Weights: the ungated NousResearch republication of meta-llama/Llama-3.1-8B-Instruct
# (revision d10aef7999a2b5ba950ab3974312feeedbfe0b77). Point READER_MODEL at a
# local snapshot directory, or leave unset to resolve from the Hugging Face hub.
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${READER_GPU:-0}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

MODEL="${READER_MODEL:-NousResearch/Meta-Llama-3.1-8B-Instruct}"

exec python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name NousResearch/Meta-Llama-3.1-8B-Instruct \
  --host 127.0.0.1 \
  --port "${READER_PORT:-8003}" \
  --gpu-memory-utilization "${READER_GPU_MEMORY_UTILIZATION:-0.9}" \
  --max-model-len "${READER_MAX_MODEL_LEN:-40960}" \
  --max-num-seqs "${READER_MAX_NUM_SEQS:-64}" \
  --seed 13
