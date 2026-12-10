#!/bin/bash
# Launch the seeded local reader/judge used by every open-weight chain.
# Requires two vLLM-capable GPUs or one >=60GB GPU; models resolve from
# $MODELS_DIR (local snapshots) or the Hugging Face hub ids below.
set -e
MODELS_DIR="${MODELS_DIR:-}"
READER="${READER:-${MODELS_DIR:+$MODELS_DIR/Qwen--Qwen3-8B}}"
READER="${READER:-Qwen/Qwen3-8B}"
JUDGE="${JUDGE:-${MODELS_DIR:+$MODELS_DIR/mistralai--Ministral-8B-Instruct-2410}}"
JUDGE="${JUDGE:-mistralai/Ministral-8B-Instruct-2410}"
mkdir -p logs_local
CUDA_VISIBLE_DEVICES=${READER_GPU:-0} nohup python -m vllm.entrypoints.openai.api_server \
  --model "$READER" --served-model-name Qwen/Qwen3-8B \
  --host 127.0.0.1 --port 8001 \
  --gpu-memory-utilization ${READER_UTIL:-0.42} --max-model-len 32768 --max-num-seqs 48 \
  --seed 13 --trust-remote-code > logs_local/reader.log 2>&1 &
echo "READER_PID=$!"
sleep 90
CUDA_VISIBLE_DEVICES=${JUDGE_GPU:-0} nohup python -m vllm.entrypoints.openai.api_server \
  --model "$JUDGE" --served-model-name mistralai/Ministral-8B-Instruct-2410 \
  --host 127.0.0.1 --port 8002 \
  --gpu-memory-utilization ${JUDGE_UTIL:-0.85} --max-model-len 16384 --max-num-seqs 48 \
  --seed 13 > logs_local/judge.log 2>&1 &
echo "JUDGE_PID=$!"
