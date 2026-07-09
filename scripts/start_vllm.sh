#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

: "${MODEL_PATH:?Set MODEL_PATH to the local model directory or HuggingFace model ID.}"

SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$(basename "${MODEL_PATH}")}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8018}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_IMAGES="${MAX_IMAGES:-}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/logs}"
VLLM_BIN="${VLLM_BIN:-vllm}"

mkdir -p "${LOG_DIR}"

export CUDA_VISIBLE_DEVICES
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export VLLM_DISABLE_COMPILE_CACHE="${VLLM_DISABLE_COMPILE_CACHE:-1}"
export TORCH_COMPILE_DISABLE="${TORCH_COMPILE_DISABLE:-1}"
export VLLM_TORCH_COMPILE_LEVEL="${VLLM_TORCH_COMPILE_LEVEL:-0}"

MM_LIMIT_ARGS=()
if [[ -n "${MAX_IMAGES}" ]]; then
  MM_LIMIT_ARGS=(--limit-mm-per-prompt "{\"image\":${MAX_IMAGES}}")
fi

LOG_FILE="${LOG_DIR}/vllm_${SERVED_MODEL_NAME}_port${PORT}.log"

nohup "${VLLM_BIN}" serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --distributed-executor-backend mp \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  "${MM_LIMIT_ARGS[@]}" \
  --trust-remote-code \
  --reasoning-parser qwen3 \
  --compilation-config '{"mode":0}' \
  --enforce-eager \
  > "${LOG_FILE}" 2>&1 &

echo "Started ${SERVED_MODEL_NAME} on ${HOST}:${PORT}; PID=$!"
echo "Log: ${LOG_FILE}"
echo "API base: http://127.0.0.1:${PORT}/v1"
