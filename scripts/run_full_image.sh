#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

API_BASE="${API_BASE:-http://127.0.0.1:8018/v1}"
MODEL="${MODEL:-Qwen3.5-27B}"
API_KEY="${API_KEY:-EMPTY}"
RUN_NAME="${RUN_NAME:-vread_lcb32k_full_image_$(date +%Y%m%d_%H%M%S)}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
MAX_IMAGES="${MAX_IMAGES:--1}"
START="${START:-0}"
LIMIT="${LIMIT:-0}"

python -m src.run_experiment \
  --datasets lcb32k \
  --settings full_image \
  --output-root runs \
  --run-name "${RUN_NAME}" \
  --start "${START}" \
  --limit "${LIMIT}" \
  --max-images "${MAX_IMAGES}" \
  --api-base "${API_BASE}" \
  --api-key "${API_KEY}" \
  --model "${MODEL}" \
  --temperature 0 \
  --seed 42 \
  --max-tokens "${MAX_TOKENS}" \
  --max-api-retries 3 \
  --api-retry-sleep 10 \
  --disable-thinking
