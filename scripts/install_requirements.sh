#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
PIP_BIN="${PIP_BIN:-${PYTHON_BIN} -m pip}"
REQUIREMENTS="${REQUIREMENTS:-requirements.txt}"
INSTALL_MODE="${INSTALL_MODE:-beijing}"

case "${INSTALL_MODE}" in
  beijing)
    ${PIP_BIN} install -r "${REQUIREMENTS}" \
      --index-url http://nexus.local.clusters/repository/pypi-proxy/simple/ \
      --trusted-host nexus.local.clusters
    ;;
  proxy)
    export http_proxy="${http_proxy:-http://whitelist-proxy.cybertron.svc.cluster.local:7891}"
    export https_proxy="${https_proxy:-http://whitelist-proxy.cybertron.svc.cluster.local:7891}"
    ${PIP_BIN} install -r "${REQUIREMENTS}" \
      -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
    ;;
  default)
    ${PIP_BIN} install -r "${REQUIREMENTS}"
    ;;
  *)
    echo "Unknown INSTALL_MODE=${INSTALL_MODE}. Use beijing, proxy, or default." >&2
    exit 2
    ;;
esac
