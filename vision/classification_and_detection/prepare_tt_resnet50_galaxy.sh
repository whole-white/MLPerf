#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
GENERAL_PERF_ROOT="${GENERAL_PERF_ROOT:-${REPO_ROOT}/general_perf}"
PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_VARIANT="${1:-resnet50-torch-fp32}"
DATASET_NAME="${2:-open_imagenet}"
DOWNLOAD_DIR="${GENERAL_PERF_ROOT}/download"
MODEL_DIR="${GENERAL_PERF_ROOT}/model_zoo/regular"
DATASET_DIR="${GENERAL_PERF_ROOT}/datasets"
MODEL_TAR="${DOWNLOAD_DIR}/resnet50.tar"
DATASET_TAR="${DOWNLOAD_DIR}/open_imagenet.tar"
MODEL_URL="https://lf-xpu-perf.bytetos.com/obj/bytemlperf-zoo/resnet50.tar"
DATASET_URL="https://lf-xpu-perf.bytetos.com/obj/bytemlperf-zoo/open_imagenet.tar"
SETUP_JSON="${GENERAL_PERF_ROOT}/resnet50_setup.json"

usage() {
  cat <<USAGE
Usage: $0 [resnet50-tf-fp32|resnet50-torch-fp32] [open_imagenet]

Downloads the ResNet50 model bundle and open_imagenet dataset bundle used by
Bytemlperf-style ResNet steps. Existing tar files are reused.

Environment:
  GENERAL_PERF_ROOT   Output root, default: ${REPO_ROOT}/general_perf
USAGE
}

if [[ "${MODEL_VARIANT}" == "-h" || "${MODEL_VARIANT}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ "${MODEL_VARIANT}" != "resnet50-tf-fp32" && "${MODEL_VARIANT}" != "resnet50-torch-fp32" ]]; then
  echo "Unsupported model variant: ${MODEL_VARIANT}" >&2
  usage >&2
  exit 2
fi

if [[ "${DATASET_NAME}" != "open_imagenet" ]]; then
  echo "Unsupported dataset: ${DATASET_NAME}" >&2
  usage >&2
  exit 2
fi

download_file() {
  local url="$1"
  local output="$2"
  if [[ -f "${output}" ]]; then
    echo "Reusing existing download: ${output}"
    return
  fi
  if command -v wget >/dev/null 2>&1; then
    wget -O "${output}" "${url}"
  elif command -v curl >/dev/null 2>&1; then
    curl -L "${url}" -o "${output}"
  else
    echo "Neither wget nor curl is available." >&2
    exit 3
  fi
}

mkdir -p "${DOWNLOAD_DIR}" "${MODEL_DIR}" "${DATASET_DIR}"

echo "******************* Downloading ResNet50 assets *******************"
echo "Repo: ${REPO_ROOT}"
echo "GENERAL_PERF_ROOT: ${GENERAL_PERF_ROOT}"
echo "Model variant: ${MODEL_VARIANT}"
echo "Dataset: ${DATASET_NAME}"

download_file "${MODEL_URL}" "${MODEL_TAR}"
tar xf "${MODEL_TAR}" -C "${MODEL_DIR}"

download_file "${DATASET_URL}" "${DATASET_TAR}"
tar xf "${DATASET_TAR}" -C "${DATASET_DIR}"

"${PYTHON_BIN}" - "${SETUP_JSON}" "${MODEL_VARIANT}" "${DATASET_NAME}" "${MODEL_DIR}" "${DATASET_DIR}" "${MODEL_TAR}" "${DATASET_TAR}" <<'PY'
import json
import sys
from datetime import datetime
from pathlib import Path

setup_json, model_variant, dataset_name, model_dir, dataset_dir, model_tar, dataset_tar = sys.argv[1:]
payload = {
    "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
    "benchmark": "resnet50",
    "model_variant": model_variant,
    "dataset": dataset_name,
    "model_dir": model_dir,
    "dataset_dir": dataset_dir,
    "model_tar": model_tar,
    "dataset_tar": dataset_tar,
}
Path(setup_json).write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
PY

echo "Extract Done."
echo "Setup JSON: ${SETUP_JSON}"
echo "For MLPerf reference ResNet runs, export:"
echo "  export MODEL_DIR=${MODEL_DIR}"
echo "  export DATA_DIR=${DATASET_DIR}/open_imagenet"
