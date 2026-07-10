#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
TT_METAL_HOME="${TT_METAL_HOME:-/home/chongjin.zeng/tt-metal}"
PYTHON_BIN="${PYTHON_BIN:-python}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/data/resnet50}"
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT}/${TIMESTAMP}}"
LOG_PATH="${OUTPUT_DIR}/pytest.log"
JSON_PATH="${OUTPUT_DIR}/result.json"
TEST_TARGET="${TEST_TARGET:-models/demos/vision/classification/resnet50/ttnn_resnet/tests/test_demo.py::test_demo_sample}"
PREPARE_RESNET_ASSETS="${PREPARE_RESNET_ASSETS:-0}"
RESNET_MODEL_VARIANT="${RESNET_MODEL_VARIANT:-resnet50-torch-fp32}"
RESNET_DATASET="${RESNET_DATASET:-open_imagenet}"
PLATFORM_NAME="${PLATFORM_NAME:-Galaxy WH}"
PREPARE_SCRIPT="${SCRIPT_DIR}/prepare_tt_resnet50_galaxy.sh"

export TT_VISIBLE_DEVICES="${TT_VISIBLE_DEVICES:-0}"

mkdir -p "${OUTPUT_DIR}"

if [[ "${PREPARE_RESNET_ASSETS}" == "1" ]]; then
  echo "Preparing ResNet50 assets before TT demo smoke"
  bash "${PREPARE_SCRIPT}" "${RESNET_MODEL_VARIANT}" "${RESNET_DATASET}"
fi

cd "${TT_METAL_HOME}"

echo "Running TT ResNet50 demo smoke"
echo "Repo: ${REPO_ROOT}"
echo "TT_METAL_HOME: ${TT_METAL_HOME}"
echo "TT_VISIBLE_DEVICES: ${TT_VISIBLE_DEVICES}"
echo "PREPARE_RESNET_ASSETS: ${PREPARE_RESNET_ASSETS}"
echo "Platform: ${PLATFORM_NAME}"
echo "Test: ${TEST_TARGET}"
echo "Output: ${OUTPUT_DIR}"

start_s="$(date +%s)"
set +e
"${PYTHON_BIN}" -m pytest --disable-warnings "${TEST_TARGET}" >"${LOG_PATH}" 2>&1
exit_code=$?
set -e
end_s="$(date +%s)"
elapsed_s=$((end_s - start_s))

cat "${LOG_PATH}"

if [ "${exit_code}" -eq 0 ]; then
  status="PASS"
else
  status="FAIL"
fi

"${PYTHON_BIN}" - "${JSON_PATH}" "${TIMESTAMP}" "${status}" "${exit_code}" "${elapsed_s}" "${TT_METAL_HOME}" "${TT_VISIBLE_DEVICES}" "${TEST_TARGET}" "${LOG_PATH}" "${PREPARE_RESNET_ASSETS}" "${PLATFORM_NAME}" <<'PY'
import json
import re
import sys
from pathlib import Path

(
    json_path,
    timestamp,
    status,
    exit_code,
    elapsed_s,
    tt_metal_home,
    visible_devices,
    test_target,
    log_path,
    prepare_assets,
    platform_name,
) = sys.argv[1:]


def match_float(pattern, text):
    found = re.search(pattern, text)
    return float(found.group(1)) if found else None


def match_int(pattern, text):
    found = re.search(pattern, text)
    return int(found.group(1)) if found else None


log_file = Path(log_path)
log_text = log_file.read_text(encoding="utf-8", errors="replace") if log_file.exists() else ""
batch_size = match_int(r"batch size (\d+)", log_text)
preprocess_s = match_float(r"pre processing duration: ([0-9.]+) s", log_text)
weight_transfer_s = match_float(r"moving weights to device duration: ([0-9.]+) s", log_text)
compile_s = match_float(r"compile time: ([0-9.]+) s", log_text)
inference_no_cache_s = match_float(
    r"inference time for single run of model with batch size \d+ without using cache: ([0-9.]+) s",
    log_text,
)
inference_cache_s = match_float(
    r"inference time for \d+ run\(s\) of model with batch size \d+ and using cache: ([0-9.]+) s",
    log_text,
)
throughput = match_float(r"inference throughput: ([0-9.]+) inputs/s", log_text)
postprocess_s = match_float(r"post processing time: ([0-9.]+) s", log_text)
jit_match = re.search(r"JIT cache stats: (\d+)/(\d+) hits \(([0-9.]+)%\)", log_text)
pytest_match = re.search(r"=+\s+(\d+) passed(?:, (\d+) warning[s]?)? in ([0-9.]+)s\s+=+", log_text)
expected_labels = re.findall(r"Expected Label: (.*?), Predicted Label: (.*)", log_text)
correct_predictions = sum(1 for expected, predicted in expected_labels if expected.strip() == predicted.strip())
total_predictions = len(expected_labels) if expected_labels else None


def ms(seconds):
    return seconds * 1000.0 if seconds is not None else None


payload = {
    "timestamp": timestamp,
    "schema_version": 1,
    "benchmark": "resnet50",
    "model": "ResNet50",
    "platform": platform_name,
    "backend": "tt-metal-demo",
    "scenario": "demo_sample",
    "status": status,
    "exit_code": int(exit_code),
    "elapsed_s": int(elapsed_s),
    "batch_size": batch_size,
    "preprocess_ms": ms(preprocess_s),
    "weight_transfer_ms": ms(weight_transfer_s),
    "compile_time_ms": ms(compile_s),
    "inference_latency_ms": ms(inference_cache_s),
    "inference_latency_no_cache_ms": ms(inference_no_cache_s),
    "throughput_images_per_sec": throughput,
    "postprocess_ms": ms(postprocess_s),
    "jit_cache_hits": int(jit_match.group(1)) if jit_match else None,
    "jit_cache_total": int(jit_match.group(2)) if jit_match else None,
    "jit_cache_hit_rate": float(jit_match.group(3)) if jit_match else None,
    "pytest_passed": int(pytest_match.group(1)) if pytest_match else None,
    "pytest_warnings": int(pytest_match.group(2) or 0) if pytest_match else None,
    "pytest_duration_s": float(pytest_match.group(3)) if pytest_match else None,
    "correct_predictions": correct_predictions if total_predictions is not None else None,
    "total_predictions": total_predictions,
    "tt_metal_home": tt_metal_home,
    "tt_visible_devices": visible_devices,
    "prepare_resnet_assets": prepare_assets,
    "test_target": test_target,
    "log_path": log_path,
}
Path(json_path).write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
PY

echo "Result JSON: ${JSON_PATH}"
exit "${exit_code}"