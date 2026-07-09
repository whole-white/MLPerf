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

export TT_VISIBLE_DEVICES="${TT_VISIBLE_DEVICES:-0}"

mkdir -p "${OUTPUT_DIR}"

cd "${TT_METAL_HOME}"

echo "Running TT ResNet50 demo smoke"
echo "Repo: ${REPO_ROOT}"
echo "TT_METAL_HOME: ${TT_METAL_HOME}"
echo "TT_VISIBLE_DEVICES: ${TT_VISIBLE_DEVICES}"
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

"${PYTHON_BIN}" - "${JSON_PATH}" "${TIMESTAMP}" "${status}" "${exit_code}" "${elapsed_s}" "${TT_METAL_HOME}" "${TT_VISIBLE_DEVICES}" "${TEST_TARGET}" "${LOG_PATH}" <<'PY'
import json
import sys
from pathlib import Path

json_path, timestamp, status, exit_code, elapsed_s, tt_metal_home, visible_devices, test_target, log_path = sys.argv[1:]
payload = {
    "timestamp": timestamp,
    "benchmark": "resnet50",
    "backend": "tt-metal-demo",
    "scenario": "demo_sample",
    "status": status,
    "exit_code": int(exit_code),
    "elapsed_s": int(elapsed_s),
    "tt_metal_home": tt_metal_home,
    "tt_visible_devices": visible_devices,
    "test_target": test_target,
    "log_path": log_path,
}
Path(json_path).write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
PY

echo "Result JSON: ${JSON_PATH}"
exit "${exit_code}"