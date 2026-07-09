#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

export HF_MODEL="${HF_MODEL:-Qwen/Qwen2.5-7B}"
export MESH_DEVICE="${MESH_DEVICE:-N300}"

echo "Running Galaxy Qwen2.5-7B N300 1x2 performance baseline"
echo "Repo: $(pwd)"
echo "Branch: $(git branch --show-current 2>/dev/null || true)"
echo "Commit: $(git rev-parse --short HEAD 2>/dev/null || true)"
echo "Config: language/tt_llm/configs/galaxy_qwen25_7b_n300_submesh.json"

python language/tt_llm/run_mlperf_tt.py \
  --config language/tt_llm/configs/galaxy_qwen25_7b_n300_submesh.json \
  --prompts-file language/tt_llm/sample_prompts.json

echo "Run finished. Check:"
echo "  language/tt_llm/results/galaxy/qwen25_7b_n300_submesh/offline/performance/run_001"
echo "  data/llm"
