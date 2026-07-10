#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

export HF_MODEL="${HF_MODEL:-LLM-Research/Llama-3.3-70B-Instruct}"
export MESH_DEVICE="${MESH_DEVICE:-T3K}"

echo "Running Galaxy Llama-3.3-70B T3K-row smoke"
echo "Repo: $(pwd)"
echo "Branch: $(git branch --show-current 2>/dev/null || true)"
echo "Commit: $(git rev-parse --short HEAD 2>/dev/null || true)"
echo "Config: language/tt_llm/configs/galaxy_llama33_70b_t3k_smoke.json"

python language/tt_llm/run_mlperf_tt.py \
  --config language/tt_llm/configs/galaxy_llama33_70b_t3k_smoke.json \
  --prompts-file language/tt_llm/sample_prompts.json

echo "Run finished. Check:"
echo "  language/tt_llm/results/galaxy/llama33_70b_t3k_row/offline/smoke/run_001"
echo "  data/llm"
