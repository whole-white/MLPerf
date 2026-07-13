#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

export HF_MODEL="${HF_MODEL:-LLM-Research/Llama-3.3-70B-Instruct}"
export MESH_DEVICE="${MESH_DEVICE:-TG}"
export TT_LLAMA_TEXT_VER="${TT_LLAMA_TEXT_VER:-llama3_70b_galaxy}"

CONFIG="language/tt_llm/configs/galaxy_llama33_70b_tp32_smoke.json"

cat <<EOF
Running Galaxy Llama-3.3-70B TP32 smoke
Repo: $(pwd)
Branch: $(git branch --show-current 2>/dev/null || true)
Commit: $(git rev-parse --short HEAD 2>/dev/null || true)
Config: ${CONFIG}
EOF

python language/tt_llm/run_mlperf_tt.py \
  --config "${CONFIG}" \
  --prompts-file language/tt_llm/sample_prompts.json \
  "$@"

echo "Run finished. Check:"
echo "  language/tt_llm/results/galaxy/llama33_70b_tp32/offline/smoke/run_001"
echo "  data/llm"

