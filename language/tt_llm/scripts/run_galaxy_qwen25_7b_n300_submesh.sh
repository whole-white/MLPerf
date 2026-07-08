#!/usr/bin/env bash
set -euo pipefail

export HF_MODEL="${HF_MODEL:-Qwen/Qwen2.5-7B}"
export MESH_DEVICE="${MESH_DEVICE:-N300}"

python language/tt_llm/run_mlperf_tt.py \
  --config language/tt_llm/configs/galaxy_qwen25_7b_n300_submesh.json \
  --prompts-file language/tt_llm/sample_prompts.json