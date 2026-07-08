#!/usr/bin/env bash
set -euo pipefail

export HF_MODEL="${HF_MODEL:-meta-llama/Llama-3.1-70B}"
export MESH_DEVICE="${MESH_DEVICE:-TG}"

python language/tt_llm/run_mlperf_tt.py \
  --config language/tt_llm/configs/galaxy_llama31_70b.json \
  --prompts-file language/tt_llm/sample_prompts.json