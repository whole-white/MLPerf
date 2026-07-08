#!/usr/bin/env bash
set -euo pipefail

python language/tt_llm/run_mlperf_tt.py \
  --config language/tt_llm/configs/mock.json \
  --prompts-file language/tt_llm/sample_prompts.json

