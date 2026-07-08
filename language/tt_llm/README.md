# Tenstorrent LLM MLPerf Adapter

This is a first-pass MLPerf LoadGen wrapper for Tenstorrent LLM demos, starting from the `models/tt_transformers` path. It first tries the currently installed TT Python environment, then optional source paths from `--cl-lattice-path`, `CL_LATTICE_PATH`, or `TT_METAL_HOME`.

Initial target:

- `Qwen/Qwen2.5-7B` on N300 via `models/tt_transformers`
- Offline scenario first
- batch-1 first
- MLPerf logs plus TT-specific `tt_metrics.jsonl`

Smoke test without TT hardware:

```bash
python language/tt_llm/run_mlperf_tt.py \
  --config language/tt_llm/configs/mock.json \
  --prompts-file language/tt_llm/sample_prompts.json
```

N300 run:

```bash
export HF_MODEL=Qwen/Qwen2.5-7B
export MESH_DEVICE=N300
python language/tt_llm/run_mlperf_tt.py \
  --config language/tt_llm/configs/n300_qwen25_7b.json \
  --prompts-file language/tt_llm/sample_prompts.json

# If the environment has ttnn but not the tt-metal models package on PYTHONPATH:
# python language/tt_llm/run_mlperf_tt.py \
#   --config language/tt_llm/configs/n300_qwen25_7b.json \
#   --prompts-file language/tt_llm/sample_prompts.json \
#   --cl-lattice-path /path/to/tt-metal
```


Galaxy runs:

```bash
# 1x2 smoke on a Galaxy host, useful before using all 32 chips
python language/tt_llm/run_mlperf_tt.py \
  --config language/tt_llm/configs/galaxy_qwen25_7b_n300_submesh.json \
  --prompts-file language/tt_llm/sample_prompts.json

# Full Galaxy smoke with Qwen2.5-7B over the TG mesh
python language/tt_llm/run_mlperf_tt.py \
  --config language/tt_llm/configs/galaxy_qwen25_7b_full_tg.json \
  --prompts-file language/tt_llm/sample_prompts.json

# Llama3.1-70B on Galaxy, matching the demo's DP-4 batch-1 style
python language/tt_llm/run_mlperf_tt.py \
  --config language/tt_llm/configs/galaxy_llama31_70b.json \
  --prompts-file language/tt_llm/sample_prompts.json
```
Outputs are written under the configured output-dir:

- `mlperf_log_summary.txt`
- `mlperf_log_detail.txt`
- `tt_metrics.jsonl`
- `system_info.json`
- `resolved_config.json`

The TT backend intentionally mirrors `cl-lattice/models/tt_transformers/demo/simple_text_demo.py`:

- `ttnn.open_mesh_device(ttnn.MeshShape(...))`
- `prepare_generator_args(...)`
- `preprocess_inputs_prefill(...)`
- `Generator.prefill_forward_text(...)`
- `Generator.decode_forward(...)`

Server scenario and `FirstTokenComplete` should be added after confirming whether
the selected TT runner exposes stable per-token streaming semantics.

