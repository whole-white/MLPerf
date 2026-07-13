from __future__ import annotations

import json
import logging
import math
import os
import sys
import tempfile
import traceback
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .base import GenerationResult, PromptSample


LOGGER = logging.getLogger(__name__)


_MESH_SHAPES = {
    "N150": (1, 1),
    "N300": (1, 2),
    "N150x4": (1, 4),
    "T3K": (1, 8),
    "TG": (8, 4),
}


class TTTransformersBackend:
    """Adapter around models/tt_transformers demo code.

    This mirrors models/tt_transformers/demo/simple_text_demo.py while keeping
    the MLPerf-facing surface small. The default is the batch-1 Offline path;
    Galaxy can opt into data parallel groups with batch_size/data_parallel.
    """

    name = "tt-transformers"

    def __init__(
        self,
        cl_lattice_path: Optional[str] = None,
        model_path: str = "Qwen/Qwen2.5-7B",
        model_root: Optional[str] = None,
        runtime_model_name: Optional[str] = None,
        mesh_device: str = "N300",
        mesh_shape: Optional[List[int]] = None,
        max_seq_len: int = 1024,
        max_new_tokens: int = 128,
        batch_size: int = 1,
        instruct: bool = True,
        paged_attention: bool = True,
        page_block_size: int = 32,
        page_max_num_blocks: int = 1024,
        temperature: float = 0.0,
        top_p: float = 0.08,
        top_k: int = 32,
        enable_trace: bool = True,
        warmup_prefill: bool = True,
        data_parallel: int = 1,
        num_layers: Optional[int] = None,
        use_prefetcher: bool = False,
        use_hf_rope: bool = False,
        trace_region_size: Optional[int] = None,
        fabric_config: Optional[str] = None,
        physical_device_ids: Optional[List[int]] = None,
        tt_visible_devices: Optional[str] = None,
        use_physical_device_ids: bool = False,
        num_command_queues: int = 1,
        hf_offline: bool = True,
        debug_mesh_mappers: bool = False,
        row_submesh_mapper_workaround: bool = False,
        rmsnorm_l1_workaround: bool = False,
        kv_cache_clear_policy: str = "full",
        sampling_mode: str = "host",
        decode_output_text: bool = True,
        disable_batched_prefill: bool = False,
        batched_prefill_kv_cache_workaround: bool = False,
        tt_implementation: str = "tt_transformers",
        skip_galaxy_prefill_warmup: bool = False,
    ):
        self.cl_lattice_path = Path(cl_lattice_path).expanduser() if cl_lattice_path else None
        self.model_path = model_path
        self.model_root = Path(model_root).expanduser() if model_root else None
        self.runtime_model_name = runtime_model_name
        self.resolved_model_path = self._resolve_model_path()
        self.runtime_model_path = self._prepare_runtime_model_path()
        self.mesh_device_name = mesh_device
        self.mesh_shape = tuple(mesh_shape) if mesh_shape else _MESH_SHAPES.get(mesh_device, (1, 2))
        self.max_seq_len = max_seq_len
        self.max_new_tokens = max_new_tokens
        self.batch_size_per_dp = max(1, int(batch_size))
        self.batch_size = self.batch_size_per_dp * max(1, int(data_parallel))
        self.instruct = bool(instruct)
        self.paged_attention = bool(paged_attention)
        self.page_params = {
            "page_block_size": page_block_size,
            "page_max_num_blocks_per_dp": page_max_num_blocks,
        }
        self.sampling_params: Dict[str, Any] = {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
        }
        self.enable_trace = enable_trace
        self.warmup_prefill = bool(warmup_prefill)
        self.data_parallel = max(1, int(data_parallel))
        self.num_layers = num_layers
        self.use_prefetcher = use_prefetcher
        self.use_hf_rope = use_hf_rope
        self.trace_region_size = trace_region_size
        self.fabric_config = fabric_config
        self.physical_device_ids = list(physical_device_ids) if physical_device_ids else None
        self.tt_visible_devices = tt_visible_devices
        self.use_physical_device_ids = bool(use_physical_device_ids)
        self.num_command_queues = num_command_queues
        self.hf_offline = bool(hf_offline)
        self.debug_mesh_mappers = bool(debug_mesh_mappers)
        self.row_submesh_mapper_workaround = bool(row_submesh_mapper_workaround)
        self.rmsnorm_l1_workaround = bool(rmsnorm_l1_workaround)
        self.kv_cache_clear_policy = self._normalize_kv_cache_clear_policy(kv_cache_clear_policy)
        self.sampling_mode = self._normalize_sampling_mode(sampling_mode)
        self.decode_output_text = bool(decode_output_text)
        self.disable_batched_prefill = bool(disable_batched_prefill)
        self.batched_prefill_kv_cache_workaround = bool(batched_prefill_kv_cache_workaround)
        self.tt_implementation = str(tt_implementation or "tt_transformers").strip().lower().replace("-", "_")
        self.skip_galaxy_prefill_warmup = bool(skip_galaxy_prefill_warmup)
        self._loaded = False
        self._generated_once = False
        self._fabric_enabled = False
        self._original_core_coord = None
        self._original_core_range = None
        self._original_core_range_set = None
        self._original_num_cores_to_corerangeset_in_subcoregrids = None
        self._galaxy_dram_prefetcher_bypass_installed = False


    @staticmethod
    def _normalize_kv_cache_clear_policy(value: str) -> str:
        policy = str(value or "full").strip().lower().replace("_", "-")
        if policy in {"1", "true", "yes", "full"}:
            return "full"
        if policy in {"0", "false", "no", "none", "disabled", "skip"}:
            return "none"
        if policy in {"page-table", "page-table-only", "page_table_only", "metadata"}:
            return "page-table-only"
        raise ValueError(f"Unsupported kv cache clear policy: {value}")

    @staticmethod
    def _normalize_sampling_mode(value: str) -> str:
        mode = str(value or "host").strip().lower().replace("_", "-")
        if mode in {"host", "sample-host"}:
            return "host"
        if mode in {"greedy", "argmax"}:
            return "greedy"
        if mode == "auto":
            return "auto"
        raise ValueError(f"Unsupported sampling mode: {value}")
    def load(self) -> None:
        if self._loaded:
            return

        LOGGER.info("Loading TT backend implementation=%s model=%s resolved_model=%s runtime_model=%s mesh=%s shape=%s physical_device_ids=%s batch_per_dp=%d data_parallel=%d", self.tt_implementation, self.model_path, self.resolved_model_path, self.runtime_model_path, self.mesh_device_name, self.mesh_shape, self.physical_device_ids, self.batch_size_per_dp, self.data_parallel)
        cl_lattice_path = self._resolve_cl_lattice_path()
        if cl_lattice_path is not None:
            sys.path.insert(0, str(cl_lattice_path))
            LOGGER.info("Using TT source path: %s", cl_lattice_path)

        os.environ["HF_MODEL"] = self.runtime_model_path
        os.environ["MESH_DEVICE"] = self.mesh_device_name
        visible_devices = self.tt_visible_devices
        if visible_devices is None and self.physical_device_ids is not None and not self.use_physical_device_ids:
            visible_devices = ",".join(str(device_id) for device_id in self.physical_device_ids)
        if visible_devices:
            os.environ["TT_VISIBLE_DEVICES"] = str(visible_devices)
            LOGGER.info("Using TT_VISIBLE_DEVICES=%s", visible_devices)
        if self.hf_offline:
            os.environ["CI"] = "true"
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["HF_DATASETS_OFFLINE"] = "1"
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            LOGGER.info("Enabled HuggingFace offline/local-files mode")

        try:
            import torch  # type: ignore
            import ttnn  # type: ignore
            from models.tt_transformers.demo.simple_text_demo import (  # type: ignore
                prepare_generator_args,
            )
            from models.tt_transformers.tt.common import (  # type: ignore
                preprocess_inputs_prefill,
                sample_host,
            )
            from models.tt_transformers.tt.generator import Generator  # type: ignore
            from models.tt_transformers.tt.model_config import DecodersPrecision  # type: ignore
            from models.common.rmsnorm import RMSNorm  # type: ignore
            from models.tt_transformers.tt.attention import Attention  # type: ignore
        except ModuleNotFoundError as exc:
            searched = ", ".join(str(path) for path in self._candidate_cl_lattice_paths())
            raise ModuleNotFoundError(
                "Could not import Tenstorrent tt_transformers modules. "
                "Run from an environment where tt-metal/cl-lattice is installed, "
                "or pass --cl-lattice-path /path/to/tt-metal, or set CL_LATTICE_PATH. "
                f"Searched source paths: {searched or '<none>'}. Original error: {exc}"
            ) from exc

        if self.tt_implementation == "llama3_70b_galaxy":
            try:
                from models.demos.llama3_70b_galaxy.demo.text_demo import (  # type: ignore
                    create_tt_model as create_galaxy_llama_model,
                )
                from models.demos.llama3_70b_galaxy.tt.generator import (  # type: ignore
                    Generator as GalaxyLlamaGenerator,
                    SamplingParams as GalaxySamplingParams,
                )
                from models.demos.llama3_70b_galaxy.tt.model_config import (  # type: ignore
                    LlamaOptimizations as GalaxyLlamaOptimizations,
                )
                from models.demos.t3000.llama2_70b.reference.llama.llama31_8b.tokenizer import (  # type: ignore
                    Tokenizer as GalaxyLlamaTokenizer,
                )
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "Could not import Galaxy Llama 70B dedicated TT modules. "
                    "Use tt-metal/cl-lattice with models/demos/llama3_70b_galaxy available."
                ) from exc
        else:
            create_galaxy_llama_model = None
            GalaxyLlamaGenerator = None
            GalaxyLlamaTokenizer = None
            GalaxyLlamaOptimizations = None
            GalaxySamplingParams = None

        self.torch = torch
        self.ttnn = ttnn
        if self.tt_implementation == "llama3_70b_galaxy":
            if self.debug_mesh_mappers or self.row_submesh_mapper_workaround or self.rmsnorm_l1_workaround or self.batched_prefill_kv_cache_workaround:
                LOGGER.warning("Ignoring generic tt_transformers patches for llama3_70b_galaxy implementation")
        else:
            if self.debug_mesh_mappers or self.row_submesh_mapper_workaround:
                self._install_mesh_mapper_patch(ttnn)
            if self.rmsnorm_l1_workaround:
                self._install_rmsnorm_l1_patch(ttnn, RMSNorm)
            if self.batched_prefill_kv_cache_workaround:
                self._install_batched_prefill_kv_cache_patch(ttnn, Attention)
        self.preprocess_inputs_prefill = preprocess_inputs_prefill
        self.sample_host = sample_host
        LOGGER.info("Imported TT Python modules")
        fabric_value = self._resolve_fabric_config(ttnn)
        if fabric_value is not None:
            ttnn.set_fabric_config(fabric_value)
            self._fabric_enabled = True

        open_kwargs: Dict[str, Any] = {
            "mesh_shape": ttnn.MeshShape(*self.mesh_shape),
            "num_command_queues": self.num_command_queues,
        }
        if self.trace_region_size is not None:
            open_kwargs["trace_region_size"] = int(self.trace_region_size)
        if self.use_physical_device_ids and self.physical_device_ids is not None:
            open_kwargs["physical_device_ids"] = self.physical_device_ids

        LOGGER.info("Opening TT mesh device with %s", open_kwargs)

        self.mesh_device = ttnn.open_mesh_device(**open_kwargs)
        LOGGER.info("Opened TT mesh with %d devices", self.mesh_device.get_num_devices())

        if hasattr(self.mesh_device, "enable_program_cache"):
            self.mesh_device.enable_program_cache()

        if self.tt_implementation == "llama3_70b_galaxy":
            self._load_llama3_70b_galaxy(
                torch,
                ttnn,
                create_galaxy_llama_model,
                GalaxyLlamaGenerator,
                GalaxyLlamaTokenizer,
                GalaxyLlamaOptimizations,
                GalaxySamplingParams,
            )
            return

        num_devices = self.mesh_device.get_num_devices()
        global_batch_size = self.batch_size_per_dp * self.data_parallel
        optimizations = lambda model_args: DecodersPrecision.performance(
            model_args.n_layers, model_args.model_name
        )

        LOGGER.info("Preparing generator args and loading model weights")
        (
            self.model_args,
            self.model,
            self.page_table,
            self.tt_kv_cache,
            self.tokenizer,
            self.processor,
            self.local_data_parallel,
            self.local_submesh_indices,
        ) = prepare_generator_args(
            num_devices=num_devices,
            data_parallel=self.data_parallel,
            mesh_device=self.mesh_device,
            instruct=self.instruct,
            global_batch_size=global_batch_size,
            optimizations=optimizations,
            max_seq_len=self.max_seq_len,
            page_params=self.page_params,
            paged_attention=self.paged_attention,
            num_layers=self.num_layers,
            use_prefetcher=self.use_prefetcher,
            use_hf_rope=self.use_hf_rope,
        )

        self.batch_size = self.batch_size_per_dp * self.local_data_parallel
        self.tensor_parallel_size = max(1, num_devices // max(1, int(self.local_data_parallel)))
        if self.disable_batched_prefill:
            for model_args in self.model_args:
                setattr(model_args, "disable_batched_prefill", True)
            LOGGER.warning("Disabled TT batched prefill via MLPerf adapter config")
        for index, model_args in enumerate(self.model_args):
            LOGGER.info(
                "Prepared TT model args[%d] device_name=%s cluster_shape=%s num_devices=%s",
                index,
                getattr(model_args, "device_name", None),
                getattr(model_args, "cluster_shape", None),
                getattr(model_args, "num_devices", None),
            )
        LOGGER.info("Prepared TT model local_data_parallel=%s tensor_parallel_size=%d effective_batch_size=%d", self.local_data_parallel, self.tensor_parallel_size, self.batch_size)
        self.generator = Generator(
            self.model,
            self.model_args,
            self.mesh_device,
            processor=self.processor,
            tokenizer=self.tokenizer,
        )
        self._loaded = True
        LOGGER.info("TT backend ready")


    def _load_llama3_70b_galaxy(
        self,
        torch,
        ttnn,
        create_galaxy_llama_model,
        galaxy_generator_cls,
        galaxy_tokenizer_cls,
        galaxy_optimizations_cls,
        galaxy_sampling_params_cls,
    ) -> None:
        if self.mesh_device_name != "TG" or tuple(self.mesh_shape) != (8, 4):
            raise ValueError("llama3_70b_galaxy implementation requires TG mesh-shape 8,4")
        if self.data_parallel != 1:
            raise ValueError("llama3_70b_galaxy implementation expects data_parallel=1 and TP=32")
        if self.batch_size_per_dp != 32:
            raise ValueError("llama3_70b_galaxy implementation expects batch-size=32")

        LOGGER.info("Loading Galaxy Llama 70B dedicated implementation")
        galaxy_page_params = {
            "page_block_size": self.page_params["page_block_size"],
            "page_max_num_blocks": self.page_params.get(
                "page_max_num_blocks", self.page_params.get("page_max_num_blocks_per_dp")
            ),
        }
        original_core_coord = None
        original_core_range = None
        original_core_range_set = None
        try:
            worker_grid = self.mesh_device.compute_with_storage_grid_size()
            max_worker_x = int(worker_grid.x) - 1
            max_worker_y = int(worker_grid.y) - 1
        except Exception:
            max_worker_x = None
            max_worker_y = None
        if max_worker_x is not None and max_worker_y is not None and max_worker_y < 9:
            original_core_coord = ttnn.CoreCoord
            original_core_range = ttnn.CoreRange
            original_core_range_set = ttnn.CoreRangeSet
            original_num_cores_to_corerangeset = ttnn.num_cores_to_corerangeset_in_subcoregrids

            def coord_xy(coord):
                return int(coord.x), int(coord.y)

            def range_xy(core_range):
                for start_name, end_name in (("start_coord", "end_coord"), ("start", "end")):
                    if hasattr(core_range, start_name) and hasattr(core_range, end_name):
                        x0, y0 = coord_xy(getattr(core_range, start_name))
                        x1, y1 = coord_xy(getattr(core_range, end_name))
                        return x0, y0, x1, y1
                return None

            def clipped_core_range_set(ranges):
                clipped_ranges = []
                seen = set()
                for core_range in list(ranges):
                    coords = range_xy(core_range)
                    if coords is None:
                        return original_core_range_set(ranges)
                    x0, y0, x1, y1 = coords
                    x0, x1 = sorted((x0, x1))
                    y0, y1 = sorted((y0, y1))
                    if x0 > max_worker_x or y0 > max_worker_y:
                        continue
                    clipped = (x0, y0, min(x1, max_worker_x), min(y1, max_worker_y))
                    if clipped in seen:
                        continue
                    seen.add(clipped)
                    cx0, cy0, cx1, cy1 = clipped
                    if (cx0, cy0, cx1, cy1) != (x0, y0, x1, y1):
                        LOGGER.warning(
                            "Using Galaxy Llama harvested core-range crop: CoreRange([%d,%d]-[%d,%d]) -> CoreRange([%d,%d]-[%d,%d])",
                            x0,
                            y0,
                            x1,
                            y1,
                            cx0,
                            cy0,
                            cx1,
                            cy1,
                        )
                    clipped_ranges.append(
                        original_core_range(original_core_coord(cx0, cy0), original_core_coord(cx1, cy1))
                    )
                if not clipped_ranges:
                    raise ValueError("Galaxy harvested core-range crop produced an empty CoreRangeSet")
                return original_core_range_set(clipped_ranges)

            class CoreRangeSetProxyMeta(type):
                def __call__(cls, *args, **kwargs):
                    if len(args) == 1 and not kwargs:
                        return clipped_core_range_set(args[0])
                    return original_core_range_set(*args, **kwargs)

                def __instancecheck__(cls, instance):
                    return isinstance(instance, original_core_range_set)

            class CoreRangeSetProxy(metaclass=CoreRangeSetProxyMeta):
                pass

            def harvested_num_cores_to_corerangeset(start_core, target_num_cores, sub_core_grids, *args, **kwargs):
                try:
                    available_cores = int(sub_core_grids.num_cores())
                except Exception:
                    available_cores = target_num_cores
                capped_target = min(int(target_num_cores), available_cores)
                if capped_target != int(target_num_cores):
                    LOGGER.warning(
                        "Using Galaxy Llama harvested sub-core cap: requested %d cores -> %d available cores",
                        int(target_num_cores),
                        capped_target,
                    )
                return original_num_cores_to_corerangeset(start_core, capped_target, sub_core_grids, *args, **kwargs)

            ttnn.CoreRangeSet = CoreRangeSetProxy
            ttnn.num_cores_to_corerangeset_in_subcoregrids = harvested_num_cores_to_corerangeset
            LOGGER.warning(
                "Using Galaxy Llama harvested-grid workaround: cropping core ranges to worker grid x<=%d y<=%d",
                max_worker_x,
                max_worker_y,
            )
        try:
            model_args, model, page_table, tt_kv_cache = create_galaxy_llama_model(
                self.mesh_device,
                instruct=self.instruct,
                max_batch_size=self.batch_size_per_dp,
                optimizations=galaxy_optimizations_cls.performance,
                max_seq_len=self.max_seq_len,
                num_layers=self.num_layers or 80,
                dummy_weights=not self.instruct,
                page_params=galaxy_page_params,
                dtype=ttnn.bfloat8_b,
                use_paged_kv_cache=self.paged_attention,
                prefill_profile=False,
            )
        except Exception:
            if original_core_coord is not None:
                ttnn.CoreCoord = original_core_coord
                ttnn.CoreRange = original_core_range
                ttnn.CoreRangeSet = original_core_range_set
                ttnn.num_cores_to_corerangeset_in_subcoregrids = original_num_cores_to_corerangeset
            raise
        if original_core_coord is not None:
            self._original_core_coord = original_core_coord
            self._original_core_range = original_core_range
            self._original_core_range_set = original_core_range_set
            self._original_num_cores_to_corerangeset_in_subcoregrids = original_num_cores_to_corerangeset
        model_args.tokenizer = galaxy_tokenizer_cls(model_args.tokenizer_path)
        if max_worker_x is not None and max_worker_y is not None and max_worker_y < 9:
            self._patch_galaxy_harvested_prefill_configs(model_args, ttnn, max_worker_x, max_worker_y)

        self.galaxy_model_args = model_args
        self.model_args = [model_args]
        self.model = model
        self.page_table = page_table
        self.tt_kv_cache = tt_kv_cache
        self.tokenizer = model_args.tokenizer
        self.processor = None
        self.local_data_parallel = 1
        self.local_submesh_indices = None
        self.batch_size = self.batch_size_per_dp
        self.tensor_parallel_size = self.mesh_device.get_num_devices()
        self.galaxy_sampling_params = galaxy_sampling_params_cls(
            temperature=self.sampling_params["temperature"],
            top_k=self.sampling_params["top_k"],
            top_p=self.sampling_params["top_p"],
            seed=0,
        )
        self.generator = galaxy_generator_cls(model, model_args, self.mesh_device, tokenizer=self.tokenizer)
        if self.skip_galaxy_prefill_warmup:
            self._disable_galaxy_decode_prefetcher_for_diagnostic()
        self._loaded = True
        LOGGER.info(
            "Galaxy Llama 70B backend ready tensor_parallel_size=%d batch_size=%d page_params=%s",
            self.tensor_parallel_size,
            self.batch_size,
            self.page_params,
        )

    def _patch_galaxy_harvested_prefill_configs(self, model_args, ttnn, max_worker_x: int, max_worker_y: int) -> None:
        max_grid_y = max_worker_y + 1
        original_matmul_1d_config = model_args.matmul_1d_config

        def clamp_grid(grid):
            if grid is None:
                return grid
            grid_x = int(getattr(grid, "x", 0))
            grid_y = int(getattr(grid, "y", 0))
            if grid_y <= max_grid_y:
                return grid
            LOGGER.warning(
                "Using Galaxy Llama harvested prefill matmul grid workaround: CoreGrid(x=%d, y=%d) -> CoreGrid(x=%d, y=%d)",
                grid_x,
                grid_y,
                grid_x,
                max_grid_y,
            )
            return ttnn.CoreGrid(x=grid_x, y=max_grid_y)

        def harvested_matmul_1d_config(*args, **kwargs):
            if "grid" in kwargs:
                kwargs = dict(kwargs)
                kwargs["grid"] = clamp_grid(kwargs["grid"])
                return original_matmul_1d_config(*args, **kwargs)
            if len(args) >= 4:
                args = list(args)
                args[3] = clamp_grid(args[3])
                return original_matmul_1d_config(*args, **kwargs)
            return original_matmul_1d_config(*args, **kwargs)

        model_args.matmul_1d_config = harvested_matmul_1d_config
        sdpa_grid = (min(7, max_worker_x + 1), min(10, max_grid_y))

        def sdpa_progcfg(seqlen, chunk_start_idx=0):
            return ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=sdpa_grid,
                exp_approx_mode=False,
                q_chunk_size=256
                if seqlen >= 2048 and chunk_start_idx == 0
                else 64
                if seqlen < 2048 and chunk_start_idx == 0
                else min(256, chunk_start_idx & -chunk_start_idx)
                if seqlen >= 2048
                else min(64, chunk_start_idx & -chunk_start_idx),
                k_chunk_size=512
                if seqlen >= 2048 and chunk_start_idx == 0
                else 64
                if seqlen < 2048 and chunk_start_idx == 0
                else min(512, (seqlen + chunk_start_idx) & -(seqlen + chunk_start_idx))
                if seqlen >= 2048
                else min(64, (seqlen + chunk_start_idx) & -(seqlen + chunk_start_idx)),
            )

        def sdpa_flexible_chunk_progcfg(seqlen, page_size):
            return ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=sdpa_grid,
                exp_approx_mode=False,
                q_chunk_size=128,
                k_chunk_size=128,
            )

        model_args.model_config["SDPA_PROGCFG"] = sdpa_progcfg
        model_args.model_config["SDPA_PROGCFG_FLEXIBLE_CHUNK"] = sdpa_flexible_chunk_progcfg
        LOGGER.warning("Using Galaxy Llama harvested SDPA grid workaround: compute_with_storage_grid_size=%s", sdpa_grid)
        direct_prefill_grid = (7, max_grid_y)

        def xqkv_prefill_progcfg(seq_len):
            if seq_len == 128:
                return model_args.matmul_1d_config(
                    seq_len, 2048, 1280, grid=ttnn.CoreGrid(x=4, y=10), overwrite_per_core_k=8
                )
            return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=direct_prefill_grid,
                in0_block_w=8,
                out_subblock_h=1,
                out_subblock_w=2,
                per_core_M=max(1, 8 if seq_len >= 2048 else seq_len // 32 // 8),
                per_core_N=math.ceil(1280 / 32 / 7),
                transpose_mcast=False,
                fused_activation=None,
                fuse_batch=seq_len <= 2048,
            )

        def prefill_mlp_w1_w3_progcfg(seq_len, use_interleaved):
            if seq_len == 128:
                return model_args.matmul_1d_config(
                    128, 2048, 3584, grid=ttnn.CoreGrid(x=7, y=4), overwrite_per_core_k=4
                )
            if not use_interleaved:
                return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=direct_prefill_grid,
                    in0_block_w=8,
                    out_subblock_h=1,
                    out_subblock_w=4,
                    per_core_M=max(1, 8 if seq_len >= 2048 else seq_len // 32 // 8),
                    per_core_N=math.ceil(28672 / 8 / 32 / 7),
                    transpose_mcast=False,
                    fused_activation=None,
                    fuse_batch=seq_len <= 2048,
                )
            per_core_M = 20 * seq_len // 4096 if seq_len % 4096 == 0 else 10 * seq_len // 2048
            return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=(7, 7),
                in0_block_w=4,
                out_subblock_h=1,
                out_subblock_w=8,
                out_block_h=10,
                out_block_w=16,
                per_core_M=per_core_M,
                per_core_N=16,
                transpose_mcast=False,
                fused_activation=None,
                fuse_batch=False,
            )

        original_mlp_w2_progcfg = model_args.model_config["PREFILL_MLP_W2_PRG_CONFIG"]

        def prefill_mlp_w2_progcfg(seq_len):
            if seq_len == 128:
                return model_args.matmul_1d_config(
                    128, 3584, 2048, grid=ttnn.CoreGrid(x=7, y=10), overwrite_per_core_k=2
                )
            if seq_len < 4096:
                return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=direct_prefill_grid,
                    in0_block_w=8,
                    out_subblock_h=1,
                    out_subblock_w=2,
                    per_core_M=max(1, 8 if seq_len >= 2048 else seq_len // 32 // 8),
                    per_core_N=math.ceil(2048 / 32 / 7),
                    transpose_mcast=False,
                    fused_activation=None,
                    fuse_batch=seq_len <= 2048,
                )
            return original_mlp_w2_progcfg(seq_len)

        def wo_prefill_progcfg(seq_len):
            if seq_len == 128:
                return model_args.matmul_1d_config(
                    seq_len, 1024, 2048, grid=ttnn.CoreGrid(x=7, y=10), overwrite_per_core_k=8
                )
            return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=direct_prefill_grid,
                in0_block_w=8,
                out_subblock_h=1,
                out_subblock_w=2,
                per_core_M=max(1, 4 if seq_len >= 1024 else seq_len // 32 // 8),
                per_core_N=math.ceil(2048 / 32 / 7),
                transpose_mcast=False,
                fused_activation=None,
                fuse_batch=seq_len <= 1024,
            )

        model_args.model_config["XQKV_PREFILL_PROGCFG"] = xqkv_prefill_progcfg
        model_args.model_config["PREFILL_MLP_W1_W3_PRG_CONFIG"] = prefill_mlp_w1_w3_progcfg
        model_args.model_config["PREFILL_MLP_W2_PRG_CONFIG"] = prefill_mlp_w2_progcfg
        model_args.model_config["WO_PREFILL_PROGCFG"] = wo_prefill_progcfg
        LOGGER.warning("Using Galaxy Llama harvested direct prefill matmul grid workaround: compute_with_storage_grid_size=%s", direct_prefill_grid)

    def _disable_galaxy_decode_prefetcher_for_diagnostic(self) -> None:
        LOGGER.warning("Disabling Galaxy Llama decode prefetcher for diagnostic harvested-grid run")
        try:
            self.galaxy_model_args.use_prefetcher = False
            self.galaxy_model_args.model_config["USE_PREFETCHER"] = False
        except Exception:
            pass
        try:
            self.model.enable_prefetcher_performance_mode = False
            self.model.model_config["USE_PREFETCHER"] = False
        except Exception:
            pass
        for layer in getattr(self.model, "layers", []):
            for module in (layer, getattr(layer, "attention", None), getattr(layer, "feed_forward", None)):
                model_config = getattr(module, "model_config", None)
                if isinstance(model_config, dict):
                    model_config["USE_PREFETCHER"] = False

    def _install_galaxy_dram_prefetcher_bypass(self) -> None:
        if self._galaxy_dram_prefetcher_bypass_installed:
            return
        original_dram_prefetcher = self.ttnn.dram_prefetcher
        original_deallocate = self.ttnn.deallocate
        sentinel = object()

        def patched_dram_prefetcher(*args, **kwargs):
            LOGGER.warning("Bypassing Galaxy Llama decode dram_prefetcher for diagnostic harvested-grid run")
            return sentinel

        def patched_deallocate(tensor, *args, **kwargs):
            if tensor is sentinel:
                return None
            return original_deallocate(tensor, *args, **kwargs)

        self.ttnn.dram_prefetcher = patched_dram_prefetcher
        self.ttnn.deallocate = patched_deallocate
        self._original_dram_prefetcher = original_dram_prefetcher
        self._original_deallocate = original_deallocate
        self._galaxy_dram_prefetcher_bypass_installed = True

    def _install_mesh_mapper_patch(self, ttnn) -> None:
        if getattr(ttnn, "_tt_llm_mesh_mapper_patch_installed", False):
            return

        original_shard_tensor_2d_mesh = ttnn.ShardTensor2dMesh
        original_as_tensor = ttnn.as_tensor

        def patched_shard_tensor_2d_mesh(*args, **kwargs):
            mesh_device = kwargs.get("mesh_device") or (args[0] if args else None)
            dims = kwargs.get("dims", args[1] if len(args) > 1 else None)
            mesh_shape = kwargs.get("mesh_shape")
            device_shape = None
            num_devices = None
            if mesh_device is not None:
                try:
                    device_shape = list(mesh_device.shape)
                except Exception:
                    device_shape = getattr(mesh_device, "shape", None)
                try:
                    num_devices = mesh_device.get_num_devices()
                except Exception:
                    num_devices = None

            caller = traceback.extract_stack(limit=8)[-2]
            mesh_shape_list = None
            if mesh_shape is not None:
                try:
                    mesh_shape_list = list(mesh_shape)
                except TypeError:
                    mesh_shape_list = mesh_shape

            if self.debug_mesh_mappers:
                LOGGER.warning(
                    "TT ShardTensor2dMesh mapper dims=%s mesh_shape=%s device_shape=%s num_devices=%s caller=%s:%d:%s",
                    dims,
                    mesh_shape,
                    device_shape,
                    num_devices,
                    caller.filename,
                    caller.lineno,
                    caller.name,
                )

            if (
                self.row_submesh_mapper_workaround
                and isinstance(device_shape, list)
                and isinstance(mesh_shape_list, list)
                and len(device_shape) == 2
                and len(mesh_shape_list) == 2
                and device_shape[0] == 1
                and mesh_shape_list[0] == 1
                and isinstance(dims, tuple)
                and len(dims) == 2
                and (dims[0] is None) != (dims[1] is None)
            ):
                if dims[0] is None and isinstance(dims[1], int):
                    shard_dim = dims[1]
                    LOGGER.warning(
                        "Using row-submesh 1D mapper workaround: ShardTensor2dMesh dims=%s mesh_shape=%s "
                        "device_shape=%s -> MeshMapperConfig PlacementShard(%s) caller=%s:%d:%s",
                        dims,
                        mesh_shape,
                        device_shape,
                        shard_dim,
                        caller.filename,
                        caller.lineno,
                        caller.name,
                    )
                    return ttnn.create_mesh_mapper(
                        mesh_device,
                        ttnn.MeshMapperConfig(
                            placements=[ttnn.PlacementShard(shard_dim)],
                            mesh_shape_override=ttnn.MeshShape([num_devices]),
                        ),
                    )
            return original_shard_tensor_2d_mesh(*args, **kwargs)


        def patched_as_tensor(*args, **kwargs):
            if self.row_submesh_mapper_workaround:
                cache_file_name = kwargs.get("cache_file_name")
                if cache_file_name is not None:
                    caller = None
                    disable_reason = None
                    for frame in reversed(traceback.extract_stack(limit=16)):
                        if frame.filename.endswith("embedding.py"):
                            caller = frame
                            disable_reason = "embedding"
                            break
                        if frame.filename.endswith("rmsnorm.py") and "distributed" in str(cache_file_name):
                            caller = frame
                            disable_reason = "rmsnorm distributed"
                            break
                    if caller is not None:
                        patched_kwargs = dict(kwargs)
                        patched_kwargs.pop("cache_file_name")
                        LOGGER.warning(
                            "Disabling %s tensor cache for row-submesh workaround cache_file_name=%s caller=%s:%d:%s",
                            disable_reason,
                            cache_file_name,
                            caller.filename,
                            caller.lineno,
                            caller.name,
                        )
                        return original_as_tensor(*args, **patched_kwargs)
            return original_as_tensor(*args, **kwargs)

        ttnn.ShardTensor2dMesh = patched_shard_tensor_2d_mesh
        ttnn.as_tensor = patched_as_tensor
        ttnn._tt_llm_mesh_mapper_patch_installed = True
        LOGGER.warning(
            "Installed TT ShardTensor2dMesh patch debug=%s row_submesh_workaround=%s",
            self.debug_mesh_mappers,
            self.row_submesh_mapper_workaround,
        )

    def _install_batched_prefill_kv_cache_patch(self, ttnn, attention_cls) -> None:
        if getattr(attention_cls, "_tt_llm_batched_prefill_kv_cache_patch_installed", False):
            return

        original_prepare = attention_cls.prefill_prepare_tensor_for_kv_cache

        def patched_prepare(instance, key_or_value_layer, user_id):
            if isinstance(user_id, (list, tuple)):
                LOGGER.warning(
                    "Using TG batched prefill KV-cache workaround for %d user slots; keeping full tensor mesh",
                    len(user_id),
                )
                return ttnn.clone(key_or_value_layer)
            return original_prepare(instance, key_or_value_layer, user_id)

        attention_cls.prefill_prepare_tensor_for_kv_cache = patched_prepare
        attention_cls._tt_llm_batched_prefill_kv_cache_patch_installed = True
        LOGGER.warning("Installed TT TG batched prefill KV-cache workaround patch")

    def _install_rmsnorm_l1_patch(self, ttnn, rmsnorm_cls) -> None:
        if getattr(rmsnorm_cls, "_tt_llm_rmsnorm_l1_patch_installed", False):
            return

        original_init = rmsnorm_cls.__init__
        original_distributed_rmsnorm = rmsnorm_cls._distributed_rmsnorm

        def patched_init(instance, *args, **kwargs):
            device = kwargs.get("device") or (args[0] if len(args) > 0 else None)
            dim = kwargs.get("dim") or (args[1] if len(args) > 1 else None)
            device_shape = None
            num_devices = None
            if device is not None:
                try:
                    device_shape = list(device.shape)
                except Exception:
                    device_shape = None
                try:
                    num_devices = device.get_num_devices()
                except Exception:
                    num_devices = None

            if (
                device_shape == [1, 8]
                and num_devices == 8
                and isinstance(dim, int)
                and dim >= 8192
                and kwargs.get("fp32_dest_acc_en", True)
            ):
                patched_kwargs = dict(kwargs)
                patched_kwargs["fp32_dest_acc_en"] = False
                LOGGER.warning(
                    "Using RMSNorm L1 workaround: fp32_dest_acc_en=False packer_l1_acc=False "
                    "for 1x8 row submesh shape=%s dim=%s",
                    device_shape,
                    dim,
                )
                result = original_init(instance, *args, **patched_kwargs)
                instance.compute_kernel_config_hifi2 = ttnn.WormholeComputeKernelConfig(
                    math_fidelity=ttnn.MathFidelity.HiFi2,
                    math_approx_mode=False,
                    fp32_dest_acc_en=False,
                    packer_l1_acc=False,
                )
                return result
            return original_init(instance, *args, **kwargs)

        def patched_distributed_rmsnorm(instance, inp, *args, **kwargs):
            if not getattr(instance, "_tt_llm_logged_distributed_rmsnorm_input", False):
                try:
                    input_shape = list(inp.shape)
                except Exception:
                    input_shape = getattr(inp, "shape", None)
                try:
                    input_layout = inp.layout()
                except Exception:
                    input_layout = None
                try:
                    input_memcfg = inp.memory_config()
                except Exception:
                    input_memcfg = None
                LOGGER.warning(
                    "RMSNorm distributed input shape=%s layout=%s memory_config=%s",
                    input_shape,
                    input_layout,
                    input_memcfg,
                )
                instance._tt_llm_logged_distributed_rmsnorm_input = True
            return original_distributed_rmsnorm(instance, inp, *args, **kwargs)
        rmsnorm_cls.__init__ = patched_init
        rmsnorm_cls._distributed_rmsnorm = patched_distributed_rmsnorm
        rmsnorm_cls._tt_llm_rmsnorm_l1_patch_installed = True
        LOGGER.warning("Installed TT RMSNorm L1 workaround patch")

    def _candidate_model_paths(self) -> List[Path]:
        model_path = Path(self.model_path).expanduser()
        candidates: List[Path] = []
        if model_path.is_absolute() or model_path.exists():
            candidates.append(model_path)

        roots: List[Path] = []
        if self.model_root is not None:
            roots.append(self.model_root)
        for env_name in ("MODEL_ROOT", "MODELSCOPE_MODEL_ROOT", "MODELSCOPE_CACHE", "HF_HOME"):
            value = os.environ.get(env_name)
            if value:
                roots.append(Path(value).expanduser())

        parts = [part for part in self.model_path.replace("\\", "/").split("/") if part]
        tail = parts[-1] if parts else self.model_path
        aliases = [self.model_path, self._modelscope_alias(self.model_path)]
        if parts:
            aliases.extend([
                str(Path(*parts)),
                str(Path(*(self._modelscope_alias(part) for part in parts))),
                tail,
                self._modelscope_alias(tail),
                self.model_path.replace("/", "--"),
                self._modelscope_alias(self.model_path).replace("/", "--"),
                self.model_path.replace("/", "_"),
            ])
            if len(parts) >= 2:
                owner, name = parts[0], parts[-1]
                aliases.extend([
                    str(Path(owner.lower(), name)),
                    str(Path(owner.upper(), name)),
                    str(Path(owner.capitalize(), name)),
                    str(Path(owner, self._modelscope_alias(name))),
                ])

        seen = set()
        unique: List[Path] = []
        for root in roots:
            for alias in aliases:
                path = root / alias
                key = str(path)
                if key not in seen:
                    seen.add(key)
                    unique.append(path)
        for path in candidates:
            key = str(path)
            if key not in seen:
                seen.add(key)
                unique.insert(0, path)
        return unique

    def _resolve_model_path(self) -> str:
        raw = Path(self.model_path).expanduser()
        if raw.exists():
            return str(raw)
        for path in self._candidate_model_paths():
            if path.exists():
                return str(path)
        if self.model_root is not None:
            searched = ", ".join(str(path) for path in self._candidate_model_paths())
            raise FileNotFoundError(
                f"Could not resolve model path {self.model_path!r} under model root {self.model_root}. "
                f"Searched: {searched}"
            )
        return self.model_path

    @staticmethod
    def _modelscope_alias(value: str) -> str:
        return value.replace(".", "___")

    @staticmethod
    def _canonical_model_name(path: Path) -> str:
        return path.name.replace("___", ".")

    def _prepare_runtime_model_path(self) -> str:
        target = Path(self.resolved_model_path).expanduser()
        if not target.exists():
            return self.resolved_model_path

        runtime_name = self.runtime_model_name or self._canonical_model_name(target)
        if self.runtime_model_name:
            overlay = self._prepare_runtime_model_overlay(target, runtime_name)
            if overlay is not None:
                return str(overlay)

        if runtime_name == target.name:
            return str(target)

        link_root = Path(os.environ.get("TT_LLM_MODEL_LINK_DIR", Path(tempfile.gettempdir()) / "tt_llm_model_links"))
        try:
            link_root.mkdir(parents=True, exist_ok=True)
            link_path = link_root / runtime_name
            if link_path.exists() or link_path.is_symlink():
                try:
                    if link_path.resolve() == target.resolve():
                        return str(link_path)
                except OSError:
                    pass
                link_path = link_root / f"{runtime_name}-{abs(hash(str(target.resolve())))}"
            link_path.symlink_to(target, target_is_directory=True)
            LOGGER.info("Using canonical model symlink: %s -> %s", link_path, target)
            return str(link_path)
        except OSError as exc:
            LOGGER.warning("Could not create canonical model symlink for %s: %s", target, exc)
            return str(target)

    def _prepare_runtime_model_overlay(self, target: Path, runtime_name: str) -> Optional[Path]:
        link_root = Path(os.environ.get("TT_LLM_MODEL_LINK_DIR", Path(tempfile.gettempdir()) / "tt_llm_model_links"))
        overlay = link_root / f"{runtime_name}-{abs(hash(str(target.resolve())))}"
        try:
            link_root.mkdir(parents=True, exist_ok=True)
            overlay.mkdir(parents=True, exist_ok=True)
            for child in target.iterdir():
                dest = overlay / child.name
                if child.name == "config.json":
                    config = json.loads(child.read_text(encoding="utf-8"))
                    config["_name_or_path"] = runtime_name
                    dest.write_text(json.dumps(config, indent=2, ensure_ascii=True), encoding="utf-8")
                    continue
                if dest.exists() or dest.is_symlink():
                    continue
                dest.symlink_to(child, target_is_directory=child.is_dir())
            LOGGER.info("Using runtime model overlay: %s -> %s as %s", overlay, target, runtime_name)
            return overlay
        except OSError as exc:
            LOGGER.warning("Could not create runtime model overlay for %s: %s", target, exc)
            return None
    def _resolve_fabric_config(self, ttnn):
        if not self.fabric_config:
            return None
        name = str(self.fabric_config).strip()
        if not name or name.lower() in {"0", "false", "none", "disabled"}:
            return None
        if not name.startswith("FABRIC_"):
            name = f"FABRIC_{name}"
        try:
            return getattr(ttnn.FabricConfig, name)
        except AttributeError as exc:
            raise ValueError(f"Unsupported fabric config: {self.fabric_config}") from exc

    def _candidate_cl_lattice_paths(self) -> List[Path]:
        candidates: List[Path] = []
        if self.cl_lattice_path is not None:
            candidates.append(self.cl_lattice_path)
        for env_name in (
            "CL_LATTICE_PATH",
            "TT_METAL_HOME",
            "TT_METAL_ROOT",
            "TT_METAL_REPO",
            "TT_METALIUM_HOME",
        ):
            value = os.environ.get(env_name)
            if value:
                candidates.append(Path(value).expanduser())

        home = Path.home()
        candidates.extend([home / "cl-lattice", home / "tt-metal", home / "tt-metalium"])

        seen = set()
        unique: List[Path] = []
        for path in candidates:
            key = str(path)
            if key in seen:
                continue
            seen.add(key)
            unique.append(path)
        return unique

    def _resolve_cl_lattice_path(self) -> Optional[Path]:
        for path in self._candidate_cl_lattice_paths():
            if path.exists():
                return path
        return None

    def generate(self, sample: PromptSample) -> GenerationResult:
        return self.generate_batch([sample])[0]

    def generate_batch(self, samples: List[PromptSample]) -> List[GenerationResult]:
        self.load()
        if self.tt_implementation == "llama3_70b_galaxy":
            return self._generate_batch_llama3_70b_galaxy(samples)
        if not samples:
            return []
        kv_cache_clear_start = time.perf_counter()
        if self._generated_once:
            self._clear_kv_cache()
        kv_cache_clear_end = time.perf_counter()
        self._generated_once = True

        torch = self.torch
        real_count = len(samples)
        batch_count = self.batch_size
        if real_count > batch_count:
            raise ValueError(f"received {real_count} samples, backend batch size is {batch_count}")
        padding_count = batch_count - real_count
        batch_utilization = real_count / batch_count if batch_count else 0.0
        padded_samples = samples + [samples[-1]] * padding_count
        input_prompts = [sample.text for sample in padded_samples]

        LOGGER.info("Generating batch real_count=%d padded_batch=%d max_new_tokens=%d", real_count, batch_count, self.max_new_tokens)
        t0 = time.perf_counter()
        (
            input_tokens_prefill_pt,
            encoded_prompts,
            decoding_pos,
            prefill_lens,
        ) = self.preprocess_inputs_prefill(
            input_prompts,
            self.tokenizer,
            self.model_args,
            self.instruct,
            self.max_new_tokens,
            max_prefill_len=self.max_seq_len,
        )

        max_encoded_prompt_len = max(len(prompt) for prompt in encoded_prompts)
        if self.max_new_tokens + max_encoded_prompt_len > self.max_seq_len:
            raise ValueError(
                f"prompt tokens ({max_encoded_prompt_len}) + max_new_tokens "
                f"({self.max_new_tokens}) exceed max_seq_len ({self.max_seq_len})"
            )

        input_tokens_prefill_pt = torch.stack(input_tokens_prefill_pt).view(batch_count, -1)

        if self.warmup_prefill:
            LOGGER.info("Starting prefill warmup")
            compile_prefill_start = time.perf_counter()
            self.generator.prefill_forward_text(
                input_tokens_prefill_pt,
                page_table=self.page_table,
                kv_cache=self.tt_kv_cache,
                prompt_lens=decoding_pos,
                sampling_params=None,
                warmup_prefill=True,
                enable_trace=self.enable_trace,
            )
            compile_prefill_end = time.perf_counter()
            LOGGER.info("Finished prefill warmup in %.3fs", compile_prefill_end - compile_prefill_start)
        else:
            LOGGER.info("Skipping explicit prefill warmup")
            compile_prefill_start = compile_prefill_end = time.perf_counter()

        LOGGER.info("Starting prefill")
        prefill_start = time.perf_counter()
        logits = self.generator.prefill_forward_text(
            input_tokens_prefill_pt,
            page_table=self.page_table,
            kv_cache=self.tt_kv_cache,
            prompt_lens=decoding_pos,
            sampling_params=None,
            warmup_prefill=False,
            enable_trace=self.enable_trace,
        )
        prefilled_token = torch.argmax(logits, dim=-1)
        prefill_end = time.perf_counter()
        LOGGER.info("Finished prefill in %.3fs", prefill_end - prefill_start)

        generated_ids: List[List[int]] = [[] for _ in range(batch_count)]
        flat_prefilled = prefilled_token.reshape(batch_count, -1)
        for user in range(batch_count):
            generated_ids[user].append(int(flat_prefilled[user, 0].item()))

        out_tok = prefilled_token
        current_pos = torch.tensor([decoding_pos[b] for b in range(batch_count)])

        decode_compile_s = 0.0
        decode_run_s = 0.0
        sampling_s = 0.0
        stop_tokens = set(getattr(self.tokenizer, "stop_tokens", []))
        eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        if eos_token_id is not None:
            stop_tokens.add(eos_token_id)
        user_done = [False] * batch_count

        LOGGER.info("Starting decode loop")
        for iteration in range(self.max_new_tokens - 1):
            decode_start = time.perf_counter()
            logits, _log_probs = self.generator.decode_forward(
                out_tok,
                current_pos,
                enable_trace=self.enable_trace,
                page_table=self.page_table,
                kv_cache=self.tt_kv_cache,
                reset_batch=(iteration == 0),
                sampling_params=None,
                prompt_tokens=input_tokens_prefill_pt,
                output_tokens=out_tok,
            )
            sampling_start = time.perf_counter()
            out_tok = self._sample_next_token(logits, torch)
            sampling_s += time.perf_counter() - sampling_start
            decode_end = time.perf_counter()
            if iteration == 0:
                decode_compile_s += decode_end - decode_start
            else:
                decode_run_s += decode_end - decode_start

            flat_out = out_tok.reshape(batch_count, -1)
            for user in range(batch_count):
                token_id = int(flat_out[user, 0].item())
                if token_id in stop_tokens:
                    user_done[user] = True
                elif not user_done[user]:
                    generated_ids[user].append(token_id)

            if iteration == 0 or (iteration + 1) % 8 == 0:
                LOGGER.info("Decode iteration %d/%d done", iteration + 1, self.max_new_tokens - 1)

            if all(user_done):
                break
            current_pos += 1

        t1 = time.perf_counter()
        LOGGER.info("Finished batch generation in %.3fs", t1 - t0)
        batch_decode_tokens = sum(max(len(ids) - 1, 0) for ids in generated_ids[:real_count])
        results: List[GenerationResult] = []
        for user, sample in enumerate(samples):
            output_ids = generated_ids[user]
            output_tokens = len(output_ids)
            decode_tokens = max(output_tokens - 1, 0)
            metrics = {
                "backend": self.name,
                "model_path": self.runtime_model_path,
                "mesh_device": self.mesh_device_name,
                "mesh_shape": list(self.mesh_shape),
                "physical_device_ids": self.physical_device_ids,
                "tt_visible_devices": os.environ.get("TT_VISIBLE_DEVICES"),
                "data_parallel": self.data_parallel,
                "local_data_parallel": self.local_data_parallel,
                "tensor_parallel_size": self.tensor_parallel_size,
                "disable_batched_prefill": self.disable_batched_prefill,
                "batched_prefill_kv_cache_workaround": self.batched_prefill_kv_cache_workaround,
                "batch_size": batch_count,
                "effective_batch_size": batch_count,
                "real_batch_size": real_count,
                "padded_batch_size": batch_count,
                "padding_count": padding_count,
                "batch_utilization": batch_utilization,
                "batch_size_per_dp": self.batch_size_per_dp,
                "input_tokens": int(prefill_lens[user]),
                "output_tokens": output_tokens,
                "batch_output_tokens": batch_decode_tokens,
                "kv_cache_clear_policy": self.kv_cache_clear_policy,
                "kv_cache_clear_ms": (kv_cache_clear_end - kv_cache_clear_start) * 1000.0,
                "sampling_mode": self.sampling_mode,
                "sampling_latency_ms": sampling_s * 1000.0,
                "compile_prefill_ms": (compile_prefill_end - compile_prefill_start) * 1000.0,
                "compile_decode_ms": decode_compile_s * 1000.0,
                "prefill_latency_ms": (prefill_end - prefill_start) * 1000.0,
                "decode_latency_ms": decode_run_s * 1000.0,
                "ttft_ms": (prefill_end - prefill_start) * 1000.0,
                "tpot_ms": (decode_run_s * 1000.0 / decode_tokens) if decode_tokens else 0.0,
                "tokens_per_sec": (decode_tokens / decode_run_s) if decode_run_s else 0.0,
                "batch_tokens_per_sec": (batch_decode_tokens / decode_run_s) if decode_run_s else 0.0,
                "e2e_latency_ms": (t1 - t0) * 1000.0,
            }
            results.append(
                GenerationResult(
                    output_ids=output_ids,
                    output_text=self.tokenizer.decode(output_ids) if self.decode_output_text else "",
                    metrics=metrics,
                )
            )
        return results

    def _generate_batch_llama3_70b_galaxy(self, samples: List[PromptSample]) -> List[GenerationResult]:
        if not samples:
            return []
        kv_cache_clear_start = time.perf_counter()
        if self._generated_once:
            self._clear_kv_cache()
        kv_cache_clear_end = time.perf_counter()
        self._generated_once = True

        torch = self.torch
        real_count = len(samples)
        batch_count = self.batch_size
        if real_count > batch_count:
            raise ValueError(f"received {real_count} samples, backend batch size is {batch_count}")
        padding_count = batch_count - real_count
        batch_utilization = real_count / batch_count if batch_count else 0.0
        padded_samples = samples + [samples[-1]] * padding_count
        input_prompts = [sample.text for sample in padded_samples]

        LOGGER.info(
            "Generating Galaxy Llama batch real_count=%d padded_batch=%d max_new_tokens=%d",
            real_count,
            batch_count,
            self.max_new_tokens,
        )
        t0 = time.perf_counter()
        (
            input_tokens_prefill_pt,
            encoded_prompts,
            decoding_pos,
            prefill_lens,
        ) = self._preprocess_llama3_70b_galaxy_inputs(input_prompts, batch_count)

        max_encoded_prompt_len = max(len(prompt) for prompt in encoded_prompts)
        if self.max_new_tokens + max_encoded_prompt_len > self.max_seq_len:
            raise ValueError(
                f"prompt tokens ({max_encoded_prompt_len}) + max_new_tokens "
                f"({self.max_new_tokens}) exceed max_seq_len ({self.max_seq_len})"
            )

        input_tokens_prefill_pt = torch.stack(input_tokens_prefill_pt).view(batch_count, -1)

        compile_prefill_start = compile_prefill_end = time.perf_counter()
        if self.skip_galaxy_prefill_warmup:
            LOGGER.warning("Skipping Galaxy Llama internal prefill warmup for diagnostic run")
            self.generator.already_warmed_up_prefill = True
        LOGGER.info("Starting Galaxy Llama prefill")
        prefill_start = time.perf_counter()
        toks = self.generator.prefill_forward_text(
            input_tokens_prefill_pt,
            page_table=self.page_table,
            kv_cache=self.tt_kv_cache,
            prompt_lens=decoding_pos,
            enable_trace=self.enable_trace,
            sampling_params=None,
        )
        if isinstance(toks, tuple):
            toks = toks[0]
        if getattr(toks, "dim", lambda: 0)() >= 2:
            prefilled_token = torch.argmax(toks, dim=-1).reshape(batch_count, -1)[:, -1].reshape(batch_count, 1).to(torch.long)
        else:
            prefilled_token = toks.view(-1, 1).to(torch.long)
        prefill_end = time.perf_counter()
        LOGGER.info("Finished Galaxy Llama prefill in %.3fs", prefill_end - prefill_start)

        generated_ids: List[List[int]] = [[] for _ in range(batch_count)]
        flat_prefilled = prefilled_token.reshape(batch_count, -1)
        for user in range(batch_count):
            generated_ids[user].append(int(flat_prefilled[user, 0].item()))

        out_tok = prefilled_token
        if out_tok.shape == torch.Size([]) or (len(out_tok.shape) > 0 and out_tok.shape[0] != 32):
            out_tok = out_tok.repeat(32, 1)
        current_pos = torch.tensor([decoding_pos[b] for b in range(batch_count)])

        try:
            self.model.switch_mode("decode")
        except Exception as exc:
            LOGGER.warning("Galaxy Llama switch_mode(decode) failed or was unnecessary: %s", exc)

        decode_compile_s = 0.0
        decode_run_s = 0.0
        sampling_s = 0.0
        stop_tokens = set(getattr(self.tokenizer, "stop_tokens", []))
        eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        if eos_token_id is not None:
            stop_tokens.add(eos_token_id)
        user_done = [False] * batch_count

        if self.skip_galaxy_prefill_warmup:
            self._install_galaxy_dram_prefetcher_bypass()

        LOGGER.info("Starting Galaxy Llama decode loop")
        for iteration in range(self.max_new_tokens - 1):
            decode_start = time.perf_counter()
            tt_out_tok, _tt_log_probs = self.generator.decode_forward(
                out_tok,
                current_pos,
                enable_trace=self.enable_trace,
                page_table=self.page_table,
                kv_cache=self.tt_kv_cache,
                read_from_device=True,
                async_read=False,
                sampling_params=None,
                reset_inputs=(iteration == 0),
                reset_batch=(iteration == 0),
                is_cur_pos_sharded=True,
                is_page_table_sharded=True,
                prompt_tokens=input_tokens_prefill_pt,
                output_tokens=prefilled_token,
            )
            sampling_start = time.perf_counter()
            decode_logits = tt_out_tok[0] if isinstance(tt_out_tok, tuple) else tt_out_tok
            if isinstance(decode_logits, tuple):
                decode_logits = decode_logits[0]
            out_tok = torch.argmax(decode_logits, dim=-1).reshape(-1).to(torch.long)
            if out_tok.shape == torch.Size([]) or (len(out_tok.shape) > 0 and out_tok.shape[0] != 32):
                out_tok = out_tok.repeat(32, 1)
            else:
                out_tok = out_tok.reshape(32, 1)
            sampling_s += time.perf_counter() - sampling_start
            decode_end = time.perf_counter()
            if iteration == 0:
                decode_compile_s += decode_end - decode_start
            else:
                decode_run_s += decode_end - decode_start

            flat_out = out_tok.reshape(batch_count, -1)
            for user in range(batch_count):
                token_id = int(flat_out[user, 0].item())
                if token_id in stop_tokens:
                    user_done[user] = True
                elif not user_done[user]:
                    generated_ids[user].append(token_id)

            if iteration == 0 or (iteration + 1) % 8 == 0:
                LOGGER.info("Galaxy Llama decode iteration %d/%d done", iteration + 1, self.max_new_tokens - 1)
            if all(user_done):
                break
            current_pos += 1

        t1 = time.perf_counter()
        LOGGER.info("Finished Galaxy Llama batch generation in %.3fs", t1 - t0)
        batch_decode_tokens = sum(max(len(ids) - 1, 0) for ids in generated_ids[:real_count])
        results: List[GenerationResult] = []
        for user, sample in enumerate(samples):
            output_ids = generated_ids[user]
            output_tokens = len(output_ids)
            decode_tokens = max(output_tokens - 1, 0)
            metrics = {
                "backend": self.name,
                "tt_implementation": self.tt_implementation,
                "model_path": self.model_path,
                "resolved_model_path": self.resolved_model_path,
                "runtime_model_path": self.runtime_model_path,
                "mesh_device": self.mesh_device_name,
                "mesh_shape": list(self.mesh_shape),
                "data_parallel": self.data_parallel,
                "local_data_parallel": self.local_data_parallel,
                "tensor_parallel_size": self.tensor_parallel_size,
                "disable_batched_prefill": self.disable_batched_prefill,
                "batched_prefill_kv_cache_workaround": self.batched_prefill_kv_cache_workaround,
                "batch_size": batch_count,
                "effective_batch_size": batch_count,
                "real_batch_size": real_count,
                "padded_batch_size": batch_count,
                "padding_count": padding_count,
                "batch_utilization": batch_utilization,
                "batch_size_per_dp": self.batch_size_per_dp,
                "input_tokens": int(prefill_lens[user]),
                "output_tokens": output_tokens,
                "batch_output_tokens": batch_decode_tokens,
                "kv_cache_clear_policy": self.kv_cache_clear_policy,
                "kv_cache_clear_ms": (kv_cache_clear_end - kv_cache_clear_start) * 1000.0,
                "sampling_mode": "galaxy-device",
                "sampling_latency_ms": sampling_s * 1000.0,
                "compile_prefill_ms": (compile_prefill_end - compile_prefill_start) * 1000.0,
                "compile_decode_ms": decode_compile_s * 1000.0,
                "prefill_latency_ms": (prefill_end - prefill_start) * 1000.0,
                "decode_latency_ms": decode_run_s * 1000.0,
                "ttft_ms": (prefill_end - prefill_start) * 1000.0,
                "tpot_ms": (decode_run_s * 1000.0 / decode_tokens) if decode_tokens else 0.0,
                "tokens_per_sec": (decode_tokens / decode_run_s) if decode_run_s else 0.0,
                "batch_tokens_per_sec": (batch_decode_tokens / decode_run_s) if decode_run_s else 0.0,
                "e2e_latency_ms": (t1 - t0) * 1000.0,
            }
            results.append(
                GenerationResult(
                    output_ids=output_ids,
                    output_text=self.tokenizer.decode(output_ids) if self.decode_output_text else "",
                    metrics=metrics,
                )
            )
        return results

    def _preprocess_llama3_70b_galaxy_inputs(self, input_prompts: List[str], batch_count: int):
        torch = self.torch
        max_prefill_len = self.max_seq_len - self.max_new_tokens
        if max_prefill_len <= 0:
            raise ValueError(
                f"max_seq_len ({self.max_seq_len}) must be greater than max_new_tokens ({self.max_new_tokens})"
            )

        encoded_prompts = [self._encode_llama3_70b_galaxy_prompt(prompt) for prompt in input_prompts]
        LOGGER.info("Encoded Galaxy Llama prompt lengths:%s", ", ".join(str(len(prompt)) for prompt in encoded_prompts))

        prompt_lens = [len(prompt) for prompt in encoded_prompts]
        min_prompt_len = min(prompt_lens)
        max_prompt_len = max(prompt_lens)
        if min_prompt_len <= 0:
            raise ValueError("Minimum prompt length must be greater than 0")
        if min_prompt_len > max_prefill_len:
            LOGGER.info("Left-clipping Galaxy Llama prompts to %d", max_prefill_len)
            encoded_prompts = [prompt[-max_prefill_len:] for prompt in encoded_prompts]
            prompt_lens = [len(prompt) for prompt in encoded_prompts]
            max_prompt_len = max(prompt_lens)

        for model_args in self.model_args:
            if max_prompt_len > model_args.max_seq_len:
                raise ValueError(f"Max prompt length {max_prompt_len} exceeds model max seq len {model_args.max_seq_len}")

        input_tokens_prefill = []
        decoding_pos = []
        prefill_lens = []
        for encoded in encoded_prompts:
            input_tokens_prefill_i = torch.full((1, max_prompt_len), 0, dtype=torch.int32)
            input_tokens_prefill_i[0, : len(encoded)] = torch.tensor(encoded, dtype=torch.int32)
            input_tokens_prefill.append(input_tokens_prefill_i)
            decoding_pos.append(len(encoded))
            prefill_lens.append(max_prompt_len)

        if len(input_tokens_prefill) != batch_count:
            raise ValueError(f"expected {batch_count} prefill inputs, got {len(input_tokens_prefill)}")

        return input_tokens_prefill, encoded_prompts, decoding_pos, prefill_lens

    def _encode_llama3_70b_galaxy_prompt(self, prompt: str) -> List[int]:
        tokenizer = self.tokenizer
        if hasattr(tokenizer, "apply_chat_template"):
            encoded = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                tokenize=True,
            )
            if hasattr(encoded, "keys") and "input_ids" in encoded:
                encoded = encoded["input_ids"]
            if encoded and isinstance(encoded[0], list):
                encoded = encoded[0]
            return [int(token) for token in encoded]

        if not hasattr(tokenizer, "encode"):
            raise AttributeError("Galaxy Llama tokenizer does not expose encode()")

        try:
            encoded = tokenizer.encode(prompt, bos=True, eos=False)
        except TypeError:
            try:
                encoded = tokenizer.encode(prompt, True, False)
            except TypeError:
                encoded = tokenizer.encode(prompt)
        return [int(token) for token in encoded]

    def _sample_next_token(self, logits, torch):
        temperature = float(self.sampling_params["temperature"])
        if self.sampling_mode in {"greedy", "auto"} and temperature <= 0.0:
            out_tok = torch.argmax(logits, dim=-1)
            if out_tok.dim() == 1:
                out_tok = out_tok.unsqueeze(0)
            return out_tok

        _probs, out_tok = self.sample_host(
            logits,
            temperature=temperature,
            top_p=self.sampling_params["top_p"],
            on_host=True,
        )
        return out_tok

    def _clear_kv_cache(self) -> None:
        if self.kv_cache_clear_policy == "none":
            return
        if self.kv_cache_clear_policy == "page-table-only":
            self.generator.prev_page_table = None
            return

        for model in self.model:
            for layer in model.layers:
                k_cache, v_cache = layer.attention.layer_past
                self.ttnn.mul(k_cache, 0, output_tensor=k_cache)
                self.ttnn.mul(v_cache, 0, output_tensor=v_cache)
        self.generator.prev_page_table = None

    def close(self) -> None:
        if not self._loaded:
            return
        try:
            if self.tt_implementation == "llama3_70b_galaxy":
                class _ClosedTTCCL:
                    def close(self):
                        return None

                try:
                    if getattr(self.model, "tt_ccl", None) is not None:
                        self.model.tt_ccl.close()
                        self.model.tt_ccl = _ClosedTTCCL()
                except Exception as exc:
                    LOGGER.warning("Ignoring Galaxy Llama CCL close failure: %s", exc)
                    try:
                        self.model.tt_ccl = _ClosedTTCCL()
                    except Exception:
                        pass
            self.ttnn.close_mesh_device(self.mesh_device)
            if self._fabric_enabled:
                self.ttnn.set_fabric_config(self.ttnn.FabricConfig.DISABLED)
        finally:
            if self._galaxy_dram_prefetcher_bypass_installed:
                self.ttnn.dram_prefetcher = self._original_dram_prefetcher
                self.ttnn.deallocate = self._original_deallocate
                self._galaxy_dram_prefetcher_bypass_installed = False
            if self._original_core_coord is not None:
                self.ttnn.CoreCoord = self._original_core_coord
                self.ttnn.CoreRange = self._original_core_range
                self.ttnn.CoreRangeSet = self._original_core_range_set
                self._original_core_coord = None
                self._original_core_range = None
                self._original_core_range_set = None
                self.ttnn.num_cores_to_corerangeset_in_subcoregrids = self._original_num_cores_to_corerangeset_in_subcoregrids
                self._original_num_cores_to_corerangeset_in_subcoregrids = None
            self._loaded = False
            self._fabric_enabled = False
