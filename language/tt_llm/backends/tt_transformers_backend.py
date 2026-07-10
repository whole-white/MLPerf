from __future__ import annotations

import json
import logging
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
        self._loaded = False
        self._generated_once = False
        self._fabric_enabled = False

    def load(self) -> None:
        if self._loaded:
            return

        LOGGER.info("Loading TT backend model=%s resolved_model=%s runtime_model=%s mesh=%s shape=%s physical_device_ids=%s batch_per_dp=%d data_parallel=%d", self.model_path, self.resolved_model_path, self.runtime_model_path, self.mesh_device_name, self.mesh_shape, self.physical_device_ids, self.batch_size_per_dp, self.data_parallel)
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
        except ModuleNotFoundError as exc:
            searched = ", ".join(str(path) for path in self._candidate_cl_lattice_paths())
            raise ModuleNotFoundError(
                "Could not import Tenstorrent tt_transformers modules. "
                "Run from an environment where tt-metal/cl-lattice is installed, "
                "or pass --cl-lattice-path /path/to/tt-metal, or set CL_LATTICE_PATH. "
                f"Searched source paths: {searched or '<none>'}. Original error: {exc}"
            ) from exc

        self.torch = torch
        self.ttnn = ttnn
        if self.debug_mesh_mappers or self.row_submesh_mapper_workaround:
            self._install_mesh_mapper_patch(ttnn)
        if self.rmsnorm_l1_workaround:
            self._install_rmsnorm_l1_patch(ttnn, RMSNorm)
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
        for index, model_args in enumerate(self.model_args):
            LOGGER.info(
                "Prepared TT model args[%d] device_name=%s cluster_shape=%s num_devices=%s",
                index,
                getattr(model_args, "device_name", None),
                getattr(model_args, "cluster_shape", None),
                getattr(model_args, "num_devices", None),
            )
        LOGGER.info("Prepared TT model local_data_parallel=%s effective_batch_size=%d", self.local_data_parallel, self.batch_size)
        self.generator = Generator(
            self.model,
            self.model_args,
            self.mesh_device,
            processor=self.processor,
            tokenizer=self.tokenizer,
        )
        self._loaded = True
        LOGGER.info("TT backend ready")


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
        if not samples:
            return []
        if self._generated_once:
            self._clear_kv_cache()
        self._generated_once = True

        torch = self.torch
        real_count = len(samples)
        batch_count = self.batch_size
        if real_count > batch_count:
            raise ValueError(f"received {real_count} samples, backend batch size is {batch_count}")
        padded_samples = samples + [samples[-1]] * (batch_count - real_count)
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
            _probs, out_tok = self.sample_host(
                logits,
                temperature=self.sampling_params["temperature"],
                top_p=self.sampling_params["top_p"],
                on_host=True,
            )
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
                "batch_size": batch_count,
                "batch_size_per_dp": self.batch_size_per_dp,
                "input_tokens": int(prefill_lens[user]),
                "output_tokens": output_tokens,
                "batch_output_tokens": batch_decode_tokens,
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
                    output_text=self.tokenizer.decode(output_ids),
                    metrics=metrics,
                )
            )
        return results

    def _clear_kv_cache(self) -> None:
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
            self.ttnn.close_mesh_device(self.mesh_device)
            if self._fabric_enabled:
                self.ttnn.set_fabric_config(self.ttnn.FabricConfig.DISABLED)
        finally:
            self._loaded = False
            self._fabric_enabled = False
