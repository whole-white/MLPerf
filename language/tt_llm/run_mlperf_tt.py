#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List

import mlperf_loadgen as lg

from backends import MockBackend, TTTransformersBackend
from export_run_json import export_run_json
from mlperf import OfflineSUT, QuerySampleLibrary
from system_info import write_system_info


LOGGER = logging.getLogger("tt-llm")


def load_json(path: str | None) -> Dict[str, Any]:
    if not path:
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("Run MLPerf LoadGen with a Tenstorrent LLM backend")
    p.add_argument("--config", type=str, help="JSON config file")
    p.add_argument("--backend", choices=["mock", "tt-transformers"], default=None)
    p.add_argument("--tt-implementation", choices=["tt-transformers", "llama3_70b_galaxy"], default=None)
    p.add_argument("--scenario", choices=["Offline"], default=None)
    p.add_argument("--mode", choices=["performance", "accuracy"], default=None)
    p.add_argument("--prompts-file", type=str, default=None)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--samples-per-query", type=int, default=None, help="Offline sample count shorthand; also sets max-samples and performance-sample-count")
    p.add_argument("--performance-sample-count", type=int, default=None)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--mlperf-conf", type=str, default=None)
    p.add_argument("--user-conf", type=str, default=None)
    p.add_argument("--model-name", type=str, default=None)
    p.add_argument("--model-path", type=str, default=None)
    p.add_argument("--model-root", type=str, default=None)
    p.add_argument("--runtime-model-name", type=str, default=None)
    p.add_argument("--cl-lattice-path", type=str, default=None)
    p.add_argument("--mesh-device", type=str, default=None)
    p.add_argument("--mesh-shape", type=str, default=None, help="Comma form, e.g. 1,2")
    p.add_argument("--physical-device-ids", type=str, default=None, help="Comma form, e.g. 0,1")
    p.add_argument("--use-physical-device-ids", action="store_true", help="Pass physical_device_ids to ttnn.open_mesh_device instead of only setting TT_VISIBLE_DEVICES")
    p.add_argument("--tt-visible-devices", type=str, default=None, help="Comma form exported before importing ttnn, e.g. 0,1")
    p.add_argument("--max-seq-len", type=int, default=None)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None, help="Batch size per data-parallel group")
    p.add_argument("--data-parallel", type=int, default=None)
    p.add_argument("--trace-region-size", type=int, default=None)
    p.add_argument("--fabric-config", type=str, default=None, help="Example: FABRIC_1D or FABRIC_1D_RING")
    p.add_argument("--min-query-count", type=int, default=None)
    p.add_argument("--max-query-count", type=int, default=None)
    p.add_argument("--min-duration-ms", type=int, default=None)
    p.add_argument("--target-qps", type=float, default=None)
    p.add_argument("--performance-issue-unique", action="store_true", help="Ask LoadGen to issue each performance sample once; useful for exact Offline sample-count experiments")
    p.add_argument("--performance-issue-same", action="store_true", help="Ask LoadGen to repeat the same performance sample")
    p.add_argument("--enable-log-trace", action="store_true")
    p.add_argument("--collect-tt-smi", action="store_true", help="Collect tt-smi in system_info.json")
    p.add_argument("--export-json-dir", type=str, default=None, help="Write timestamped run JSON to this directory")
    p.add_argument("--omit-output-text", action="store_true", help="Skip tokenizer.decode and omit output_text from performance metrics JSONL")
    p.add_argument("--loadgen-warmup-samples", type=int, default=None, help="Run this many non-counted samples before LoadGen")
    p.add_argument("--debug-mesh-mappers", action="store_true", help="Log TT 2D mesh mapper construction for debugging")
    p.add_argument("--row-submesh-mapper-workaround", action="store_true", help="Use 1D mapper when a 1-row submesh only shards one tensor dimension")
    p.add_argument("--rmsnorm-l1-workaround", action="store_true", help="Disable fp32 RMSNorm dest accumulation on Galaxy row submeshes to reduce L1 use")
    p.add_argument("--defer-incomplete-batches", action="store_true", help="In Offline mode, wait for a full backend batch before processing unless LoadGen flushes")
    p.add_argument("--kv-cache-clear-policy", choices=["full", "page-table-only", "none"], default=None, help="KV cache reset policy between backend batches")
    p.add_argument("--sampling-mode", choices=["host", "greedy", "auto"], default=None, help="Token sampling path; greedy uses torch.argmax when temperature is zero")
    p.add_argument("--disable-batched-prefill", action="store_true", help="Force TT generator prefill to run one user at a time")
    p.add_argument("--batched-prefill-kv-cache-workaround", action="store_true", help="Patch TG batched prefill KV-cache preparation for list user ids")
    p.add_argument("--direct-backend-run", action="store_true", help="Run backend directly without MLPerf LoadGen; useful to isolate TT runtime issues")
    p.add_argument("--skip-galaxy-prefill-warmup", action="store_true", help="Diagnostic only: skip Galaxy Llama internal prefill warmup")
    return p


def merged_args(args: argparse.Namespace) -> Dict[str, Any]:
    config = load_json(args.config)
    for key, value in vars(args).items():
        if key == "config":
            continue
        if value is not None and value is not False:
            config[key.replace("_", "-")] = value
    samples_per_query = config.get("samples-per-query")
    if samples_per_query is not None:
        sample_count = int(samples_per_query)
        config["max-samples"] = sample_count
        config["performance-sample-count"] = sample_count
        config["performance-sample-count-override"] = sample_count
        config["accuracy-sample-count-override"] = sample_count
        config["min-query-count"] = sample_count
        config["max-query-count"] = 1
        config["performance-issue-unique"] = True
    return config


def parse_mesh_shape(value: str | None):
    if not value:
        return None
    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 2:
        raise ValueError("--mesh-shape must use two comma-separated integers, e.g. 1,2")
    return parts


def parse_int_list(value):
    if value is None or value == "":
        return None
    if isinstance(value, list):
        return [int(item) for item in value]
    return [int(part.strip()) for part in str(value).split(",") if part.strip()]


def build_backend(config: Dict[str, Any]):
    backend_name = config.get("backend", "mock")
    max_new_tokens = int(config.get("max-new-tokens", 16))
    if backend_name == "mock":
        return MockBackend(max_new_tokens=max_new_tokens)
    if backend_name == "tt-transformers":
        return TTTransformersBackend(
            cl_lattice_path=config.get("cl-lattice-path"),
            model_path=config.get("model-path", "Qwen/Qwen2.5-7B"),
            model_root=config.get("model-root"),
            runtime_model_name=config.get("runtime-model-name"),
            mesh_device=config.get("mesh-device", "N300"),
            mesh_shape=parse_mesh_shape(config.get("mesh-shape")),
            max_seq_len=int(config.get("max-seq-len", 1024)),
            max_new_tokens=max_new_tokens,
            batch_size=int(config.get("batch-size", 1)),
            instruct=bool(config.get("instruct", True)),
            paged_attention=bool(config.get("paged-attention", True)),
            page_block_size=int(config.get("page-block-size", 32)),
            page_max_num_blocks=int(config.get("page-max-num-blocks", 1024)),
            temperature=float(config.get("temperature", 0.0)),
            top_p=float(config.get("top-p", 0.08)),
            top_k=int(config.get("top-k", 32)),
            enable_trace=bool(config.get("enable-trace", True)),
            warmup_prefill=bool(config.get("warmup-prefill", True)),
            data_parallel=int(config.get("data-parallel", 1)),
            num_layers=config.get("num-layers"),
            use_prefetcher=bool(config.get("use-prefetcher", False)),
            use_hf_rope=bool(config.get("use-hf-rope", False)),
            trace_region_size=config.get("trace-region-size"),
            fabric_config=config.get("fabric-config"),
            physical_device_ids=parse_int_list(config.get("physical-device-ids")),
            tt_visible_devices=config.get("tt-visible-devices"),
            use_physical_device_ids=bool(config.get("use-physical-device-ids", False)),
            num_command_queues=int(config.get("num-command-queues", 1)),
            hf_offline=bool(config.get("hf-offline", True)),
            debug_mesh_mappers=bool(config.get("debug-mesh-mappers", False)),
            row_submesh_mapper_workaround=bool(config.get("row-submesh-mapper-workaround", False)),
            rmsnorm_l1_workaround=bool(config.get("rmsnorm-l1-workaround", False)),
            kv_cache_clear_policy=config.get("kv-cache-clear-policy", "full"),
            sampling_mode=config.get("sampling-mode", "host"),
            decode_output_text=not bool(config.get("omit-output-text", False)),
            disable_batched_prefill=bool(config.get("disable-batched-prefill", False)),
            batched_prefill_kv_cache_workaround=bool(config.get("batched-prefill-kv-cache-workaround", False)),
            tt_implementation=config.get("tt-implementation", "tt-transformers"),
            skip_galaxy_prefill_warmup=bool(config.get("skip-galaxy-prefill-warmup", False)),
        )
    raise ValueError(f"Unsupported backend: {backend_name}")


def build_settings(config: Dict[str, Any]) -> lg.TestSettings:
    settings = lg.TestSettings()
    settings.scenario = lg.TestScenario.Offline
    mode = config.get("mode", "performance")
    settings.mode = lg.TestMode.AccuracyOnly if mode == "accuracy" else lg.TestMode.PerformanceOnly

    model_name = config.get("model-name", "tt-llm")
    mlperf_conf = config.get("mlperf-conf")
    user_conf = config.get("user-conf")
    if mlperf_conf and Path(mlperf_conf).exists():
        settings.FromConfig(mlperf_conf, model_name, "Offline", 2)
    if user_conf and Path(user_conf).exists():
        settings.FromConfig(user_conf, model_name, "Offline", 1)

    if config.get("min-query-count") is not None:
        settings.min_query_count = int(config["min-query-count"])
    if config.get("max-query-count") is not None:
        settings.max_query_count = int(config["max-query-count"])
    if config.get("performance-sample-count-override") is not None:
        settings.performance_sample_count_override = int(config["performance-sample-count-override"])
    elif config.get("performance-sample-count") is not None:
        settings.performance_sample_count_override = int(config["performance-sample-count"])
    if config.get("accuracy-sample-count-override") is not None:
        settings.accuracy_sample_count_override = int(config["accuracy-sample-count-override"])
    if config.get("performance-issue-unique"):
        settings.performance_issue_unique = True
    if config.get("performance-issue-same"):
        settings.performance_issue_same = True
    if config.get("min-duration-ms") is not None:
        settings.min_duration_ms = int(config["min-duration-ms"])
    if config.get("target-qps") is not None:
        settings.offline_expected_qps = float(config["target-qps"])
    return settings


def _percentile(values: List[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * percentile / 100.0
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize_tt_metrics(results: Iterable, output_dir: Path) -> None:
    records = [result.metrics for result in results if getattr(result, "metrics", None)]
    if not records:
        return

    def series(key: str) -> List[float]:
        return [float(record[key]) for record in records if record.get(key) is not None]

    output_tokens = series("output_tokens")
    input_tokens = series("input_tokens")
    e2e_ms = series("e2e_latency_ms")
    prefill_ms = series("prefill_latency_ms")
    decode_ms = series("decode_latency_ms")
    ttft_ms = series("ttft_ms")
    tpot_ms = series("tpot_ms")
    token_tps = series("tokens_per_sec")
    batch_token_tps = series("batch_tokens_per_sec")
    batch_utilization = series("batch_utilization")
    padding_count = series("padding_count")
    kv_cache_clear_ms = series("kv_cache_clear_ms")
    sampling_latency_ms = series("sampling_latency_ms")
    sut_batch_latency_ms = series("sut_batch_latency_ms")
    sut_batch_queue_wait_ms = series("sut_batch_queue_wait_ms")
    sut_batch_indices = {
        int(record["sut_batch_index"]) for record in records if record.get("sut_batch_index") is not None
    }

    first_record = records[0]
    summary = {
        "samples": len(records),
        "data_parallel": first_record.get("data_parallel"),
        "local_data_parallel": first_record.get("local_data_parallel"),
        "tensor_parallel_size": first_record.get("tensor_parallel_size"),
        "batch_size": first_record.get("batch_size"),
        "disable_batched_prefill": first_record.get("disable_batched_prefill"),
        "input_tokens_avg": _mean(input_tokens),
        "output_tokens_avg": _mean(output_tokens),
        "e2e_latency_ms_avg": _mean(e2e_ms),
        "e2e_latency_ms_p50": _percentile(e2e_ms, 50),
        "e2e_latency_ms_p90": _percentile(e2e_ms, 90),
        "prefill_latency_ms_avg": _mean(prefill_ms),
        "decode_latency_ms_avg": _mean(decode_ms),
        "ttft_ms_avg": _mean(ttft_ms),
        "tpot_ms_avg": _mean(tpot_ms),
        "tokens_per_sec_avg": _mean(token_tps),
        "batch_tokens_per_sec_avg": _mean(batch_token_tps),
        "batch_utilization_avg": _mean(batch_utilization),
        "padding_count_avg": _mean(padding_count),
        "kv_cache_clear_ms_avg": _mean(kv_cache_clear_ms),
        "sampling_latency_ms_avg": _mean(sampling_latency_ms),
        "sut_backend_batches": len(sut_batch_indices),
        "sut_batch_latency_ms_avg": _mean(sut_batch_latency_ms),
        "sut_batch_queue_wait_ms_avg": _mean(sut_batch_queue_wait_ms),
    }

    (output_dir / "tt_metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    LOGGER.info("TT Metrics Summary")
    LOGGER.info("  Samples: %d", summary["samples"])
    LOGGER.info(
        "  Parallelism: DP=%s local_DP=%s TP=%s batch=%s disable_batched_prefill=%s",
        summary["data_parallel"],
        summary["local_data_parallel"],
        summary["tensor_parallel_size"],
        summary["batch_size"],
        summary["disable_batched_prefill"],
    )
    LOGGER.info("  Avg input/output tokens: %.1f / %.1f", summary["input_tokens_avg"], summary["output_tokens_avg"])
    LOGGER.info("  Avg prefill latency: %.3f ms", summary["prefill_latency_ms_avg"])
    LOGGER.info("  Avg decode latency: %.3f ms", summary["decode_latency_ms_avg"])
    LOGGER.info("  Avg TTFT: %.3f ms", summary["ttft_ms_avg"])
    LOGGER.info("  Avg TPOT: %.3f ms/token", summary["tpot_ms_avg"])
    LOGGER.info("  Avg decode TPS: %.3f tokens/s", summary["tokens_per_sec_avg"])
    LOGGER.info("  Avg batch decode TPS: %.3f tokens/s", summary["batch_tokens_per_sec_avg"])
    LOGGER.info("  Avg batch utilization: %.3f", summary["batch_utilization_avg"])
    LOGGER.info("  Avg padding count: %.1f", summary["padding_count_avg"])
    LOGGER.info("  Avg KV cache clear: %.3f ms", summary["kv_cache_clear_ms_avg"])
    LOGGER.info("  Avg sampling latency: %.3f ms", summary["sampling_latency_ms_avg"])
    LOGGER.info("  SUT backend batches: %d", summary["sut_backend_batches"])
    LOGGER.info("  Avg SUT batch latency: %.3f ms", summary["sut_batch_latency_ms_avg"])
    LOGGER.info("  Avg SUT batch queue wait: %.3f ms", summary["sut_batch_queue_wait_ms_avg"])
    LOGGER.info(
        "  E2E latency avg/p50/p90: %.3f / %.3f / %.3f ms",
        summary["e2e_latency_ms_avg"],
        summary["e2e_latency_ms_p50"],
        summary["e2e_latency_ms_p90"],
    )

def default_prompts() -> list[str]:
    return [
        "What is machine learning?",
        "Summarize the purpose of MLPerf Inference in one sentence.",
        "Explain why latency and throughput are both useful benchmark metrics.",
    ]


def run_backend_warmup(backend, qsl: QuerySampleLibrary, config: Dict[str, Any], output_dir: Path) -> None:
    warmup_samples = int(config.get("loadgen-warmup-samples", 0) or 0)
    if warmup_samples <= 0:
        return
    if not qsl.samples:
        return

    warmup_samples = min(warmup_samples, len(qsl.samples))
    batch_size = max(1, int(getattr(backend, "batch_size", 1)))
    warmup_path = output_dir / "warmup_metrics.jsonl"
    if warmup_path.exists():
        warmup_path.unlink()

    LOGGER.info("Starting non-counted backend warmup with %d samples", warmup_samples)
    with warmup_path.open("a", encoding="utf-8") as metrics_file:
        for start in range(0, warmup_samples, batch_size):
            batch = qsl.samples[start : start + batch_size]
            if hasattr(backend, "generate_batch"):
                results = backend.generate_batch(batch)
            else:
                results = [backend.generate(sample) for sample in batch]
            for sample, result in zip(batch, results):
                metrics_file.write(
                    json.dumps(
                        {
                            "sample_index": sample.index,
                            **({
                                "output_text": result.output_text,
                            } if not bool(config.get("omit-output-text", False)) else {}),
                            **result.metrics,
                        },
                        ensure_ascii=True,
                    )
                    + "\n"
                )
            metrics_file.flush()
    LOGGER.info("Finished non-counted backend warmup")


def run_direct_backend(backend, qsl: QuerySampleLibrary, config: Dict[str, Any], output_dir: Path, metrics_path: Path) -> None:
    batch_size = max(1, int(getattr(backend, "batch_size", 1)))
    LOGGER.info("Starting direct backend run without LoadGen, batch_size=%d samples=%d", batch_size, len(qsl.samples))
    all_results = []
    with metrics_path.open("a", encoding="utf-8") as metrics_file:
        batch_index = 0
        for start in range(0, len(qsl.samples), batch_size):
            batch = qsl.samples[start : start + batch_size]
            batch_start = time.perf_counter()
            if hasattr(backend, "generate_batch"):
                results = backend.generate_batch(batch)
            else:
                results = [backend.generate(sample) for sample in batch]
            batch_end = time.perf_counter()
            batch_latency_ms = (batch_end - batch_start) * 1000.0
            for sample, result in zip(batch, results):
                result.metrics.update(
                    {
                        "sut_batch_index": batch_index,
                        "sut_backend_batch_size": batch_size,
                        "sut_query_batch_size": len(batch),
                        "sut_batch_utilization": len(batch) / batch_size if batch_size else 0.0,
                        "sut_pending_before_batch": len(qsl.samples) - start,
                        "sut_pending_after_batch": max(0, len(qsl.samples) - start - len(batch)),
                        "sut_batch_latency_ms": batch_latency_ms,
                        "sut_batch_queue_wait_ms": 0.0,
                        "direct_backend_run": True,
                    }
                )
                record = {
                    "query_id": sample.index,
                    "sample_index": sample.index,
                    **result.metrics,
                }
                if not bool(config.get("omit-output-text", False)):
                    record["output_text"] = result.output_text
                metrics_file.write(json.dumps(record, ensure_ascii=True) + "\n")
                all_results.append(result)
            metrics_file.flush()
            batch_index += 1
    summarize_tt_metrics(all_results, output_dir)
    LOGGER.info("Finished direct backend run")

def _warn_if_not_multiple(name: str, value: Any, batch_size: int) -> None:
    if value is None or batch_size <= 1:
        return
    try:
        count = int(value)
    except (TypeError, ValueError):
        return
    if count > 0 and count % batch_size != 0:
        LOGGER.warning(
            "%s=%d is not a multiple of backend batch size %d; final batch will be padded",
            name,
            count,
            batch_size,
        )


def log_batch_plan(config: Dict[str, Any], backend, qsl: QuerySampleLibrary) -> None:
    batch_size = max(1, int(getattr(backend, "batch_size", 1)))
    batch_size_per_dp = getattr(backend, "batch_size_per_dp", None)
    data_parallel = getattr(backend, "data_parallel", None)
    tensor_parallel_size = getattr(backend, "tensor_parallel_size", None)
    LOGGER.info(
        "Batch plan: effective_batch_size=%d batch_size_per_dp=%s data_parallel=%s tensor_parallel_size=%s qsl_samples=%d",
        batch_size,
        batch_size_per_dp,
        data_parallel,
        tensor_parallel_size,
        len(qsl.samples),
    )
    _warn_if_not_multiple("qsl_samples", len(qsl.samples), batch_size)
    _warn_if_not_multiple("max-samples", config.get("max-samples"), batch_size)
    _warn_if_not_multiple("min-query-count", config.get("min-query-count"), batch_size)
    _warn_if_not_multiple("performance-sample-count", config.get("performance-sample-count"), batch_size)
    if config.get("samples-per-query") is not None:
        LOGGER.info(
            "Exact Offline sample experiment requested: samples_per_query=%s performance_issue_unique=%s",
            config.get("samples-per-query"),
            bool(config.get("performance-issue-unique", False)),
        )
    warmup_samples = int(config.get("loadgen-warmup-samples", 0) or 0)
    if 0 < warmup_samples < batch_size:
        LOGGER.warning(
            "loadgen-warmup-samples=%d is smaller than backend batch size %d; warmup will run a padded batch",
            warmup_samples,
            batch_size,
        )

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parser().parse_args()
    config = merged_args(args)

    output_dir = Path(config.get("output-dir", "language/tt_llm/results/mock/offline/run_001"))
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "tt_metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    LOGGER.info("Building backend")
    backend = build_backend(config)
    LOGGER.info("Loading backend")
    backend.load()
    LOGGER.info("Backend loaded")

    prompts_file = config.get("prompts-file")
    LOGGER.info("Building QuerySampleLibrary")
    if prompts_file:
        qsl = QuerySampleLibrary.from_file(
            prompts_file,
            max_samples=config.get("max-samples"),
            performance_sample_count=config.get("performance-sample-count"),
            repeat_to_max_samples=bool(config.get("repeat-prompts-to-max-samples", False)),
        )
    else:
        prompts = default_prompts()
        if config.get("max-samples"):
            prompts = prompts[: int(config["max-samples"])]
        qsl = QuerySampleLibrary(prompts)

    log_batch_plan(config, backend, qsl)
    run_backend_warmup(backend, qsl, config, output_dir)

    if config.get("direct-backend-run"):
        try:
            run_direct_backend(backend, qsl, config, output_dir, metrics_path)
            export_json_dir = config.get("export-json-dir", "data/llm")
            if export_json_dir:
                archive_path = export_run_json(output_dir, export_json_dir)
                LOGGER.info("Exported run JSON to %s", archive_path)
        finally:
            backend.close()
            LOGGER.info("Run complete")
        return

    LOGGER.info("Constructing QSL with %d samples", len(qsl.samples))
    qsl_handle = qsl.construct()
    LOGGER.info("Constructing SUT")
    sut = OfflineSUT(
        backend=backend,
        qsl=qsl,
        metrics_path=metrics_path,
        defer_incomplete_batches=bool(config.get("defer-incomplete-batches", False)),
        include_output_text=not bool(config.get("omit-output-text", False)),
    )
    sut_handle = sut.start()
    LOGGER.info("SUT constructed")

    log_output_settings = lg.LogOutputSettings()
    log_output_settings.outdir = str(output_dir)
    log_output_settings.copy_summary_to_stdout = True
    log_settings = lg.LogSettings()
    log_settings.log_output = log_output_settings
    log_settings.enable_trace = bool(config.get("enable-log-trace", False))

    LOGGER.info("Writing system info")
    write_system_info(
        output_dir / "system_info.json",
        config.get("cl-lattice-path"),
        include_tt_smi=bool(config.get("collect-tt-smi", False)),
    )
    LOGGER.info("System info written")
    LOGGER.info("Writing resolved config")
    (output_dir / "resolved_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    try:
        LOGGER.info("Starting LoadGen run in %s", output_dir)
        lg.StartTestWithLogSettings(sut_handle, qsl_handle, build_settings(config), log_settings)
        summarize_tt_metrics(sut.results.values(), output_dir)
        export_json_dir = config.get("export-json-dir", "data/llm")
        if export_json_dir:
            archive_path = export_run_json(output_dir, export_json_dir)
            LOGGER.info("Exported run JSON to %s", archive_path)
    finally:
        sut.stop()
        qsl.destroy()
        LOGGER.info("Run complete")


if __name__ == "__main__":
    main()
