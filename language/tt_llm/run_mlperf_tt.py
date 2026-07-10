#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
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
    p.add_argument("--scenario", choices=["Offline"], default=None)
    p.add_argument("--mode", choices=["performance", "accuracy"], default=None)
    p.add_argument("--prompts-file", type=str, default=None)
    p.add_argument("--max-samples", type=int, default=None)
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
    p.add_argument("--min-duration-ms", type=int, default=None)
    p.add_argument("--target-qps", type=float, default=None)
    p.add_argument("--enable-log-trace", action="store_true")
    p.add_argument("--collect-tt-smi", action="store_true", help="Collect tt-smi in system_info.json")
    p.add_argument("--export-json-dir", type=str, default=None, help="Write timestamped run JSON to this directory")
    p.add_argument("--loadgen-warmup-samples", type=int, default=None, help="Run this many non-counted samples before LoadGen")
    p.add_argument("--debug-mesh-mappers", action="store_true", help="Log TT 2D mesh mapper construction for debugging")
    p.add_argument("--row-submesh-mapper-workaround", action="store_true", help="Use 1D mapper when a 1-row submesh only shards one tensor dimension")
    p.add_argument("--rmsnorm-l1-workaround", action="store_true", help="Disable fp32 RMSNorm dest accumulation on Galaxy row submeshes to reduce L1 use")
    return p


def merged_args(args: argparse.Namespace) -> Dict[str, Any]:
    config = load_json(args.config)
    for key, value in vars(args).items():
        if key == "config":
            continue
        if value is not None and value is not False:
            config[key.replace("_", "-")] = value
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

    summary = {
        "samples": len(records),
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
    }

    (output_dir / "tt_metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    LOGGER.info("TT Metrics Summary")
    LOGGER.info("  Samples: %d", summary["samples"])
    LOGGER.info("  Avg input/output tokens: %.1f / %.1f", summary["input_tokens_avg"], summary["output_tokens_avg"])
    LOGGER.info("  Avg prefill latency: %.3f ms", summary["prefill_latency_ms_avg"])
    LOGGER.info("  Avg decode latency: %.3f ms", summary["decode_latency_ms_avg"])
    LOGGER.info("  Avg TTFT: %.3f ms", summary["ttft_ms_avg"])
    LOGGER.info("  Avg TPOT: %.3f ms/token", summary["tpot_ms_avg"])
    LOGGER.info("  Avg decode TPS: %.3f tokens/s", summary["tokens_per_sec_avg"])
    LOGGER.info("  Avg batch decode TPS: %.3f tokens/s", summary["batch_tokens_per_sec_avg"])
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
                            "output_text": result.output_text,
                            **result.metrics,
                        },
                        ensure_ascii=True,
                    )
                    + "\n"
                )
            metrics_file.flush()
    LOGGER.info("Finished non-counted backend warmup")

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

    run_backend_warmup(backend, qsl, config, output_dir)

    LOGGER.info("Constructing QSL with %d samples", len(qsl.samples))
    qsl_handle = qsl.construct()
    LOGGER.info("Constructing SUT")
    sut = OfflineSUT(backend=backend, qsl=qsl, metrics_path=metrics_path)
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
