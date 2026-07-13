from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, List

import mlperf_loadgen as lg
import numpy as np

from backends import Backend, GenerationResult
from .qsl import QuerySampleLibrary

LOGGER = logging.getLogger(__name__)


class OfflineSUT:
    def __init__(
        self,
        backend: Backend,
        qsl: QuerySampleLibrary,
        metrics_path: Path,
        defer_incomplete_batches: bool = False,
        include_output_text: bool = True,
    ):
        self.backend = backend
        self.qsl = qsl
        self.metrics_path = metrics_path
        self.pending_queries: List[lg.QuerySample] = []
        self.results: Dict[int, GenerationResult] = {}
        self.sut = None
        self._response_buffers: List[np.ndarray] = []
        self.defer_incomplete_batches = defer_incomplete_batches
        self._batch_sequence = 0
        self._query_enqueue_times: Dict[int, float] = {}
        self.include_output_text = bool(include_output_text)

    def start(self):
        self.backend.load()
        self.sut = lg.ConstructSUT(self.issue_queries, self.flush_queries)
        return self.sut

    def stop(self) -> None:
        if self.sut is not None:
            lg.DestroySUT(self.sut)
            self.sut = None
        self.backend.close()

    def issue_queries(self, query_samples: List[lg.QuerySample]) -> None:
        LOGGER.info("Received %d LoadGen queries", len(query_samples))
        enqueue_time = time.perf_counter()
        for query_sample in query_samples:
            self._query_enqueue_times[query_sample.id] = enqueue_time
        self.pending_queries.extend(query_samples)
        self._process_pending_queries(force=False)

    def flush_queries(self) -> None:
        self._process_pending_queries(force=True)

    def _process_pending_queries(self, force: bool = False) -> None:
        if not self.pending_queries:
            return

        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with self.metrics_path.open("a", encoding="utf-8") as metrics_file:
            while self.pending_queries:
                batch_count = max(1, int(getattr(self.backend, "batch_size", 1)))
                if self.defer_incomplete_batches and not force and len(self.pending_queries) < batch_count:
                    LOGGER.info(
                        "Deferring %d pending queries until backend batch size %d is available",
                        len(self.pending_queries),
                        batch_count,
                    )
                    return

                pending_before = len(self.pending_queries)
                query_batch = self.pending_queries[:batch_count]
                del self.pending_queries[:batch_count]
                pending_after = len(self.pending_queries)
                utilization = len(query_batch) / batch_count if batch_count else 0.0
                batch_index = self._batch_sequence
                self._batch_sequence += 1

                LOGGER.info(
                    "Processing %d queries with backend batch size %d (utilization %.2f)",
                    len(query_batch),
                    batch_count,
                    utilization,
                )
                samples = [self.qsl.get_sample(query_sample.index) for query_sample in query_batch]
                batch_start = time.perf_counter()
                enqueue_times = [
                    self._query_enqueue_times.get(query_sample.id, batch_start)
                    for query_sample in query_batch
                ]
                if hasattr(self.backend, "generate_batch"):
                    results = self.backend.generate_batch(samples)
                else:
                    results = [self.backend.generate(sample) for sample in samples]
                batch_end = time.perf_counter()
                batch_latency_ms = (batch_end - batch_start) * 1000.0
                batch_queue_wait_ms = (batch_start - min(enqueue_times)) * 1000.0 if enqueue_times else 0.0

                responses = []
                records = []
                for query_sample, result in zip(query_batch, results):
                    result.metrics.update(
                        {
                            "sut_batch_index": batch_index,
                            "sut_backend_batch_size": batch_count,
                            "sut_query_batch_size": len(query_batch),
                            "sut_batch_utilization": utilization,
                            "sut_pending_before_batch": pending_before,
                            "sut_pending_after_batch": pending_after,
                            "sut_batch_latency_ms": batch_latency_ms,
                            "sut_batch_queue_wait_ms": batch_queue_wait_ms,
                        }
                    )
                    self._query_enqueue_times.pop(query_sample.id, None)
                    self.results[query_sample.id] = result

                    token_array = np.ascontiguousarray(result.output_ids, dtype=np.int32)
                    self._response_buffers.append(token_array)
                    responses.append(
                        lg.QuerySampleResponse(
                            query_sample.id,
                            token_array.ctypes.data if token_array.size else 0,
                            token_array.nbytes,
                            len(result.output_ids),
                        )
                    )

                    record = {
                        "query_id": query_sample.id,
                        "sample_index": query_sample.index,
                        **result.metrics,
                    }
                    if self.include_output_text:
                        record["output_text"] = result.output_text
                    records.append(record)

                lg.QuerySamplesComplete(responses)
                for record in records:
                    metrics_file.write(json.dumps(record, ensure_ascii=True) + "\n")
                metrics_file.flush()