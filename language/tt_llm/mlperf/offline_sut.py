from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List

import mlperf_loadgen as lg
import numpy as np

from backends import Backend, GenerationResult
from .qsl import QuerySampleLibrary

LOGGER = logging.getLogger(__name__)


class OfflineSUT:
    def __init__(self, backend: Backend, qsl: QuerySampleLibrary, metrics_path: Path):
        self.backend = backend
        self.qsl = qsl
        self.metrics_path = metrics_path
        self.pending_queries: List[lg.QuerySample] = []
        self.results: Dict[int, GenerationResult] = {}
        self.sut = None
        self._response_buffers: List[np.ndarray] = []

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
        self.pending_queries.extend(query_samples)
        self._process_pending_queries()

    def flush_queries(self) -> None:
        self._process_pending_queries()

    def _process_pending_queries(self) -> None:
        if not self.pending_queries:
            return

        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with self.metrics_path.open("a", encoding="utf-8") as metrics_file:
            while self.pending_queries:
                batch_count = max(1, int(getattr(self.backend, "batch_size", 1)))
                query_batch = self.pending_queries[:batch_count]
                del self.pending_queries[:batch_count]

                LOGGER.info("Processing %d queries with backend batch size %d", len(query_batch), batch_count)
                samples = [self.qsl.get_sample(query_sample.index) for query_sample in query_batch]
                if hasattr(self.backend, "generate_batch"):
                    results = self.backend.generate_batch(samples)
                else:
                    results = [self.backend.generate(sample) for sample in samples]

                responses = []
                records = []
                for query_sample, result in zip(query_batch, results):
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

                    records.append(
                        {
                            "query_id": query_sample.id,
                            "sample_index": query_sample.index,
                            "output_text": result.output_text,
                            **result.metrics,
                        }
                    )

                lg.QuerySamplesComplete(responses)
                for record in records:
                    metrics_file.write(json.dumps(record, ensure_ascii=True) + "\n")
                metrics_file.flush()