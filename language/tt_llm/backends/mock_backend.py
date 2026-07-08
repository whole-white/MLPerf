from __future__ import annotations

import time
from typing import List

from .base import GenerationResult, PromptSample


class MockBackend:
    """Deterministic backend for validating LoadGen plumbing without TT hardware."""

    name = "mock"

    def __init__(self, max_new_tokens: int = 16):
        self.max_new_tokens = max_new_tokens
        self.batch_size = 1

    def load(self) -> None:
        return

    def generate(self, sample: PromptSample) -> GenerationResult:
        return self.generate_batch([sample])[0]

    def generate_batch(self, samples: List[PromptSample]) -> List[GenerationResult]:
        results: List[GenerationResult] = []
        for sample in samples:
            start = time.perf_counter()
            seed = sum(sample.input_ids) + sample.index
            output_ids: List[int] = [
                1000 + ((seed + i * 17) % 500) for i in range(self.max_new_tokens)
            ]
            end = time.perf_counter()
            elapsed = max(end - start, 1e-9)
            results.append(
                GenerationResult(
                    output_ids=output_ids,
                    output_text=" ".join(str(token) for token in output_ids),
                    metrics={
                        "backend": self.name,
                        "input_tokens": len(sample.input_ids),
                        "output_tokens": len(output_ids),
                        "batch_size": len(samples),
                        "e2e_latency_ms": elapsed * 1000.0,
                        "tokens_per_sec": len(output_ids) / elapsed,
                    },
                )
            )
        return results

    def close(self) -> None:
        return