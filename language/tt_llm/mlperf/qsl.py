from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional

import mlperf_loadgen as lg

from backends import PromptSample


def _fallback_encode(text: str) -> List[int]:
    return [ord(ch) % 32000 for ch in text]


class QuerySampleLibrary:
    def __init__(
        self,
        prompts: Iterable[str],
        tokenizer=None,
        performance_sample_count: Optional[int] = None,
    ):
        self.tokenizer = tokenizer
        self.samples = [
            PromptSample(index=i, text=prompt, input_ids=self._encode(prompt))
            for i, prompt in enumerate(prompts)
        ]
        self.performance_sample_count = performance_sample_count or len(self.samples)
        self.qsl = None

    @classmethod
    def from_file(
        cls,
        path: str,
        tokenizer=None,
        max_samples: Optional[int] = None,
        performance_sample_count: Optional[int] = None,
        repeat_to_max_samples: bool = False,
    ) -> "QuerySampleLibrary":
        prompts = load_prompts(path)
        if max_samples is not None:
            if repeat_to_max_samples and prompts:
                prompts = [prompts[index % len(prompts)] for index in range(max_samples)]
            else:
                prompts = prompts[:max_samples]
        return cls(prompts, tokenizer=tokenizer, performance_sample_count=performance_sample_count)

    def construct(self):
        self.qsl = lg.ConstructQSL(
            len(self.samples),
            min(self.performance_sample_count, len(self.samples)),
            self.load_query_samples,
            self.unload_query_samples,
        )
        return self.qsl

    def destroy(self) -> None:
        if self.qsl is not None:
            lg.DestroyQSL(self.qsl)
            self.qsl = None

    def get_sample(self, index: int) -> PromptSample:
        return self.samples[index]

    def load_query_samples(self, sample_indices: List[int]) -> None:
        return

    def unload_query_samples(self, sample_indices: List[int]) -> None:
        return

    def _encode(self, text: str) -> List[int]:
        if self.tokenizer is None:
            return _fallback_encode(text)
        encoded = self.tokenizer(text, add_special_tokens=False)
        if isinstance(encoded, dict):
            return list(encoded["input_ids"])
        return list(encoded)


def load_prompts(path: str) -> List[str]:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(data, list):
        prompts = []
        for item in data:
            if isinstance(item, str):
                prompts.append(item)
            elif isinstance(item, dict) and "prompt" in item:
                prompts.append(str(item["prompt"]))
            else:
                raise ValueError(f"Unsupported prompt entry: {item!r}")
        return prompts
    if isinstance(data, dict) and "prompts" in data:
        return [str(item["prompt"] if isinstance(item, dict) else item) for item in data["prompts"]]
    raise ValueError(f"Unsupported prompt file format: {path}")
