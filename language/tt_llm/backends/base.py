from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Protocol


@dataclass(frozen=True)
class PromptSample:
    index: int
    text: str
    input_ids: List[int]


@dataclass
class GenerationResult:
    output_ids: List[int]
    output_text: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)


class Backend(Protocol):
    name: str
    batch_size: int

    def load(self) -> None:
        ...

    def generate(self, sample: PromptSample) -> GenerationResult:
        ...

    def generate_batch(self, samples: List[PromptSample]) -> List[GenerationResult]:
        ...

    def close(self) -> None:
        ...