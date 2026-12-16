"""Backend contract consumed by the benchmark runner."""
from typing import Protocol

from ..schemas import Observation


class Backend(Protocol):
    async def complete(self, messages: list[dict[str, str]], max_output_tokens: int,
                       deadline_s: float | None = None) -> Observation: ...
