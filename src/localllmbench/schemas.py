"""Persisted request data and backend observation types."""
from typing import Literal

from pydantic import BaseModel, Field

from .config import Benchmark, Content


class Observation(BaseModel):
    started_at: str
    duration_s: float
    success: bool = False
    cancelled: bool = False
    http_status: int | None = None
    error_type: str | None = None
    error_message: str | None = None
    timeout_stage: str | None = None
    finish_reason: str | None = None
    unexpected_stream_end: bool = False
    done_event: bool = False
    first_event_s: float | None = None
    ttft_s: float | None = None
    first_reasoning_s: float | None = None
    first_visible_s: float | None = None
    last_generated_s: float | None = None
    chunk_intervals_s: list[float] = Field(default_factory=list)
    server_input_tokens: int | None = None
    cached_input_tokens: int | None = None
    uncached_input_tokens: int | None = None
    generated_tokens: int | None = None
    reasoning_tokens: int | None = None
    native_prefill_tokens_s: float | None = None
    effective_input_tokens_s: float | None = None
    end_to_end_output_tokens_s: float | None = None
    decode_tokens_s: float | None = None
    cache_reuse_rate: float | None = None


class Trial(BaseModel):
    id: str
    benchmark: Benchmark
    series: str
    condition: str
    repetition: int
    step: int = 0
    warmup: bool = False
    target_input_tokens: int
    max_output_tokens: int
    generation_seed: int
    content_type: Content
    increment_tokens: int | None = None


class RequestResult(BaseModel):
    trial: Trial
    invocation: int
    preparation: bool = False
    estimated_input_tokens: int | None = None
    input_budget_tokens: int | None = None
    template_allowance_tokens: int | None = None
    content_hash: str | None = None
    prefix_key: str | None = None
    cache_status: Literal["reported-zero", "observed-hit", "best-effort-miss", "unknown"] = "unknown"
    context_limit_exceeded: bool = False
    observation: Observation
