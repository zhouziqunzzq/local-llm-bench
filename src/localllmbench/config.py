"""Validated settings and built-in profiles."""
import ipaddress
import os
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

PositiveInt = Annotated[int, Field(gt=0)]
Benchmark = Literal["cold-prefill", "decode", "warm-cache", "incremental-prefill"]
Content = Literal["prose", "code", "json", "tool-output", "mixed"]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True, allow_inf_nan=False)


class BackendConfig(Settings):
    base_url: str = "http://127.0.0.1:10100/inference/v1"
    model: str | None = Field(default=None, min_length=1)
    api_key_env: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z_0-9]*$")
    engine: str | None = None
    engine_version: str | None = None
    quantization: str | None = None
    model_revision: str | None = None
    configuration_label: str | None = None
    configured_context_window: int | None = Field(default=None, gt=0)
    include_usage: bool = True
    output_limit_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    temperature: float = Field(default=0, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh"] | None = None
    connect_timeout_s: float = Field(default=10, gt=0)
    read_timeout_s: float = Field(default=120, gt=0)
    request_timeout_s: float = Field(default=180, gt=0)

    @field_validator("base_url")
    @classmethod
    def plain_http_url(cls, value: str) -> str:
        parts = urlsplit(value)
        if (parts.scheme not in {"http", "https"} or not parts.hostname
                or parts.username is not None or parts.query or parts.fragment
                or "?" in value or "#" in value or any(char.isspace() for char in value)):
            raise ValueError("use an HTTP(S) base URL without credentials, query, or fragment")
        _ = parts.port
        return value.rstrip("/")

    @property
    def loopback(self) -> bool:
        host = urlsplit(self.base_url).hostname
        if host == "localhost":
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False

    def api_key(self) -> str | None:
        if self.api_key_env is None:
            return None
        key = os.environ.get(self.api_key_env)
        if not key:
            raise ValueError(f"Set the configured API key environment variable {self.api_key_env}.")
        return key


class WorkloadConfig(Settings):
    seed: int = 42
    namespace: str | None = Field(default=None, min_length=1)
    content: Content | None = None
    tokenizer_file: Path | None = None
    chat_template_file: Path | None = None
    calibration_file: Path | None = None
    chat_template_overhead_tokens: PositiveInt = 32
    context_safety_margin_tokens: int = Field(default=32, ge=0)
    contexts: list[PositiveInt] | None = Field(default=None, min_length=1)
    initial_contexts: list[PositiveInt] | None = Field(default=None, min_length=1)
    increments: list[PositiveInt] | None = Field(default=None, min_length=1)
    decode_output_budgets: list[PositiveInt] | None = Field(default=None, min_length=1)
    short_output_tokens: PositiveInt | None = None
    incremental_steps: PositiveInt | None = None


class RunConfig(Settings):
    backend: BackendConfig = Field(default_factory=BackendConfig)
    workload: WorkloadConfig = Field(default_factory=WorkloadConfig)
    machine_label: str | None = None
    gpu_model: str | None = None
    storage_description: str | None = None
    output_dir: Path = Path("results")
    repetitions: PositiveInt | None = None
    warmups: int | None = Field(default=None, ge=0)
    max_requests: PositiveInt = 1000
    max_duration_s: float = Field(default=3600, gt=0)
    stop_after_failures: PositiveInt = 3
    telemetry: bool = True
    telemetry_interval_s: float = Field(default=1, gt=0)


class Profile(Settings):
    benchmarks: tuple[Benchmark, ...]
    contexts: tuple[int, ...]
    decode_contexts: tuple[int, ...]
    initial_contexts: tuple[int, ...]
    increments: tuple[int, ...]
    decode_output_budgets: tuple[int, ...] = (256, 1024)
    short_output_tokens: int = 8
    incremental_steps: int = 3
    repetitions: int = 3
    warmups: int = 1
    content: Content = "prose"


ALL_BENCHMARKS = ("cold-prefill", "decode", "warm-cache", "incremental-prefill")
ALL_CONTEXTS = (256, 1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144)
ALL_DECODE = (1024, 8192, 32768, 65536, 131072)
ALL_INITIAL = (8192, 32768, 65536, 131072)
ALL_INCREMENTS = (256, 1024, 4096)
QUALIFICATION_PROFILE = "long-context-qualification"
QUALIFICATION_CONTEXTS = (8192, 16384, 32768, 65536, 131072, 196608, 245760)
PROFILES = {
    "smoke": Profile(benchmarks=ALL_BENCHMARKS, contexts=(256,), decode_contexts=(256,),
                     initial_contexts=(256,), increments=(128,), decode_output_budgets=(32,),
                     short_output_tokens=8, incremental_steps=1, repetitions=1, warmups=0),
    "standard": Profile(benchmarks=ALL_BENCHMARKS, contexts=ALL_CONTEXTS[:6],
                        decode_contexts=ALL_DECODE[:3], initial_contexts=ALL_INITIAL[:2],
                        increments=ALL_INCREMENTS),
    "long-context": Profile(benchmarks=ALL_BENCHMARKS, contexts=ALL_CONTEXTS[5:],
                            decode_contexts=ALL_DECODE[2:], initial_contexts=ALL_INITIAL[1:],
                            increments=ALL_INCREMENTS, repetitions=2, warmups=0),
    "agent": Profile(benchmarks=("incremental-prefill",), contexts=ALL_CONTEXTS[3:],
                     decode_contexts=ALL_DECODE, initial_contexts=ALL_INITIAL,
                     increments=ALL_INCREMENTS, content="mixed", repetitions=2, warmups=0),
    "full": Profile(benchmarks=ALL_BENCHMARKS, contexts=ALL_CONTEXTS, decode_contexts=ALL_DECODE,
                    initial_contexts=ALL_INITIAL, increments=ALL_INCREMENTS),
    QUALIFICATION_PROFILE: Profile(benchmarks=("cold-prefill",), contexts=QUALIFICATION_CONTEXTS,
                                   decode_contexts=(), initial_contexts=(), increments=(),
                                   short_output_tokens=64, repetitions=1, warmups=0, content="mixed"),
}


def load_config(path: Path | None) -> RunConfig:
    if path is None:
        return RunConfig()
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError:
        raise ValueError("Invalid YAML in the configuration file.") from None
    return RunConfig.model_validate({} if value is None else value)
