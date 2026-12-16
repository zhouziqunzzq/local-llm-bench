"""Regression checks for qualification's exact sizing and stop rule."""
import asyncio
import json
from time import perf_counter

import httpx
import pytest

from localllmbench.backends.openai import OpenAIBackend
from localllmbench.benchmarks import make_plan
from localllmbench.config import BackendConfig, QUALIFICATION_CONTEXTS, QUALIFICATION_PROFILE, RunConfig
from localllmbench.magnitude_cli import MagnitudeCLI
from localllmbench.qualification import Capture, probe_server, run_cases, summarize_qualification
from localllmbench.schemas import Observation, RequestResult
from localllmbench.workloads import TokenCounter, Workload


def _config():
    return RunConfig(backend=BackendConfig(model="fixture", configured_context_window=262144))


def test_fixed_qualification_plan():
    config = _config()
    plan = make_plan(config, QUALIFICATION_PROFILE)
    assert [trial.target_input_tokens for trial in plan] == list(QUALIFICATION_CONTEXTS)
    assert all(trial.max_output_tokens == 64 and trial.content_type == "mixed"
               and trial.condition == "cold" and not trial.warmup for trial in plan)
    config.repetitions = 2
    with pytest.raises(ValueError, match="fixed mixed-content plan"):
        make_plan(config, QUALIFICATION_PROFILE)


def test_post_stage_probe_uses_root_health_and_model_inventory():
    requested = []

    def serve(request):
        requested.append(request.url.path)
        if request.url.path == "/health":
            return httpx.Response(200)
        return httpx.Response(200, json={"data": [{"id": "fixture"}]})

    async def run():
        async with OpenAIBackend(_config().backend, httpx.MockTransport(serve)) as backend:
            return await probe_server(backend)

    assert asyncio.run(run())["ready"]
    assert requested == ["/health", "/inference/v1/models"]


def test_magnitude_explicit_stop_is_an_unloaded_residency(monkeypatch):
    monkeypatch.setattr("localllmbench.magnitude_cli.shutil.which", lambda _: "fixture")
    lifecycle = MagnitudeCLI(_config().backend)

    async def snapshot():
        return {"residency": "Stopped"}

    monkeypatch.setattr(lifecycle, "snapshot", snapshot)
    assert asyncio.run(lifecycle.wait_for_residency("Unloaded", timeout=0.01)) == {"residency": "Stopped"}


@pytest.mark.parametrize("failed_outcome", ["backend_failure", "client_timeout", "server_size_mismatch",
                                           "post_stage_probe_failed", "unexpected_cache_hit"])
def test_stop_after_failed_stage_preserves_rows(tmp_path, monkeypatch, failed_outcome):
    attempted = []
    probes = []

    def build(trial, *_):
        target = trial.target_input_tokens
        return Workload([{"role": "user", "content": str(target)}], target, target,
                        0, str(target), str(target), target)

    async def probe(_backend):
        probes.append(len(attempted))
        return {"ready": not (len(attempted) == 2 and failed_outcome == "post_stage_probe_failed")}

    class Endpoint:
        async def complete(self, messages, max_output_tokens, _deadline):
            assert max_output_tokens == 64
            target = int(messages[0]["content"])
            attempted.append(target)
            failing = len(attempted) == 2
            if failing and failed_outcome in ("backend_failure", "client_timeout"):
                timeout = failed_outcome == "client_timeout"
                return Observation(started_at="2026-01-01", duration_s=8,
                                   http_status=None if timeout else 503,
                                   error_type="timeout" if timeout else "http_error",
                                   timeout_stage="response_headers" if timeout else None)
            return Observation(
                started_at="2026-01-01", duration_s=3, success=True,
                server_input_tokens=target - int(failing and failed_outcome == "server_size_mismatch"),
                generated_tokens=64, cached_input_tokens=int(failing and failed_outcome == "unexpected_cache_hit"),
            )

    monkeypatch.setattr("localllmbench.qualification.build_workload", build)
    monkeypatch.setattr("localllmbench.qualification.probe_server", probe)
    status = asyncio.run(run_cases(tmp_path, _config(), TokenCounter(None), Endpoint(),
                                   "fixture", perf_counter() + 60, Capture()))
    assert status == failed_outcome
    assert attempted == [8192, 16384] and probes == [1, 2]
    stages = [json.loads(line) for line in (tmp_path / "stages.jsonl").read_text().splitlines()]
    requests = [RequestResult.model_validate_json(line)
                for line in (tmp_path / "requests.jsonl").read_text().splitlines()]
    sample = {"phase": "context_8192", "memory_used_bytes": 42, "swap_used_bytes": 12}
    summary = summarize_qualification(requests, stages, [sample], status)
    assert summary["largest_qualified_context"] == 8192
    assert summary["stages"][0]["resources"]["peak_ram_used_bytes"] == 42
    assert summary["stages"][1]["outcome"] == failed_outcome


def test_locally_wrong_size_is_never_sent(tmp_path, monkeypatch):
    def build(trial, *_):
        target = trial.target_input_tokens
        return Workload([], target - 1, target, 0, "unused", "unused", target - 1)

    async def probe(_backend):
        return {"ready": True}

    monkeypatch.setattr("localllmbench.qualification.build_workload", build)
    monkeypatch.setattr("localllmbench.qualification.probe_server", probe)
    status = asyncio.run(run_cases(tmp_path, _config(), TokenCounter(None), object(),
                                   "fixture", perf_counter() + 60, Capture()))
    assert status == "local_size_mismatch"
