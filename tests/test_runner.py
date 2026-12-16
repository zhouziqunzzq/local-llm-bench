import asyncio
import json
from pathlib import Path

import httpx
import pytest

from localllmbench import cli, telemetry
from localllmbench.backends.openai import OpenAIBackend
from localllmbench.comparison import compare_runs
from localllmbench.config import BackendConfig, RunConfig, WorkloadConfig
from localllmbench.metrics import describe, summarize
from localllmbench.persistence import create_run, read_requests
from localllmbench.runner import initialize, run_trials
from localllmbench.workloads import TokenCounter

from test_backend import DONE, FINISH, delta, frame, reply


def config(root: Path):
    return RunConfig(
        backend=BackendConfig(model="fixture-model", engine="Mock SSE fixture", configured_context_window=4096),
        workload=WorkloadConfig(namespace="test-fixture"), machine_label="MOCKED INFERENCE",
        output_dir=root, telemetry=False,
    )


class MockInference:
    def __init__(self):
        self.seen = set()
        self.calls = []

    def handler(self, request):
        assert request.url.host == "127.0.0.1"
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "fixture-model"}]})
        body = json.loads(request.content)
        messages = body["messages"]
        self.calls.append(body)
        key = json.dumps(messages)
        tokens = sum((len(message["content"].encode()) + 2) // 3 + 32 for message in messages)
        cached = max(0, tokens - 8) if key in self.seen else 0
        self.seen.add(key)
        usage = {"choices": [], "usage": {
            "prompt_tokens": tokens, "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens": 6, "completion_tokens_details": {"reasoning_tokens": 2},
        }}
        delay = 0.055 if body["max_tokens"] == 32 else 0.002
        return reply([frame(delta(role="assistant")), frame(delta(reasoning_content="private fixture reasoning")),
                      frame(delta(content="private fixture answer")), FINISH, frame(usage), DONE], delay=delay)

    def backend(self, settings):
        return OpenAIBackend(settings, httpx.MockTransport(self.handler))


def test_statistics():
    stats = describe([1, 2, 3, 4, 5])
    assert stats == {
        "n": 5, "mean": 3, "p50": 3, "p90": pytest.approx(4.6), "p95": pytest.approx(4.8),
        "min": 1, "max": 5, "stdev": pytest.approx(1.58113883), "exploratory_percentiles": True,
    }
    assert describe([])["mean"] is None
    assert describe([1])["stdev"] is None
    assert not describe(list(range(20)))["exploratory_percentiles"]


def test_smoke_command_persists_results_and_renders_report(tmp_path, monkeypatch):
    from yaml import safe_dump

    fixture = MockInference()
    monkeypatch.setattr(cli, "OpenAIBackend", fixture.backend)
    monkeypatch.setattr(telemetry, "_nvidia_command", lambda _fields: None)
    settings = tmp_path / "settings.yaml"
    configured = config(tmp_path)
    configured.repetitions = 20
    configured.workload.contexts = [2048]
    configured.telemetry = True
    configured.telemetry_interval_s = 0.01
    settings.write_text(safe_dump(configured.model_dump(mode="json")), encoding="utf-8")
    assert cli.main(["discover", "--config", str(settings)]) == 0
    assert cli.main(["doctor", "--config", str(settings)]) == 0
    assert cli.main(["live-smoke", "--config", str(settings)]) == 0
    run, = [path for path in tmp_path.iterdir() if path.is_dir()]
    rows = read_requests(run)
    assert len(rows) == 6
    assert all(row.trial.target_input_tokens <= 384 for row in rows)
    assert all(row.observation.success and row.observation.ttft_s > 0 for row in rows)
    assert all(row.cache_status == "reported-zero" for row in rows if row.trial.benchmark == "cold-prefill")
    repeated, = [row for row in rows if row.trial.condition == "repeat"]
    assert repeated.cache_status == "observed-hit"
    assert len(fixture.calls) == 7
    assert (run / "summary.csv").read_text(encoding="utf-8").count("\n") == 7
    summary = json.loads((run / "summary.json").read_text())
    assert summary["measured_trials"] == 6
    assert (run / "charts" / "ttft.png").is_file()
    assert (run / "charts" / "decode.png").is_file()
    assert (run / "charts" / "reliability.png").is_file()
    assert (run / "charts" / "input.png").is_file()
    assert (run / "charts" / "resources.png").is_file()
    assert not (run / "charts" / "native-prefill.png").exists()
    assert "Measured trial groups" in (run / "report.html").read_text(encoding="utf-8")
    for path in run.glob("*.*"):
        contents = path.read_text(encoding="utf-8")
        assert "private fixture" not in contents
        assert "operations summary" not in contents
    comparison, diffs = compare_runs(run, run, tmp_path / "comparison.html")
    assert diffs == 0
    assert "Side-by-side trial groups" in comparison.read_text(encoding="utf-8")


def test_resume_reprepares_partial_cache_series_and_repairs_torn_tail(tmp_path):
    cfg = config(tmp_path)
    cfg.max_requests = 1
    run = create_run(tmp_path)
    counter = TokenCounter(None)
    metadata = initialize(run, cfg, "smoke", "warm-cache", counter)
    fixture = MockInference()

    async def execute():
        async with fixture.backend(cfg.backend) as backend:
            assert await run_trials(run, cfg, metadata, backend, counter) == "request_budget"
            with (run / "requests.jsonl").open("ab") as handle:
                handle.write(b'{"truncated"')
            cfg.max_requests = 3
            saved = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
            assert await run_trials(run, cfg, saved, backend, counter) == "complete"

    asyncio.run(execute())
    initial, preparation, repeat = read_requests(run)
    assert initial.trial.id == preparation.trial.id
    assert not initial.preparation and preparation.preparation and not repeat.preparation
    assert preparation.invocation == repeat.invocation == 2
    assert initial.content_hash == repeat.content_hash == preparation.content_hash
    summary = summarize([initial, preparation, repeat])
    assert summary["measured_trials"] == 2 and summary["preparation_attempts"] == 1
    assert summary["groups"][1]["ttft_reduction_s"]["n"] == 0


def test_cancelled_request_is_persisted_and_resumed(tmp_path):
    cfg = config(tmp_path)
    run = create_run(tmp_path)
    counter = TokenCounter(None)
    metadata = initialize(run, cfg, "smoke", "cold-prefill", counter)
    fixture = MockInference()

    async def cancel(_request):
        asyncio.current_task().cancel()
        await asyncio.sleep(0)

    async def execute():
        async with OpenAIBackend(cfg.backend, httpx.MockTransport(cancel)) as backend:
            assert await run_trials(run, cfg, metadata, backend, counter) == "interrupted"
        first, = read_requests(run)
        assert first.observation.cancelled
        async with fixture.backend(cfg.backend) as backend:
            assert await run_trials(run, cfg, metadata, backend, counter) == "complete"

    asyncio.run(execute())
    first, resumed = read_requests(run)
    assert first.trial.id == resumed.trial.id
    assert first.content_hash == resumed.content_hash
    summary = summarize([first, resumed])
    assert summary["measured_trials"] == 1 and summary["persisted_attempts"] == 2


def test_consecutive_failures_stop_dispatch_and_preserve_errors(tmp_path):
    cfg = config(tmp_path)
    cfg.repetitions = 5
    cfg.stop_after_failures = 2
    run = create_run(tmp_path)
    counter = TokenCounter(None)
    metadata = initialize(run, cfg, "smoke", "cold-prefill", counter)

    async def execute():
        async with OpenAIBackend(cfg.backend, httpx.MockTransport(
            lambda _: httpx.Response(503, text="private error")
        )) as backend:
            assert await run_trials(run, cfg, metadata, backend, counter) == "failure_limit"

    asyncio.run(execute())
    assert len(read_requests(run)) == 2
    assert all(row.observation.http_status == 503 for row in read_requests(run))
    assert "private error" not in (run / "requests.jsonl").read_text(encoding="utf-8")


def test_warns_on_server_usage_beyond_configured_capacity(tmp_path):
    cfg = config(tmp_path)
    run = create_run(tmp_path)
    counter = TokenCounter(None)
    metadata = initialize(run, cfg, "smoke", "cold-prefill", counter)
    excessive_usage = frame({"choices": [], "usage": {"prompt_tokens": 4096, "completion_tokens": 2}})

    async def execute():
        async with OpenAIBackend(cfg.backend, httpx.MockTransport(
            lambda _: reply([frame(delta(content="Test")), FINISH, excessive_usage, DONE])
        )) as backend:
            assert await run_trials(run, cfg, metadata, backend, counter) == "context_limit_exceeded"

    asyncio.run(execute())
    row, = read_requests(run)
    assert not row.observation.success and row.context_limit_exceeded
