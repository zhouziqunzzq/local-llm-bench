import asyncio
import json

import httpx
import pytest

from localllmbench.backends.openai import BackendError, OpenAIBackend
from localllmbench.config import BackendConfig


def delta(**values):
    return {"choices": [{"delta": values}]}


def frame(data):
    payload = json.dumps(data) if not isinstance(data, str) else data
    return f"data: {payload}\r\n\r\n".encode()


class Events(httpx.AsyncByteStream):
    def __init__(self, events, delay=0.002, failure=None):
        self.events = events
        self.delay = delay
        self.failure = failure

    async def __aiter__(self):
        for event in self.events:
            await asyncio.sleep(self.delay)
            yield event
        if self.failure:
            raise self.failure


FINISH = frame({"choices": [{"delta": {}, "finish_reason": "stop"}]})
DONE = frame("[DONE]")


def reply(events, **kwargs):
    return httpx.Response(200, headers={"content-type": "text/event-stream; charset=utf-8"},
                          stream=Events(events, **kwargs))


def complete(handler, **config):
    async def execute():
        async with OpenAIBackend(BackendConfig(model="local-id", **config),
                                 httpx.MockTransport(handler)) as backend:
            return await backend.complete([{"role": "user", "content": "Hello"}], 16)
    return asyncio.run(execute())


def test_frames_usage_reasoning_visible_and_batching():
    def handler(request):
        assert request.url.path == "/inference/v1/chat/completions"
        payload = json.loads(request.content)
        assert payload["stream_options"] == {"include_usage": True}
        assert payload["max_tokens"] == 16
        assert "configured_context_window" not in payload
        usage = {"choices": [], "usage": {
            "prompt_tokens": 240, "completion_tokens": 10,
            "prompt_tokens_details": {"cached_tokens": 40},
            "completion_tokens_details": {"reasoning_tokens": 4},
        }}
        return reply([
            b": heartbeat\r\n\r\n", frame(delta(role="assistant", content="")), frame(delta()),
            b'data: {"choices": [\r\ndata: {"delta": {"reasoning_content": "I think"}}]}\r\n\r\n',
            frame(delta(content="This is multiple words.")), FINISH, frame(usage), DONE,
        ], delay=0.055)

    result = complete(handler)
    assert result.success and result.done_event and result.finish_reason == "stop"
    assert 0 < result.first_event_s < result.ttft_s == result.first_reasoning_s < result.first_visible_s
    assert len(result.chunk_intervals_s) == 6
    assert (result.server_input_tokens, result.cached_input_tokens, result.uncached_input_tokens) == (240, 40, 200)
    assert (result.generated_tokens, result.reasoning_tokens) == (10, 4)
    assert result.decode_tokens_s == pytest.approx(9 / (result.last_generated_s - result.ttft_s))
    assert result.effective_input_tokens_s == pytest.approx(200 / result.ttft_s)
    assert result.end_to_end_output_tokens_s == pytest.approx(10 / result.duration_s)
    assert result.native_prefill_tokens_s is None
    assert result.decode_sample == "brief"


def test_tool_call_metadata_does_not_count_as_generation():
    result = complete(lambda _: reply([
        frame(delta(tool_calls=[{"index": 0, "id": "call_a", "type": "function"}])),
        frame(delta(tool_calls=[{"index": 0, "function": {"name": "audit"}}])),
        FINISH, DONE,
    ]))
    assert result.success
    assert result.first_event_s < result.ttft_s
    assert result.first_visible_s is None
    assert result.decode_tokens_s is None


def test_missing_usage_stays_unknown():
    def handler(request):
        payload = json.loads(request.content)
        assert "stream_options" not in payload
        assert payload["max_completion_tokens"] == 16
        return reply([frame(delta(content="Content")), FINISH, DONE])

    result = complete(handler, include_usage=False, output_limit_field="max_completion_tokens")
    assert result.success
    assert result.cached_input_tokens is None
    assert result.effective_input_tokens_s is None
    assert result.generated_tokens is None
    assert result.decode_tokens_s is None


@pytest.mark.parametrize("end", [[], [FINISH], [DONE], [FINISH, b"data: [DONE]\r\n"]])
def test_interrupted_stream_preserves_first_generated_time(end):
    result = complete(lambda _: reply([frame(delta(content="Partial"))] + end))
    assert result.ttft_s > 0
    assert not result.success
    assert result.unexpected_stream_end
    assert result.error_type == "interrupted_stream"


@pytest.mark.parametrize("source, kind", [
    (lambda: reply([frame("{bad")]), "invalid_stream"),
    (lambda: reply([frame({"choices": "bad"})]), "invalid_stream"),
    (lambda: reply([frame(delta(role="assistant")), FINISH, DONE]), "no_generated_content"),
    (lambda: httpx.Response(200, json={"secret": "do not print"}), "invalid_stream"),
    (lambda: httpx.Response(401, text="Bearer private"), "http_error"),
    (lambda: reply([frame({"error": {"code": "oom", "message": "do not print"}})]), "out_of_memory"),
])
def test_invalid_responses_have_safe_error_messages(source, kind):
    result = complete(lambda _: source())
    assert not result.success and result.error_type == kind
    assert "private" not in result.error_message and "do not print" not in result.error_message


@pytest.mark.parametrize("error, stage", [
    (httpx.ConnectTimeout("private URL"), "connect"), (httpx.ReadTimeout("private URL"), "response_headers"),
])
def test_httpx_timeout_before_headers(error, stage):
    def handler(_):
        raise error
    result = complete(handler)
    assert result.error_type == "timeout"
    assert result.timeout_stage == stage
    assert "private" not in result.error_message


def test_read_timeout_before_generation():
    result = complete(lambda _: reply([frame(delta(role="assistant"))], failure=httpx.ReadTimeout("secret")))
    assert result.error_type == "timeout"
    assert result.timeout_stage == "before_generation"
    assert result.first_event_s is not None


def test_wall_clock_deadline_bounds_stream():
    result = complete(lambda _: reply([frame(delta(content="Hi")), FINISH, DONE], delay=0.3),
                      request_timeout_s=0.03)
    assert result.error_type == "timeout"
    assert result.timeout_stage == "before_generation"


def test_discovery_uses_models_route_and_key(monkeypatch):
    monkeypatch.setenv("LLMB_TEST_TOKEN", "fixture-secret")

    def handler(request):
        assert request.method == "GET"
        assert request.url.path == "/inference/v1/models"
        assert request.headers["Authorization"] == "Bearer fixture-secret"
        return httpx.Response(200, json={"data": [{"id": "b"}, {"id": "a"}]})

    async def discover():
        async with OpenAIBackend(BackendConfig(api_key_env="LLMB_TEST_TOKEN"),
                                 httpx.MockTransport(handler)) as backend:
            return await backend.discover()

    assert asyncio.run(discover()) == ["a", "b"]


def test_invalid_models_response():
    async def discover():
        async with OpenAIBackend(BackendConfig(), httpx.MockTransport(
            lambda _: httpx.Response(200, json={"data": [{"model": "a"}]})
        )) as backend:
            return await backend.discover()
    with pytest.raises(BackendError, match="invalid model ID"):
        asyncio.run(discover())


def test_reasoning_visible_and_refusal_event_roles():
    result = complete(lambda request: reply([
        frame(delta(role="assistant")), frame(delta(reasoning_content="analysis")),
        frame(delta(refusal="refusal")), frame(delta(content="answer")), FINISH, DONE,
    ]))
    assert result.success
    assert result.first_generated_kind == "reasoning"
    assert result.first_event_s < result.first_reasoning_s == result.ttft_s
    assert result.first_reasoning_s < result.first_refusal_s < result.first_visible_s
    assert (result.generated_events, result.reasoning_events, result.refusal_events, result.visible_events) == (3, 1, 1, 1)


def test_reasoning_override_is_sent_only_when_configured():
    def handler(request):
        assert json.loads(request.content)["reasoning_effort"] == "none"
        return reply([frame(delta(content="answer")), FINISH, DONE])
    assert complete(handler, reasoning_effort="none").first_generated_kind == "visible"


def test_buffered_event_burst_does_not_become_a_decode_rate():
    from localllmbench.metrics import derive_rates
    from localllmbench.schemas import Observation

    result = Observation(started_at="2026-01-01T00:00:00+00:00", duration_s=3, success=True,
                         ttft_s=2.90, last_generated_s=2.90006, generated_tokens=4, generated_events=4)
    derive_rates(result)
    assert result.decode_sample == "burst"
    assert result.decode_window_s == pytest.approx(0.00006)
    assert result.decode_tokens_s is None
    assert result.end_to_end_output_tokens_s == pytest.approx(4 / 3)
