"""OpenAI-style SSE framing and token-bearing event classification."""
import json
from collections.abc import AsyncIterable, AsyncIterator

from .schemas import Observation


class StreamError(ValueError):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


async def sse_data(lines: AsyncIterable[str]) -> AsyncIterator[str]:
    fields: list[str] = []
    async for line in lines:
        if not line:
            if fields:
                yield "\n".join(fields)
                fields.clear()
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        if field == "data":
            fields.append(value.removeprefix(" "))
    # A partial event at EOF is not dispatched by SSE.


def _object(value: object) -> dict:
    if not isinstance(value, dict):
        raise StreamError("invalid_stream", "Expected a JSON object in stream data.")
    return value


def _count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def _tool_output(delta: dict) -> bool:
    calls = delta.get("tool_calls") or []
    if not isinstance(calls, list):
        raise StreamError("invalid_stream", "Invalid tool-call delta.")
    functions = [_object(call).get("function") for call in calls]
    if delta.get("function_call") is not None:
        functions.append(delta["function_call"])
    return any(
        _text(function.get("arguments")) or _text(function.get("name"))
        for function in map(_object, (item for item in functions if item is not None))
    )


class StreamMetrics:
    def __init__(self, result: Observation, visible_parts: list[str] | None = None):
        self.result = result
        self.visible_parts = visible_parts
        result.generated_events = 0
        result.reasoning_events = 0
        result.visible_events = 0
        result.refusal_events = 0
        self.previous_event_s: float | None = None
        self.finish_seen = False

    def accept(self, data: str, elapsed_s: float) -> None:
        result = self.result
        if result.first_event_s is None:
            result.first_event_s = elapsed_s
        if self.previous_event_s is not None:
            result.chunk_intervals_s.append(elapsed_s - self.previous_event_s)
        self.previous_event_s = elapsed_s
        if data.strip() == "[DONE]":
            result.done_event = True
            return
        try:
            chunk = _object(json.loads(data))
        except json.JSONDecodeError:
            raise StreamError("invalid_stream", "Stream data contained invalid JSON.") from None
        if chunk.get("error") is not None:
            error = chunk["error"]
            code = error.get("code") if isinstance(error, dict) else None
            kind = "out_of_memory" if code in ("out_of_memory", "oom") else "backend_stream_error"
            raise StreamError(kind, "Backend returned an error event.")
        choices = chunk.get("choices")
        usage = chunk.get("usage")
        if usage is not None:
            self._usage(_object(usage))
        if choices is None and usage is not None:
            return
        if not isinstance(choices, list) or len(choices) > 1:
            raise StreamError("invalid_stream", "Expected a single-choice Chat Completions stream.")
        if not choices:
            return
        choice = _object(choices[0])
        finish = choice.get("finish_reason")
        if finish is not None:
            if not _text(finish):
                raise StreamError("invalid_stream", "Invalid finish reason.")
            self.finish_seen = True
            known = ("stop", "length", "tool_calls", "function_call", "content_filter")
            result.finish_reason = finish if finish in known else "other"
        delta = _object(choice.get("delta", {}))
        reasoning = _text(delta.get("reasoning_content")) or _text(delta.get("reasoning"))
        visible = _text(delta.get("content"))
        refusal = _text(delta.get("refusal"))
        tool = _tool_output(delta)
        if reasoning:
            result.reasoning_events += 1
            if result.first_reasoning_s is None:
                result.first_reasoning_s = elapsed_s
        if visible:
            result.visible_events += 1
            if self.visible_parts is not None:
                self.visible_parts.append(delta["content"])
            if result.first_visible_s is None:
                result.first_visible_s = elapsed_s
        if refusal:
            result.refusal_events += 1
            if result.first_refusal_s is None:
                result.first_refusal_s = elapsed_s
        kinds = [name for active, name in ((reasoning, "reasoning"), (visible, "visible"),
                                          (refusal, "refusal"), (tool, "tool")) if active]
        if kinds:
            result.generated_events += 1
            if result.ttft_s is None:
                result.ttft_s = elapsed_s
                result.first_generated_kind = kinds[0] if len(kinds) == 1 else "mixed"
            result.last_generated_s = elapsed_s

    def _usage(self, usage: dict) -> None:
        result = self.result
        prompt = usage.get("prompt_tokens_details")
        completion = usage.get("completion_tokens_details")
        fields = {
            "server_input_tokens": usage.get("prompt_tokens"),
            "generated_tokens": usage.get("completion_tokens"),
            "cached_input_tokens": prompt.get("cached_tokens") if isinstance(prompt, dict) else None,
            "reasoning_tokens": completion.get("reasoning_tokens") if isinstance(completion, dict) else None,
        }
        for field, value in fields.items():
            if (count := _count(value)) is not None:
                setattr(result, field, count)

    def validate_end(self) -> None:
        result = self.result
        if not result.done_event or not self.finish_seen:
            result.unexpected_stream_end = True
            raise StreamError("interrupted_stream", "Stream ended without a finish reason and SSE terminator.")
        if result.ttft_s is None:
            raise StreamError("no_generated_content", "Stream completed without a generated content event.")
        if result.finish_reason == "content_filter":
            raise StreamError("content_filtered", "Backend filtered the generated output.")
        if result.finish_reason == "other":
            raise StreamError("unknown_finish_reason", "Backend returned an unrecognized finish reason.")
