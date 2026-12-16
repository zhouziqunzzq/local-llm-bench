"""OpenAI-compatible Chat Completions backend and model discovery."""
import asyncio
from datetime import UTC, datetime
from time import perf_counter

import httpx

from ..config import BackendConfig
from ..metrics import derive_rates
from ..schemas import Observation
from ..streaming import StreamError, StreamMetrics, sse_data


class BackendError(RuntimeError):
    """A safe error suitable for the command line."""


class OpenAIBackend:
    def __init__(self, config: BackendConfig, transport: httpx.AsyncBaseTransport | None = None):
        self.config = config
        key = config.api_key()
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        timeout = httpx.Timeout(config.read_timeout_s, connect=config.connect_timeout_s)
        self.client = httpx.AsyncClient(base_url=config.base_url + "/", headers=headers,
                                        timeout=timeout, transport=transport, trust_env=False)

    async def __aenter__(self):
        await self.client.__aenter__()
        return self

    async def __aexit__(self, *args):
        return await self.client.__aexit__(*args)

    async def discover(self) -> list[str]:
        try:
            async with asyncio.timeout(self.config.request_timeout_s):
                response = await self.client.get("models")
                response.raise_for_status()
                body = response.json()
        except httpx.HTTPStatusError as error:
            raise BackendError(f"Model discovery returned HTTP {error.response.status_code}.") from None
        except (TimeoutError, httpx.TimeoutException):
            raise BackendError("Model discovery timed out.") from None
        except httpx.HTTPError:
            raise BackendError("Could not reach the models route. Check the base URL and server.") from None
        except ValueError:
            raise BackendError("Models route did not return valid JSON.") from None
        if not isinstance(body, dict) or not isinstance(body.get("data"), list):
            raise BackendError("Models route did not return an OpenAI-compatible model list.")
        identifiers = [item.get("id") for item in body["data"] if isinstance(item, dict)]
        if len(identifiers) != len(body["data"]) or any(
            not isinstance(item, str) or not item for item in identifiers
        ):
            raise BackendError("Models route returned an invalid model ID.")
        return sorted(set(identifiers))

    async def complete(self, messages: list[dict[str, str]], max_output_tokens: int,
                       deadline_s: float | None = None, *,
                       visible_parts: list[str] | None = None) -> Observation:
        if not self.config.model:
            raise BackendError("Select an exact model ID before running completions.")
        payload = {
            "model": self.config.model, "messages": messages,
            self.config.output_limit_field: max_output_tokens,
            "temperature": self.config.temperature, "stream": True,
        }
        if self.config.include_usage:
            payload["stream_options"] = {"include_usage": True}
        if self.config.reasoning_effort is not None:
            payload["reasoning_effort"] = self.config.reasoning_effort
        if self.config.top_p is not None:
            payload["top_p"] = self.config.top_p
        result = Observation(started_at=datetime.now(UTC).isoformat(), duration_s=0)
        metrics = StreamMetrics(result, visible_parts)
        start = perf_counter()
        request_timeout = self.config.request_timeout_s
        if deadline_s is not None:
            request_timeout = min(request_timeout, max(0, deadline_s - start))
        try:
            async with asyncio.timeout(request_timeout):
                async with self.client.stream("POST", "chat/completions", json=payload) as response:
                    result.http_status = response.status_code
                    response.raise_for_status()
                    media_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                    if media_type != "text/event-stream":
                        raise StreamError("invalid_stream", "Expected a text/event-stream response.")
                    async for data in sse_data(response.aiter_lines()):
                        metrics.accept(data, perf_counter() - start)
                        if result.done_event:
                            break
                    metrics.validate_end()
            result.success = True
        except asyncio.CancelledError:
            result.cancelled = True
            result.error_type = "cancelled"
            result.error_message = "Request cancelled by the benchmark client."
        except (TimeoutError, httpx.TimeoutException) as error:
            result.error_type = "timeout"
            result.error_message = "Request exceeded a configured timeout."
            if isinstance(error, httpx.ConnectTimeout):
                result.timeout_stage = "connect"
            elif isinstance(error, httpx.WriteTimeout):
                result.timeout_stage = "write"
            elif isinstance(error, httpx.PoolTimeout):
                result.timeout_stage = "pool"
            elif result.http_status is None:
                result.timeout_stage = "response_headers"
            else:
                result.timeout_stage = "before_generation" if result.ttft_s is None else "streaming"
        except httpx.HTTPStatusError:
            result.error_type = "http_error"
            result.error_message = f"Completions route returned HTTP {result.http_status}."
        except httpx.HTTPError:
            result.unexpected_stream_end = result.http_status == 200 and not result.done_event
            result.error_type = "transport_error"
            result.error_message = "HTTP transport failed before the stream completed."
        except StreamError as error:
            result.error_type = error.kind
            result.error_message = str(error)
        result.duration_s = perf_counter() - start
        derive_rates(result)
        return result
