"""Baseline guarantees for paired prompts and conversation history."""
import asyncio
import json
from pathlib import Path
from time import perf_counter

import httpx
import yaml

from localllmbench.backends.openai import OpenAIBackend
from localllmbench.baseline import Campaign, Conversation, append_turn, make_trial
from localllmbench.config import BackendConfig, RunConfig
from localllmbench.qualification import Capture
from localllmbench.schemas import Observation, RequestResult
from localllmbench.workloads import TokenCounter, message_hash


def test_frozen_plan_covers_all_requested_cases():
    manifest = yaml.safe_load(Path("configs/desktop-baseline-v1-frozen.yaml").read_text())
    e = manifest["experiments"]
    sizes = {8192, 16384, 32768, 65536, 131072, 196608, 245760}
    sequences = [tuple(b["contexts"]) for b in e["context_scaling"]["blocks"]]
    assert len(set(sequences)) == 3
    assert all(len(s) == 7 and set(s) == sizes for s in sequences)
    assert sum(len(s) * 2 for s in sequences) == 42
    b = e["incremental_prefill"]
    assert len(b["initial_contexts"]) * len(b["sequence_seeds"]) * (1 + b["subsequent_turns"]) == 48
    c = e["sustained_decode"]
    assert len(c["contexts"]) * len(c["trial_seeds"]) == 15
    d = e["multi_session_retention"]
    assert sum(d["session_counts"]) * (d["rounds_after_initial"] + 1) == 60


def test_append_uses_real_visible_answer_and_preserves_rendered_prefix():
    class ChatCounter:
        def rendered_ids(self, messages):
            return list(("".join(f"<{m['role']}>{m['content']}|" for m in messages) + "<assistant>").encode())

        def count_messages(self, messages, _allowance):
            return len(self.rendered_ids(messages))

    counter = ChatCounter()
    original = [{"role": "user", "content": "hello"}]
    before_count = len(counter.rendered_ids(original))
    parent = make_trial("incremental", "B/test", "initial", 4, before_count, 64, 1)
    row = RequestResult(trial=parent, invocation=1, content_hash=message_hash(original),
                        observation=Observation(started_at="2026-01-01", duration_s=1))
    child = make_trial("incremental", "B/test", "append", 4, before_count + 1024, 64, 1, 1)
    payload = append_turn(child, counter, Conversation(original, "prior answer", row), "fixture")
    assert payload.estimated_appended_tokens == 1024
    assert payload.shared_rendered_prefix_tokens == before_count
    assert payload.messages[:len(original)] == original
    assert payload.messages[1] == {"role": "assistant", "content": "prior answer"}


def test_only_a_verified_cold_attempt_can_seed_a_warm_pair(tmp_path):
    packets = []

    class Backend:
        async def complete(self, messages, cap, deadline, **kwargs):
            packets.append(messages)
            return Observation(started_at="2026-01-01", duration_s=1, success=True,
                               server_input_tokens=512, cached_input_tokens=(3, 0, 511)[len(packets) - 1],
                               generated_tokens=cap)

    counter = TokenCounter(None)
    config = RunConfig(backend=BackendConfig(model="fixture", configured_context_window=262144))
    manifest = {"namespace": "fixture", "limits": {"maximum_requests": 3, "cold_attempts_per_pair": 2}}
    campaign = Campaign(tmp_path, config, manifest, counter, Capture(), Backend(), perf_counter() + 60, None, {})
    asyncio.run(campaign.scaling({"output_cap": 64, "blocks": [{"seed": 123, "contexts": [512]}]}))
    assert len(packets) == 3 and packets[0] != packets[1] and packets[1] == packets[2]
    rows = [json.loads(line) for line in (tmp_path / "requests.jsonl").read_text().splitlines()]
    assert [row["measured"] for row in rows] == [False, True, True]


def test_backend_can_collect_assistant_text_without_changing_usage():
    def serve(request):
        event = {"choices": [{"delta": {"reasoning_content": "not part of answer", "content": "real answer"},
                               "finish_reason": "stop"}], "usage": {"prompt_tokens": 18, "completion_tokens": 2}}
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                              text="data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n")

    async def run():
        parts = []
        async with OpenAIBackend(BackendConfig(model="fixture"), httpx.MockTransport(serve)) as backend:
            r = await backend.complete([{"role": "user", "content": "hello"}], 4, visible_parts=parts)
        return r, parts

    result, parts = asyncio.run(run())
    assert parts == ["real answer"]
    assert result.success and result.server_input_tokens == 18 and result.generated_tokens == 2
