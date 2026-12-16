"""Regression checks for sizing, provenance, and validation artifacts."""
import asyncio
import json

import pytest

from localllmbench.benchmarks import make_plan
from localllmbench.calibration import Calibration, fit_correction
from localllmbench.config import BackendConfig, RunConfig, WorkloadConfig
from localllmbench.validation import validate
from localllmbench.workloads import TokenCounter, build_workload, load_calibration


def configuration(**kwargs):
    return RunConfig(
        backend=BackendConfig(model="calibration-fixture", configured_context_window=32768),
        **kwargs,
    )


def test_affine_fit_recovers_scale_and_append_overhead():
    fit = fit_correction([(100, 90), (200, 165), (400, 315)], [(100, 67), (200, 142)])
    assert fit.scale == pytest.approx(0.75)
    assert fit.bias == pytest.approx(15)
    assert fit.append_bias == pytest.approx(-8)
    assert fit.estimate(700, 2) == 524
    with pytest.raises(ValueError, match="distinct input sizes"):
        fit_correction([(100, 90), (100, 92)], [])


def test_calibrated_increment_keeps_prefix_and_separates_sizing_fields():
    config = configuration(workload=WorkloadConfig(content="mixed", initial_contexts=[1024],
                                                   increments=[512], incremental_steps=2))
    counter = TokenCounter(None)
    fit = fit_correction([(100, 80), (600, 480)], [(100, 60)])
    correction = Calibration(source=counter.calibration_source(config), corrections={"mixed": fit})
    plan = make_plan(config, "smoke", "incremental-prefill")
    a, b, c = (build_workload(trial, config, counter, "fixture", correction) for trial in plan)
    assert b.messages[:len(a.messages)] == a.messages
    assert c.messages[:len(b.messages)] == b.messages
    assert b.previous_content_hash == a.content_hash and c.previous_content_hash == b.content_hash
    assert a.uncalibrated_input_tokens > a.estimated_input_tokens == 1024
    assert b.estimated_appended_tokens == c.estimated_appended_tokens == 512


def test_calibration_detects_provenance_changes(tmp_path):
    path = tmp_path / "calibration.json"
    config = configuration(workload=WorkloadConfig(calibration_file=path))
    counter = TokenCounter.from_config(config)
    calibration = Calibration(source=counter.calibration_source(config), corrections={})
    path.write_text(calibration.model_dump_json(), encoding="utf-8")
    assert load_calibration(config, counter) == calibration
    config.backend.reasoning_effort = "low"
    with pytest.raises(ValueError, match="provenance"):
        load_calibration(config, counter)


def test_template_count_uses_generation_prefix_and_turn_structure(tmp_path):
    pytest.importorskip("jinja2")
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {"[UNK]": 0, "user": 1, "assistant": 2, "hello": 3, "world": 4, "think": 5}, unk_token="[UNK]"
    ))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    template = tmp_path / "chat.jinja"
    template.write_text(
        "{% for m in messages %}{{ m.role }} "
        "{% generation %}{{ m.content }} {% endgeneration %}{% endfor %}"
        "{% if add_generation_prompt %}assistant {% if enable_thinking != false %}think{% endif %}{% endif %}",
        encoding="utf-8",
    )
    messages = [{"role": "user", "content": "hello world"}]
    assert TokenCounter(path, template).count_messages(messages, 99) == 5
    off = TokenCounter(path, template, "none")
    assert off.count_messages(messages, 99) == 4
    assert len(off.template_fingerprint) == 64
    with pytest.raises(ValueError, match="requires tokenizer"):
        TokenCounter(None, template)


def test_dynamic_fit_rejects_template_that_drops_content(tmp_path):
    pytest.importorskip("jinja2")
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    filename = tmp_path / "tokenizer.json"
    tokenizer.save(str(filename))
    template = tmp_path / "constant.jinja"
    template.write_text("constant", encoding="utf-8")
    config = configuration(workload=WorkloadConfig(tokenizer_file=filename, chat_template_file=template))
    trial, = make_plan(config, "smoke", "cold-prefill")
    with pytest.raises(ValueError, match="did not reach"):
        build_workload(trial, config, TokenCounter.from_config(config), "fixture")


def test_bounded_validation_collects_independent_usage_and_cache_evidence(tmp_path, monkeypatch):
    from localllmbench import validation
    from localllmbench.schemas import Observation

    class SyntheticBackend:
        def __init__(self, config):
            self.config = config
            self.previous_messages = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def complete(self, messages, max_output_tokens, deadline_s):
            def count(items):
                return sum((len(message["content"]) + 3) // 4 + 6 for message in items)

            cached = 0
            if messages == self.previous_messages:
                cached = count(messages) - 1
            elif self.previous_messages and messages[:len(self.previous_messages)] == self.previous_messages:
                cached = count(self.previous_messages) - 2
            self.previous_messages = messages
            return Observation(
                started_at="2026-01-01T00:00:00+00:00", duration_s=1, success=True,
                server_input_tokens=count(messages), cached_input_tokens=cached,
                generated_tokens=max_output_tokens, ttft_s=0.1,
            )

    monkeypatch.setattr(validation, "OpenAIBackend", SyntheticBackend)
    config = configuration(output_dir=tmp_path, telemetry=False)
    run, status = asyncio.run(validate(config))
    assert status == "complete"
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["requests"] == 50
    assert summary["before"]["with_usage"] == summary["after"]["with_usage"] == 20
    assert summary["before"]["mean_absolute_target_error"] > 100
    assert summary["after"]["mean_absolute_target_error"] <= 1
    rows = [json.loads(line) for line in (run / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
    append = [row for row in rows if row["stage"] == "verify-incremental" and row["trial"]["step"]]
    assert len(append) == 2
    assert all(row["prefix_verified"] and row["cache_status"] == "observed-hit" for row in append)
    assert all(abs(row["server_appended_tokens"] - 512) <= 1 for row in append)
    initial, repeat = (row for row in rows if row["stage"] in {"warm-initial", "warm-repeat"})
    assert initial["content_hash"] == repeat["content_hash"]
    assert repeat["cache_status"] == "observed-hit"
    assert rows[-1]["observation"]["generated_tokens"] == 512
    assert (run / "calibration.json").exists()
