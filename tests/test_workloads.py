import pytest

from localllmbench.benchmarks import make_plan
from localllmbench.config import BackendConfig, RunConfig, WorkloadConfig
from localllmbench.workloads import TokenCounter, build_workload


def config(**kwargs):
    return RunConfig(backend=BackendConfig(model="test", configured_context_window=4096), **kwargs)


@pytest.mark.parametrize("kind", ["prose", "code", "json", "tool-output", "mixed"])
def test_determinism_and_cold_prefixes(kind):
    cfg = config(repetitions=2, workload=WorkloadConfig(content=kind, contexts=[1024]))
    first, second = make_plan(cfg, "smoke", "cold-prefill")
    counter = TokenCounter(None)
    a = build_workload(first, cfg, counter, "fixture")
    a2 = build_workload(first, cfg, counter, "fixture")
    b = build_workload(second, cfg, counter, "fixture")
    assert a == a2
    assert a.messages[0]["content"][:24] != b.messages[0]["content"][:24]
    assert a.content_hash != b.content_hash
    assert a.estimated_input_tokens == 1024
    assert len(set(a.messages[0]["content"].splitlines())) > 5


def test_warm_cache_identical_messages():
    cfg = config()
    trials = make_plan(cfg, "smoke", "warm-cache")
    first, repeat = [build_workload(trial, cfg, TokenCounter(None), "fixture") for trial in trials]
    assert first == repeat


def test_incremental_preserves_message_prefix_and_grows_by_increment():
    cfg = config()
    initial, append = make_plan(cfg, "smoke", "incremental-prefill")
    first, follow = [build_workload(trial, cfg, TokenCounter(None), "fixture") for trial in (initial, append)]
    assert follow.messages[:len(first.messages)] == first.messages
    assert len(follow.messages) == 3
    assert follow.estimated_input_tokens - first.estimated_input_tokens == 128


def test_boundary_accounts_for_template_safety_and_output():
    cfg = config(workload=WorkloadConfig(contexts=[4096], decode_output_budgets=[1024],
                                         context_safety_margin_tokens=64))
    trial, = make_plan(cfg, "smoke", "decode")
    workload = build_workload(trial, cfg, TokenCounter(None), "fixture")
    assert trial.target_input_tokens == 4096
    assert workload.template_allowance_tokens == 32
    assert workload.input_budget_tokens == 3008
    assert workload.estimated_input_tokens + trial.max_output_tokens + 64 == 4096


def test_incremental_omits_steps_that_cannot_fit():
    cfg = config(workload=WorkloadConfig(initial_contexts=[3800], increments=[128], incremental_steps=5))
    plan = make_plan(cfg, "smoke", "incremental-prefill")
    assert [trial.target_input_tokens for trial in plan] == [3800, 3928, 4056]


def test_full_plan_adds_configured_boundary():
    cfg = RunConfig(backend=BackendConfig(configured_context_window=280_000))
    plan = make_plan(cfg, "full", "cold-prefill")
    assert max(trial.target_input_tokens for trial in plan) == 280_000


def test_requires_explicit_server_context_capacity():
    with pytest.raises(ValueError, match="configured_context_window"):
        make_plan(RunConfig(), "smoke")


def test_backend_urls_reject_embedded_secrets():
    for value in ("https://user:secret@example.com", "https://example.com/v1?key=secret"):
        with pytest.raises(ValueError) as error:
            BackendConfig(base_url=value)
        assert "secret" not in str(error.value)


def test_model_tokenizer_uses_local_file_and_ignores_truncation(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]"
    ))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer.enable_truncation(max_length=1)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    counter = TokenCounter(path)
    assert counter.count("hello world") == 2
    assert len(counter.fingerprint) == 64
    assert counter.name == "local_tokenizer_plus_template_allowance"
