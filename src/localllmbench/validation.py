"""Bounded sizing and streaming checks, separate from the benchmark profiles."""
import asyncio
import csv
import io
import json
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import fmean
from time import perf_counter

import yaml

from .backends.openai import OpenAIBackend
from .benchmarks import WORKLOAD_VERSION
from .calibration import Calibration, fit_correction
from .config import Benchmark, Content, RunConfig
from .persistence import append_line, atomic_write, create_run, write_json
from .runner import observe_workload, record_append_delta
from .schemas import RequestResult, Trial
from .telemetry import hardware, sample_telemetry
from .workloads import TokenCounter, Workload, build_workload, message_hash

CONTENTS: tuple[Content, ...] = ("prose", "code", "json", "tool-output", "mixed")
TARGETS = (256, 1024, 4096, 8192)


@dataclass
class Check:
    stage: str
    row: RequestResult
    candidate_input_tokens: int
    reasoning_effort: str | None
    prefix_verified: bool | None
    server_appended_tokens: int | None


def _trial(stage: str, content: Content, size: int, seed: int, *,
           benchmark: Benchmark = "cold-prefill", output: int = 4,
           step: int = 0, increment: int | None = None) -> Trial:
    series = f"{stage}/{content}/{size}/{output}"
    return Trial(id=f"{series}/{step}", series=series, benchmark=benchmark, repetition=0, step=step,
                 condition="append" if increment and step else "initial" if increment else stage,
                 target_input_tokens=size + step * (increment or 0), max_output_tokens=output,
                 generation_seed=seed, content_type=content, increment_tokens=increment)


def _accuracy(checks: list[Check], stage: str, content: Content | None = None) -> dict:
    selected = [check.row for check in checks if check.stage == stage
                and (content is None or check.row.trial.content_type == content)]
    pairs = [(row.trial.target_input_tokens, row.observation.server_input_tokens,
              row.estimated_input_tokens) for row in selected if row.observation.server_input_tokens is not None]
    return {
        "requests": len(selected),
        "with_usage": len(pairs),
        "mean_absolute_target_error": fmean(abs(target - actual) for target, actual, _ in pairs) if pairs else None,
        "mean_absolute_percent_target_error": fmean(
            100 * abs(target - actual) / target for target, actual, _ in pairs
        ) if pairs else None,
        "max_absolute_target_error": max((abs(target - actual) for target, actual, _ in pairs), default=None),
        "mean_absolute_local_estimate_error": fmean(
            abs(estimated - actual) for _, actual, estimated in pairs
        ) if pairs else None,
    }


def _fit(checks: list[Check], source: dict) -> Calibration | None:
    initial = {kind: [(check.candidate_input_tokens, check.row.observation.server_input_tokens)
                      for check in checks if check.stage == "before" and check.row.trial.content_type == kind
                      and check.row.observation.server_input_tokens is not None] for kind in CONTENTS}
    turns = [check for check in checks if check.stage == "fit-incremental"]
    deltas = [(current.candidate_input_tokens - previous.candidate_input_tokens, current.server_appended_tokens)
              for previous, current in zip(turns, turns[1:]) if current.server_appended_tokens is not None]
    if all(len(samples) == len(TARGETS) for samples in initial.values()) and len(deltas) == 2:
        if (source["method"] == "local_tokenizer_and_chat_template"
                and all(x == y for samples in initial.values() for x, y in samples)
                and all(x == y for x, y in deltas)):
            return None
    return Calibration(
        source=source,
        corrections={kind: fit_correction(samples, deltas if kind == "mixed" else [])
                     for kind, samples in initial.items()},
    )


def _save_summary(run: Path, checks: list[Check], status: str, counting: str | None) -> None:
    write_json(run / "summary.json", {
        "status": status, "counting": counting, "requests": len(checks),
        "successes": sum(check.row.observation.success for check in checks),
        "before": _accuracy(checks, "before"), "after": _accuracy(checks, "after"),
        "by_content": {content: {stage: _accuracy(checks, stage, content) for stage in ("before", "after")}
                       for content in CONTENTS},
    })
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(("stage", "content", "step", "target_tokens", "local_estimate", "candidate_estimate",
                     "server_input", "server_appended", "estimated_appended", "previous_prefix_matches",
                     "cached_input", "cache_status", "generated", "reasoning_tokens", "first_kind",
                     "first_event_s", "ttft_s", "first_reasoning_s", "first_visible_s", "decode_tokens_s",
                     "decode_window_s", "decode_sample",
                     "generated_events", "reasoning_events", "visible_events", "duration_s",
                     "reasoning_effort", "finish_reason", "success", "http_status", "error_type"))
    for check in checks:
        row = check.row
        o = row.observation
        writer.writerow((check.stage, row.trial.content_type, row.trial.step, row.trial.target_input_tokens,
                         row.estimated_input_tokens, check.candidate_input_tokens, o.server_input_tokens,
                         check.server_appended_tokens, row.estimated_appended_tokens, check.prefix_verified,
                         o.cached_input_tokens, row.cache_status, o.generated_tokens, o.reasoning_tokens,
                         o.first_generated_kind, o.first_event_s, o.ttft_s, o.first_reasoning_s, o.first_visible_s,
                         o.decode_tokens_s, o.decode_window_s, o.decode_sample,
                         o.generated_events, o.reasoning_events, o.visible_events, o.duration_s,
                         check.reasoning_effort, o.finish_reason, o.success, o.http_status, o.error_type))
    atomic_write(run / "measurements.csv", output.getvalue())


async def validate(config: RunConfig) -> tuple[Path, str]:
    if (config.backend.configured_context_window or 0) < max(TARGETS) + 4 + config.workload.context_safety_margin_tokens:
        raise ValueError("Validation requires space for 8,192 input tokens plus output and safety margin.")
    candidate = TokenCounter.from_config(config)
    heuristic = TokenCounter(None)
    run = create_run(config.output_dir)
    print(f"Validation directory: {run}", flush=True)
    settings = config.model_dump(mode="json")
    for key in ("tokenizer_file", "chat_template_file", "calibration_file"):
        if (asset := getattr(config.workload, key)) is not None:
            settings["workload"][key] = asset.as_posix()
    atomic_write(run / "config.yaml", yaml.safe_dump(settings, sort_keys=False))
    metadata = {
        "kind": "instrumentation-validation", "status": "running", "namespace": run.name,
        "benchmark_version": version("localllmbench"), "workload_version": WORKLOAD_VERSION,
        "benchmark_host": hardware(config.machine_label, config.gpu_model),
        "candidate_source": candidate.calibration_source(config),
        "backend": config.backend.model_dump(mode="json"), "started_at": datetime.now(UTC).isoformat(),
    }
    write_json(run / "metadata.json", metadata)
    (run / "requests.jsonl").touch()
    (run / "telemetry.jsonl").touch()
    start = perf_counter()
    deadline = start + min(config.max_duration_s, 1200)
    telemetry = (asyncio.create_task(sample_telemetry(run / "telemetry.jsonl", 1, start,
                                                     config.telemetry_interval_s)) if config.telemetry else None)
    checks: list[Check] = []
    calibration = None
    counting = None
    status = "incomplete"
    failures = 0

    async def measure(stage: str, trial: Trial, backend: OpenAIBackend, counter: TokenCounter,
                      correction: Calibration | None = None, previous: Check | None = None,
                      workload: Workload | None = None) -> Check:
        nonlocal failures
        if len(checks) >= config.max_requests or perf_counter() >= deadline:
            raise RuntimeError("Validation request or duration budget reached.")
        workload = workload or build_workload(trial, config, counter, run.name, correction)
        local_counter = candidate if backend.config.reasoning_effort == config.backend.reasoning_effort else counter
        local_candidate = local_counter.count_messages(workload.messages,
                                                        config.workload.chat_template_overhead_tokens)
        row = await observe_workload(backend, config, trial, workload, 1, False, deadline)
        prefix_verified = None if previous is None else record_append_delta(row, previous.row)
        server_appended = row.reported_appended_tokens
        check = Check(stage, row, local_candidate, backend.config.reasoning_effort, prefix_verified, server_appended)
        checks.append(check)
        append_line(run / "requests.jsonl", json.dumps(row.model_dump(mode="json") | {
                "stage": stage, "candidate_input_tokens": local_candidate,
                "reasoning_effort": check.reasoning_effort, "prefix_verified": prefix_verified,
                "server_appended_tokens": server_appended,
            }, allow_nan=False))
        observation = row.observation
        print(f"{trial.id}: input={observation.server_input_tokens} "
              f"{'ok' if observation.success else observation.error_type}", file=sys.stderr, flush=True)
        if observation.cancelled:
            raise asyncio.CancelledError
        failures = 0 if observation.success else failures + 1
        if row.context_limit_exceeded or failures >= config.stop_after_failures:
            raise RuntimeError("Validation stopped after a context overrun or consecutive failures.")
        return check

    async def incremental(phase: str, backend: OpenAIBackend, counter: TokenCounter,
                          correction: Calibration | None = None):
        previous = None
        for step in range(3):
            trial = _trial(phase, "mixed", 1024, config.workload.seed,
                           benchmark="incremental-prefill", step=step, increment=512)
            previous = await measure(phase, trial, backend, counter, correction, previous)

    seed = config.workload.seed
    try:
        async with OpenAIBackend(config.backend) as backend:
            for kind in CONTENTS:
                for size in TARGETS:
                    await measure("before", _trial("before", kind, size, seed), backend, heuristic)
            await incremental("fit-incremental", backend, heuristic)
            calibration = _fit(checks, candidate.calibration_source(config))
            counting = candidate.name if calibration is None else f"{candidate.name} + empirical correction"
            if calibration is not None:
                write_json(run / "calibration.json", calibration.model_dump())
            for kind in CONTENTS:
                for size in TARGETS:
                    await measure("after", _trial("after", kind, size, seed), backend, candidate, calibration)
            await incremental("verify-incremental", backend, candidate, calibration)
            cold = _trial("warm-pair", "mixed", 1024, seed, benchmark="warm-cache")
            await measure("warm-initial", cold, backend, candidate, calibration)
            repeat = cold.model_copy(update={"id": f"{cold.series}/1", "step": 1, "condition": "repeat"})
            await measure("warm-repeat", repeat, backend, candidate, calibration)
            text = [{"role": "user", "content": "Reply with only the word READY."}]
            raw = candidate.count_messages(text, config.workload.chat_template_overhead_tokens)
            probe = _trial("reasoning-probe", "prose", raw, seed, output=256)
            await measure("reasoning-probe", probe, backend, candidate, workload=Workload(
                text, raw, raw, 0, message_hash(text), "reasoning-probe", raw
            ))
        output_backend = config.backend.model_copy(update={"reasoning_effort": "none"})
        output_config = config.model_copy(update={"backend": output_backend})
        output_counter = TokenCounter.from_config(output_config)
        async with OpenAIBackend(output_backend) as backend:
            trial = _trial("sustained-decode", "mixed", 1024, seed, benchmark="decode", output=512)
            await measure("sustained-decode", trial, backend, output_counter)
        status = "complete" if all(check.row.observation.success and check.row.observation.server_input_tokens is not None
                                   for check in checks) else "complete_with_failures"
    except asyncio.CancelledError:
        status = "interrupted"
    except (RuntimeError, ValueError) as error:
        metadata["error"] = str(error)
    finally:
        if telemetry:
            telemetry.cancel()
            try:
                await telemetry
            except asyncio.CancelledError:
                pass
            except (OSError, RuntimeError, ValueError) as error:
                metadata["telemetry_error"] = type(error).__name__
        metadata.update(status=status, elapsed_s=perf_counter() - start,
                        ended_at=datetime.now(UTC).isoformat(), counting=counting)
        write_json(run / "metadata.json", metadata)
        _save_summary(run, checks, status, counting)
    return run, status
