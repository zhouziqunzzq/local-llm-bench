"""Sequential orchestration, bounded execution, and resume."""
import asyncio
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import yaml

from .backends import Backend
from .benchmarks import WORKLOAD_VERSION, make_plan
from .calibration import Calibration
from .config import Benchmark, RunConfig
from .persistence import append_line, atomic_write, read_requests, run_lock, write_json
from .schemas import Observation, RequestResult, Trial
from .telemetry import hardware, sample_telemetry
from .workloads import TokenCounter, Workload, build_workload, digest, load_calibration


def _utc() -> str:
    return datetime.now(UTC).isoformat()


def _signature(plan: list[Trial]) -> str:
    return digest("\n".join(trial.model_dump_json() for trial in plan))


def _workload_signature(config: RunConfig) -> str:
    return digest(config.workload.model_dump_json(
        exclude={"tokenizer_file", "chat_template_file", "calibration_file"}
    ))


def initialize(run: Path, config: RunConfig, profile: str, selected: Benchmark | None,
               counter: TokenCounter) -> dict:
    plan = make_plan(config, profile, selected)
    calibration = load_calibration(config, counter)
    metadata = {
        "schema_version": 1, "benchmark_version": version("localllmbench"),
        "workload_version": WORKLOAD_VERSION, "started_at": _utc(),
        "profile": profile, "selected_benchmark": selected, "trial_count": len(plan),
        "plan_hash": _signature(plan), "namespace": config.workload.namespace or run.name,
        "workload_config_hash": _workload_signature(config),
        "token_count_method": counter.name, "tokenizer_sha256": counter.fingerprint,
        "chat_template_sha256": counter.template_fingerprint,
        "calibration_sha256": digest(calibration.model_dump_json()) if calibration else None,
        "host": hardware(config.machine_label, config.gpu_model), "backend": config.backend.model_dump(),
        "storage_description": config.storage_description,
        "status": "incomplete", "invocations": [],
    }
    saved = config.model_dump(mode="json")
    for name in ("tokenizer_file", "chat_template_file", "calibration_file"):
        if (asset := getattr(config.workload, name)) is not None:
            saved["workload"][name] = str(asset.resolve())
    atomic_write(run / "config.yaml", yaml.safe_dump(saved, sort_keys=False))
    (run / "requests.jsonl").touch()
    (run / "telemetry.jsonl").touch()
    write_json(run / "metadata.json", metadata)
    return metadata


async def _execute(backend: Backend, config: RunConfig, trial: Trial, counter: TokenCounter,
                   namespace: str, invocation: int, preparation: bool, deadline: float,
                   calibration: Calibration | None = None) -> RequestResult:
    try:
        workload = build_workload(trial, config, counter, namespace, calibration)
    except ValueError:
        return RequestResult(trial=trial, invocation=invocation, preparation=preparation,
                             observation=Observation(
                                 started_at=_utc(), duration_s=0, error_type="invalid_workload",
                                 error_message="The requested prompt could not fit the input budget.",
                             ))
    return await observe_workload(backend, config, trial, workload, invocation, preparation, deadline)


async def observe_workload(backend: Backend, config: RunConfig, trial: Trial, workload: Workload,
                           invocation: int, preparation: bool, deadline: float) -> RequestResult:
    if perf_counter() >= deadline:
        return RequestResult(trial=trial, invocation=invocation, preparation=preparation,
                             observation=Observation(
                                 started_at=_utc(), duration_s=0, cancelled=True,
                                 error_type="run_deadline", error_message="Run deadline reached before dispatch.",
                             ))
    observation = await backend.complete(workload.messages, trial.max_output_tokens, deadline)
    cached = observation.cached_input_tokens
    cache = "unknown"
    if cached == 0:
        cache = "reported-zero"
    elif cached is not None:
        cache = "observed-hit"
    elif trial.condition in {"repeat", "append"}:
        cache = "unverified-reuse"
    else:
        cache = "best-effort-miss"
    capacity = config.backend.configured_context_window
    context_exceeded = (
        capacity is not None and observation.server_input_tokens is not None
        and observation.server_input_tokens + trial.max_output_tokens > capacity
    )
    if context_exceeded and observation.success:
        observation.success = False
        observation.error_type = "context_limit_exceeded"
        observation.error_message = "Reported input plus requested output exceeded the configured context."
    return RequestResult(
        trial=trial, invocation=invocation, preparation=preparation,
        estimated_input_tokens=workload.estimated_input_tokens, input_budget_tokens=workload.input_budget_tokens,
        template_allowance_tokens=workload.template_allowance_tokens, content_hash=workload.content_hash,
        uncalibrated_input_tokens=workload.uncalibrated_input_tokens,
        previous_content_hash=workload.previous_content_hash,
        estimated_appended_tokens=workload.estimated_appended_tokens,
        previous_rendered_tokens=workload.previous_rendered_tokens,
        shared_rendered_prefix_tokens=workload.shared_rendered_prefix_tokens,
        prefix_key=workload.prefix_key, observation=observation, cache_status=cache,
        context_limit_exceeded=context_exceeded,
    )


async def run_trials(run: Path, config: RunConfig, metadata: dict, backend: Backend,
                     counter: TokenCounter) -> str:
    start = perf_counter()
    deadline = start + config.max_duration_s
    plan = make_plan(config, metadata["profile"], metadata["selected_benchmark"])
    calibration = load_calibration(config, counter)
    if (_signature(plan) != metadata["plan_hash"] or metadata["workload_version"] != WORKLOAD_VERSION
            or _workload_signature(config) != metadata["workload_config_hash"]
            or counter.fingerprint != metadata["tokenizer_sha256"]
            or counter.template_fingerprint != metadata.get("chat_template_sha256")
            or (digest(calibration.model_dump_json()) if calibration else None) != metadata.get("calibration_sha256")
            or config.backend.model_dump() != metadata["backend"]
            or counter.name != metadata["token_count_method"]):
        raise ValueError("Saved run settings, workload version, or tokenizer changed. Start a new run.")
    with run_lock(run):
        current = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
        if current != metadata:
            raise ValueError("Run metadata changed. Reload the run before continuing.")
        if metadata["status"] == "context_limit_exceeded":
            return metadata["status"]
        previous = read_requests(run, repair_tail=True)
        completed = {row.trial.id for row in previous if not row.preparation and not row.observation.cancelled}
        pending = [trial for trial in plan if trial.id not in completed]
        if not pending:
            failed = any(not row.observation.success for row in previous
                         if not row.observation.cancelled and not row.preparation)
            metadata["status"] = "complete_with_failures" if failed else "complete"
            write_json(run / "metadata.json", metadata)
            return metadata["status"]
        invocation = len(metadata["invocations"]) + 1
        session = {"id": invocation, "started_at": _utc(), "status": "running", "attempts": 0}
        metadata["invocations"].append(session)
        metadata["status"] = "incomplete"
        write_json(run / "metadata.json", metadata)

        series = defaultdict(list)
        for trial in plan:
            series[trial.series].append(trial)
        dispatch = []
        prepared = set()
        for trial in pending:
            if trial.series not in prepared:
                dispatch.extend((earlier, True) for earlier in series[trial.series] if earlier.step < trial.step)
                prepared.add(trial.series)
            dispatch.append((trial, False))

        telemetry = None
        if config.telemetry:
            telemetry = asyncio.create_task(sample_telemetry(run / "telemetry.jsonl", invocation, start,
                                                               config.telemetry_interval_s))
        status = "incomplete"
        failures = 0
        prior_failure = any(not row.observation.success for row in previous
                            if not row.preparation and not row.observation.cancelled)
        latest_in_series: dict[str, RequestResult] = {}
        try:
            for trial, preparation in dispatch:
                if session["attempts"] >= config.max_requests:
                    status = "request_budget"
                    break
                if perf_counter() >= deadline:
                    status = "duration_budget"
                    break
                row = await _execute(backend, config, trial, counter, metadata["namespace"],
                                     invocation, preparation, deadline, calibration)
                parent = latest_in_series.get(trial.series)
                if parent is not None and row.previous_content_hash is not None:
                    record_append_delta(row, parent)
                latest_in_series[trial.series] = row
                append_line(run / "requests.jsonl", row.model_dump_json())
                session["attempts"] += 1
                observation = row.observation
                print(f"{trial.id}{' (preparation)' if preparation else ''}: "
                      f"{'ok' if observation.success else observation.error_message}", file=sys.stderr)
                if observation.cancelled:
                    status = "duration_budget" if observation.error_type == "run_deadline" else "interrupted"
                    break
                failures = 0 if observation.success else failures + 1
                prior_failure |= not observation.success and not preparation
                if row.context_limit_exceeded:
                    status = "context_limit_exceeded"
                    break
                if failures >= config.stop_after_failures:
                    status = "failure_limit"
                    break
            else:
                status = "complete_with_failures" if prior_failure else "complete"
        except (KeyboardInterrupt, asyncio.CancelledError):
            status = "interrupted"
        finally:
            if telemetry:
                telemetry.cancel()
                try:
                    await telemetry
                except asyncio.CancelledError:
                    pass
                except (OSError, RuntimeError, ValueError) as error:
                    session["telemetry_error"] = type(error).__name__
            session.update(status=status, ended_at=_utc(), duration_s=perf_counter() - start)
            metadata["status"] = status
            write_json(run / "metadata.json", metadata)
        return status


def record_append_delta(row: RequestResult, parent: RequestResult) -> bool:
    same_prefix = row.previous_content_hash is not None and row.previous_content_hash == parent.content_hash
    current, previous = row.observation.server_input_tokens, parent.observation.server_input_tokens
    if same_prefix and current is not None and previous is not None:
        row.reported_appended_tokens = current - previous
    return same_prefix
