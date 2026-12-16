"""A bounded, strictly sequential cold-context qualification for Magnitude."""
import asyncio
import json
import platform
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from time import perf_counter

import httpx

from .backends.openai import OpenAIBackend
from .benchmarks import make_plan
from .config import QUALIFICATION_PROFILE, RunConfig
from .magnitude_cli import MagnitudeCLI, UNLOADED_STATES
from .persistence import append_line, run_lock, write_json
from .runner import initialize, observe_workload
from .schemas import Observation, RequestResult
from .telemetry import sample_telemetry
from .windows_paging import WindowsPaging
from .workloads import TokenCounter, build_workload


@dataclass
class Capture:
    phase: str = "preflight"


async def probe_server(backend: OpenAIBackend) -> dict:
    """Check the documented health route and model inventory without generation."""
    start = perf_counter()
    result = {"health_http": None, "models_http": None, "model_listed": False, "error": None}
    try:
        async with asyncio.timeout(10):
            health = await backend.client.get(backend.client.base_url.copy_with(path="/health"))
            result["health_http"] = health.status_code
            models = await backend.client.get("models")
            result["models_http"] = models.status_code
            if models.is_success:
                body = models.json()
                available = body.get("data", []) if isinstance(body, dict) else []
                result["model_listed"] = isinstance(available, list) and any(
                    isinstance(item, dict) and item.get("id") == backend.config.model for item in available
                )
    except (TimeoutError, httpx.TimeoutException):
        result["error"] = "client_probe_timeout"
    except httpx.HTTPError:
        result["error"] = "probe_transport_error"
    except ValueError:
        result["error"] = "invalid_model_inventory"
    result["ready"] = (result["health_http"] == 200 and result["models_http"] == 200
                       and result["model_listed"] and result["error"] is None)
    result["elapsed_s"] = perf_counter() - start
    return result


def _stage_outcome(row: RequestResult, probe: dict) -> str:
    observation = row.observation
    if observation.cancelled:
        return "interrupted" if observation.error_type == "cancelled" else "duration_budget"
    if not observation.success:
        if observation.error_type == "timeout":
            return "client_timeout"
        if observation.error_type in {"http_error", "backend_stream_error", "out_of_memory"}:
            return "backend_failure"
        return observation.error_type or "inference_failure"
    if observation.server_input_tokens is None or observation.generated_tokens is None:
        return "missing_usage"
    if row.trial.target_input_tokens != observation.server_input_tokens:
        return "server_size_mismatch"
    if observation.generated_tokens > row.trial.max_output_tokens:
        return "server_output_cap_exceeded"
    if observation.first_reasoning_s is not None:
        return "reasoning_observed"
    if row.cache_status == "observed-hit":
        return "unexpected_cache_hit"
    if not probe["ready"]:
        return "post_stage_probe_failed"
    return "complete"


async def run_cases(run: Path, config: RunConfig, counter: TokenCounter, backend: OpenAIBackend,
                    namespace: str, deadline: float, capture: Capture) -> str:
    for trial in make_plan(config, QUALIFICATION_PROFILE):
        target = trial.target_input_tokens
        if perf_counter() >= deadline:
            return "duration_budget"
        print(f"Preparing {target:,} input tokens", flush=True)
        capture.phase = f"sizing_{target}"
        try:
            workload = build_workload(trial, config, counter, namespace)
            if workload.estimated_input_tokens != target:
                raise ValueError("Local tokenizer could not hit the exact input target.")
        except ValueError:
            row = RequestResult(
                trial=trial, invocation=1,
                observation=Observation(started_at=datetime.now(UTC).isoformat(), duration_s=0,
                                        error_type="local_size_mismatch",
                                        error_message="The local tokenizer could not build the exact input target."),
            )
        else:
            print(f"Dispatching {target:,} input tokens", flush=True)
            capture.phase = f"context_{target}"
            row = await observe_workload(backend, config, trial, workload, 1, False, deadline)
        append_line(run / "requests.jsonl", row.model_dump_json())
        capture.phase = f"post_{target}"
        probe = await probe_server(backend)
        outcome = _stage_outcome(row, probe)
        append_line(run / "stages.jsonl", json.dumps({
            "target_input_tokens": target, "outcome": outcome, "post_stage_probe": probe,
        }, allow_nan=False))
        print(f"{target:,}: {outcome}; server input={row.observation.server_input_tokens}; "
              f"TTFT={row.observation.ttft_s}; cached={row.observation.cached_input_tokens}; "
              f"server ready={probe['ready']}", flush=True)
        if outcome != "complete":
            return outcome
    return "complete"


async def run_qualification(run: Path, config: RunConfig, counter: TokenCounter) -> str:
    if platform.system() != "Windows" or not config.backend.loopback:
        raise ValueError("Use native Windows Python and a loopback endpoint for this qualification.")
    if (config.backend.engine != "Magnitude" or config.backend.reasoning_effort != "none"
            or not config.backend.include_usage or not config.backend.model
            or not config.backend.model_revision or not config.backend.quantization):
        raise ValueError("Qualification requires a pinned Magnitude model, usage, and reasoning effort none.")
    if counter.template is None or config.workload.calibration_file is not None:
        raise ValueError("Qualification requires the validated local tokenizer and template without a fitted correction.")
    if not config.telemetry or config.max_requests < len(make_plan(config, QUALIFICATION_PROFILE)):
        raise ValueError("Qualification requires telemetry and a request budget for all seven stages.")

    meta = initialize(run, config, QUALIFICATION_PROFILE, None, counter)
    (run / "stages.jsonl").touch()
    start = perf_counter()
    deadline = start + config.max_duration_s
    capture = Capture()
    paging = WindowsPaging()
    lifecycle = MagnitudeCLI(config.backend)
    reload_needed = False
    status = "incomplete"
    with run_lock(run):
        telemetry = asyncio.create_task(sample_telemetry(
            run / "telemetry.jsonl", 1, start, config.telemetry_interval_s,
            lambda: capture.phase, paging.sample,
        ))
        try:
            async with OpenAIBackend(config.backend) as backend:
                meta["magnitude_cli_version"] = await lifecycle.verify_version()
                meta["initial_probe"] = await probe_server(backend)
                if not meta["initial_probe"]["ready"]:
                    raise ValueError("Magnitude did not pass the initial service probe.")
                initial = await lifecycle.snapshot()
                meta["initial_model"] = initial
                if initial["other_resident_models"]:
                    raise ValueError("Another model is resident. An idle-system measurement would include that model.")
                if initial["residency"] not in UNLOADED_STATES | {"Ready"}:
                    raise ValueError("Magnitude model residency is unstable. Wait until load or unload finishes.")
                efforts = (initial["reasoning"] or {}).get("efforts") or []
                if isinstance(efforts, str):
                    efforts = efforts.split()
                if "none" not in efforts:
                    raise ValueError("This Magnitude model does not advertise reasoning effort none.")
                if initial["residency"] == "Ready":
                    capture.phase = "unloading"
                    reload_needed = True
                    await lifecycle.set_residency(False)
                idle = await lifecycle.wait_for_residency("Unloaded")
                meta["idle_model"] = idle
                write_json(run / "metadata.json", meta)
                capture.phase = "idle_system"
                print("Capturing 15 seconds of unloaded-system telemetry", flush=True)
                await asyncio.sleep(15)
                if (await lifecycle.snapshot())["residency"] not in UNLOADED_STATES:
                    raise ValueError("The model became resident during the idle baseline.")
                capture.phase = "loading"
                await lifecycle.set_residency(True)
                loaded = await lifecycle.wait_for_residency("Ready")
                if loaded["other_resident_models"]:
                    raise ValueError("Magnitude could not verify the single loaded model for qualification.")
                reload_needed = False
                meta["loaded_model"] = loaded
                write_json(run / "metadata.json", meta)
                capture.phase = "loaded_model"
                print("Capturing 15 seconds of resident-model telemetry before inference", flush=True)
                await asyncio.sleep(15)
                if (await lifecycle.snapshot())["residency"] != "Ready":
                    raise ValueError("The model unloaded during the resident baseline.")
                status = await run_cases(run, config, counter, backend, meta["namespace"], deadline, capture)
        except (KeyboardInterrupt, asyncio.CancelledError):
            status = "interrupted"
        except TimeoutError:
            meta["qualification_error"] = f"Timed out during qualification preparation phase {capture.phase}."
        except (KeyError, TypeError, ValueError, OSError) as error:
            meta["qualification_error"] = str(error)
        finally:
            if reload_needed:
                try:
                    await lifecycle.set_residency(True)
                    meta["restored_model"] = await lifecycle.wait_for_residency("Ready")
                except (KeyError, TypeError, ValueError, OSError, TimeoutError) as error:
                    meta["restore_error"] = str(error)
            telemetry.cancel()
            try:
                await telemetry
            except asyncio.CancelledError:
                pass
            except (OSError, RuntimeError, ValueError) as error:
                meta["telemetry_error"] = type(error).__name__
            paging.close()
            meta.update(status=status, elapsed_s=perf_counter() - start,
                        ended_at=datetime.now(UTC).isoformat())
            write_json(run / "metadata.json", meta)
    return status


def _resource_summary(rows: list[dict]) -> dict:
    def values(key: str) -> list:
        return [row[key] for row in rows if row.get(key) is not None]

    def delta(key: str) -> int | None:
        items = values(key)
        return items[-1] - items[0] if len(items) > 1 else None

    def peak(key: str):
        return max(values(key), default=None)

    vram = [gpu["vram_used_mib"] for row in rows for gpu in row.get("gpus") or []
            if gpu.get("vram_used_mib") is not None]
    ram_percent = [100 * row["memory_used_bytes"] / row["memory_total_bytes"] for row in rows
                   if row.get("memory_used_bytes") is not None and row.get("memory_total_bytes")]
    vram_percent = [100 * gpu["vram_used_mib"] / gpu["vram_total_mib"] for row in rows
                    for gpu in row.get("gpus") or [] if gpu.get("vram_used_mib") is not None
                    and gpu.get("vram_total_mib")]
    return {
        "samples": len(rows),
        "median_ram_used_bytes": median(values("memory_used_bytes")) if values("memory_used_bytes") else None,
        "peak_ram_used_bytes": peak("memory_used_bytes"),
        "peak_ram_percent": max(ram_percent, default=None),
        "median_vram_used_mib": median(vram) if vram else None,
        "peak_vram_used_mib": max(vram, default=None),
        "peak_vram_percent": max(vram_percent, default=None),
        "median_pagefile_used_bytes": median(values("swap_used_bytes")) if values("swap_used_bytes") else None,
        "peak_pagefile_used_bytes": peak("swap_used_bytes"),
        "net_pagefile_bytes": delta("swap_used_bytes"),
        "disk_read_bytes_sampled": delta("disk_read_bytes_total"),
        "disk_write_bytes_sampled": delta("disk_write_bytes_total"),
        "peak_disk_read_bytes_s": peak("disk_read_bytes_s"),
        "peak_disk_write_bytes_s": peak("disk_write_bytes_s"),
        "peak_memory_pages_in_s": peak("memory_pages_in_s"),
        "peak_memory_pages_out_s": peak("memory_pages_out_s"),
    }


def summarize_qualification(rows: list[RequestResult], stages: list[dict], samples: list[dict],
                            status: str) -> dict:
    outcomes = {stage["target_input_tokens"]: stage for stage in stages}
    stage_results = []
    for row in rows:
        target = row.trial.target_input_tokens
        observation = row.observation
        stage_results.append({
            "target_input_tokens": target, "estimated_input_tokens": row.estimated_input_tokens,
            "actual_input_tokens": observation.server_input_tokens,
            "cached_input_tokens": observation.cached_input_tokens,
            "cache_status": row.cache_status,
            "generated_tokens": observation.generated_tokens,
            "ttft_s": observation.ttft_s, "duration_s": observation.duration_s,
            "finish_reason": observation.finish_reason, "http_status": observation.http_status,
            "transport_completed": observation.success, "error": observation.error_message,
            "timeout_stage": observation.timeout_stage,
            "resources": _resource_summary([s for s in samples if s.get("phase") == f"context_{target}"]),
            **outcomes.get(target, {"outcome": "unrecorded", "post_stage_probe": None}),
        })
    return {
        "status": status,
        "stages": stage_results,
        "largest_successful_context": max((stage["actual_input_tokens"] for stage in stage_results
                                           if stage["transport_completed"]
                                           and stage["actual_input_tokens"] is not None), default=None),
        "largest_qualified_context": max((stage["actual_input_tokens"] for stage in stage_results
                                         if stage["outcome"] == "complete"), default=None),
        "resources": {phase: _resource_summary([s for s in samples if s.get("phase") == phase])
                      for phase in ("idle_system", "loaded_model")},
        "overall_resources": _resource_summary(samples),
    }
