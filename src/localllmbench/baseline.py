"""Frozen, sequential desktop baseline runner and cross-host conversation replay."""
import asyncio
import json
import platform
import random
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import psutil
import yaml

from .backends.openai import OpenAIBackend
from .baseline_audit import IsolationError, WindowsAudit
from .benchmarks import WORKLOAD_VERSION
from .config import RunConfig
from .magnitude_cli import MagnitudeCLI, UNLOADED_STATES
from .persistence import append_line, atomic_write, run_lock, write_json
from .qualification import Capture, probe_server
from .schemas import Observation, RequestResult, Trial
from .telemetry import hardware, sample_telemetry
from .windows_paging import WindowsPaging
from .workloads import TokenCounter, Workload, _fit, build_workload, digest, message_hash


@dataclass
class Conversation:
    messages: list[dict[str, str]] = field(default_factory=list)
    response: str | None = None
    previous: RequestResult | None = None


def load_manifest(path: Path) -> dict:
    manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
    if manifest["suite"] != "desktop-baseline-v1" or manifest["manifest_version"] != 1:
        raise ValueError("Expected the frozen desktop-baseline-v1 manifest.")
    if manifest["benchmark_version"] != version("localllmbench") or manifest["workload_version"] != WORKLOAD_VERSION:
        raise ValueError("The installed benchmark/workload version differs from the frozen manifest.")
    return manifest


def pinned_config(config: RunConfig, manifest: dict) -> RunConfig:
    model, engine = manifest["model"], manifest["engine"]
    if not config.backend.loopback:
        raise ValueError("The baseline requires Magnitude on loopback.")
    backend = config.backend.model_copy(update={
        "model": model["id"], "model_revision": model["revision"], "quantization": model["quantization"],
        "configured_context_window": model["context_window"], "engine": engine["name"],
        "engine_version": engine["version"], "temperature": manifest["sampling"]["temperature"],
        "top_p": manifest["sampling"]["top_p"],
        "reasoning_effort": manifest["sampling"]["reasoning_effort"], "include_usage": True,
        "output_limit_field": manifest["sampling"]["output_limit_field"],
        "request_timeout_s": manifest["limits"]["request_timeout_s"],
        "read_timeout_s": manifest["limits"]["read_timeout_s"],
    })
    return config.model_copy(update={"backend": backend, "telemetry": True,
                                     "telemetry_interval_s": manifest["environment"]["telemetry_interval_s"]})


def check_assets(config: RunConfig, manifest: dict, evidence: dict) -> TokenCounter:
    counter = TokenCounter.from_config(config)
    hashes = {"tokenizer_sha256": counter.fingerprint, "chat_template_sha256": counter.template_fingerprint}
    if hashes != manifest["assets"] or counter.template is None or config.workload.calibration_file is not None:
        raise ValueError("The baseline requires the exact qualification tokenizer and chat template.")
    if evidence.get("model_revision") != manifest["model"]["revision"] or evidence.get("shards") != manifest["model"]["gguf_shards"]:
        raise ValueError("Verified GGUF hashes do not match the frozen model shards.")
    if platform.system() == "Windows" and str(evidence.get("host", "")).casefold() != platform.node().casefold():
        raise ValueError("GGUF hash verification must come from the native Windows benchmark host.")
    return counter


def make_trial(suite: str, series: str, condition: str, seed: int, target: int,
               cap: int, repetition: int, turn: int = 0) -> Trial:
    benchmark = {"scaling": "warm-cache", "incremental": "incremental-prefill",
                 "decode": "decode", "retention": "incremental-prefill"}[suite]
    return Trial(id=f"{series}/{condition}/{turn}", series=series, condition=condition,
                 benchmark=benchmark, repetition=repetition, step=turn, target_input_tokens=target,
                 max_output_tokens=cap, generation_seed=seed, content_type="mixed")


def append_turn(trial: Trial, counter: TokenCounter, conversation: Conversation, namespace: str) -> Workload:
    previous = conversation.previous
    if previous is None or conversation.response is None:
        raise ValueError("The previous turn did not yield a usable assistant response.")
    original = conversation.messages
    before = counter.rendered_ids(original)
    if before is None:
        raise ValueError("A rendered model tokenizer is required for exact prefix verification.")
    history = [*original, {"role": "assistant", "content": conversation.response}]

    def count(text: str) -> int:
        return counter.count_messages([*history, {"role": "user", "content": text}], 0)

    text = _fit("Review the new project material below, then write a concise operations summary.\n",
                random.Random(f"{namespace}/{trial.generation_seed}/{trial.series}/{trial.step}"),
                "mixed", trial.target_input_tokens, count, 1024)
    messages = [*history, {"role": "user", "content": text}]
    after = counter.rendered_ids(messages)
    if after is None or after[:len(before)] != before:
        raise ValueError("The entire previous rendered token prefix was not preserved.")
    return Workload(messages, len(after), trial.target_input_tokens, 0, message_hash(messages),
                    previous.prefix_key or "", len(after), message_hash(original),
                    len(after) - len(before), len(before), len(before))


def _failure(trial: Trial, kind: str, detail: str) -> RequestResult:
    return RequestResult(trial=trial, invocation=1,
                         observation=Observation(started_at=datetime.now(UTC).isoformat(),
                                                 duration_s=0, error_type=kind, error_message=detail))


class Campaign:
    def __init__(self, directory: Path, config: RunConfig, manifest: dict, counter: TokenCounter,
                 capture: Capture, backend: OpenAIBackend, deadline: float,
                 audit: WindowsAudit | None, replay: dict[str, dict]):
        self.directory, self.config, self.manifest = directory, config, manifest
        self.counter, self.capture, self.backend = counter, capture, backend
        self.deadline, self.audit, self.replay = deadline, audit, replay
        self.dispatched = 0
        self.namespace = manifest["namespace"]
        self.last_workload: Workload | None = None

    def save(self, row: RequestResult, **extra) -> None:
        append_line(self.directory / "requests.jsonl", json.dumps(
            row.model_dump(mode="json") | extra, ensure_ascii=True, allow_nan=False
        ))

    def skip(self, trial: Trial, suite: str, reason: str) -> None:
        self.save(_failure(trial, "dependency_skipped", reason), suite=suite, dispatched=False, measured=False)

    async def dispatch(self, trial: Trial, suite: str, measured: bool, workload: Workload | None = None,
                       conversation: Conversation | None = None, attempt: int = 0,
                       pair_expected: bool = False) -> RequestResult:
        if perf_counter() >= self.deadline or self.dispatched >= self.manifest["limits"]["maximum_requests"]:
            raise TimeoutError("The campaign reached its configured time or request budget.")
        self.capture.phase = f"sizing/{trial.id}"
        try:
            if workload is None:
                workload = (append_turn(trial, self.counter, conversation, self.namespace)
                            if conversation is not None and conversation.previous is not None
                            else build_workload(trial, self.config, self.counter, self.namespace))
            if workload.estimated_input_tokens != trial.target_input_tokens:
                raise ValueError("The local tokenizer could not hit the frozen input size.")
            source = self.replay.get(trial.id)
            if self.replay and suite in ("incremental", "retention") and (
                source is None or source["content_hash"] != workload.content_hash
            ):
                raise ValueError("Conversation payload hash differs from the source run.")
        except ValueError as error:
            row = _failure(trial, "local_sizing_or_prefix_error", str(error))
            self.save(row, suite=suite, dispatched=False, measured=measured, attempt=attempt)
            print(f"{trial.id}: {row.observation.error_type}", flush=True)
            return row
        if self.audit:
            self.audit.quiet(f"pre/{trial.id}")
        self.last_workload = workload
        print(f"Dispatch {trial.id} input={trial.target_input_tokens:,}", flush=True)
        self.capture.phase = f"request/{trial.id}"
        self.dispatched += 1
        parts: list[str] = []
        request = asyncio.create_task(self.backend.complete(
            workload.messages, trial.max_output_tokens, self.deadline,
            visible_parts=parts if suite in ("incremental", "retention") else None,
        ))
        watcher = asyncio.create_task(self.audit.alarm.wait()) if self.audit else None
        try:
            if watcher:
                done, _ = await asyncio.wait((request, watcher), return_when=asyncio.FIRST_COMPLETED)
                if watcher in done and not request.done():
                    request.cancel()
            observation = await request
        except asyncio.CancelledError:
            request.cancel()
            try:
                observation = await request
            except asyncio.CancelledError:
                observation = Observation(started_at=datetime.now(UTC).isoformat(), duration_s=0,
                                          cancelled=True, error_type="cancelled")
        finally:
            if watcher:
                watcher.cancel()
        self.capture.phase = f"post/{trial.id}"
        cached = observation.cached_input_tokens
        cache = ("reported-zero" if cached == 0 else "observed-hit" if cached is not None
                 else "unverified-reuse" if pair_expected or trial.step else "best-effort-miss")
        row = RequestResult(
            trial=trial, invocation=1, observation=observation, cache_status=cache,
            estimated_input_tokens=workload.estimated_input_tokens, content_hash=workload.content_hash,
            prefix_key=workload.prefix_key, previous_content_hash=workload.previous_content_hash,
            estimated_appended_tokens=workload.estimated_appended_tokens,
            previous_rendered_tokens=workload.previous_rendered_tokens,
            shared_rendered_prefix_tokens=workload.shared_rendered_prefix_tokens,
        )
        previous = conversation.previous if conversation else None
        if previous and observation.server_input_tokens is not None and previous.observation.server_input_tokens is not None:
            row.reported_appended_tokens = observation.server_input_tokens - previous.observation.server_input_tokens
        response = "".join(parts)
        if suite == "scaling" and trial.condition == "cold":
            measured = measured and observation.success and cached == 0
        self.save(row, suite=suite, dispatched=True, measured=measured, attempt=attempt,
                  assistant_text=response if suite in ("incremental", "retention") else None)
        print(f"{trial.id}: {observation.error_type or 'complete'} actual={observation.server_input_tokens} "
              f"cache={cached} output={observation.generated_tokens} TTFT={observation.ttft_s}", flush=True)
        if self.audit:
            await self.audit.reconcile(trial.id, observation, self.config.backend.model)
        if observation.cancelled:
            raise asyncio.CancelledError
        if observation.error_type in {"transport_error", "timeout", "interrupted_stream"}:
            raise TimeoutError(f"{trial.id} ended with {observation.error_type}. Worker quiescence is unverified.")
        if not observation.success:
            probe = await probe_server(self.backend)
            append_line(self.directory / "probes.jsonl", json.dumps({"trial": trial.id, **probe}))
            if not probe["ready"]:
                raise ValueError(f"Service probe failed after {trial.id}.")
        if conversation is not None and observation.success and response:
            conversation.messages = workload.messages
            conversation.previous = row
            conversation.response = self.replay[trial.id]["assistant_text"] if self.replay else response
        return row

    @staticmethod
    def reusable(row: RequestResult) -> bool:
        return (row.observation.success and row.observation.server_input_tokens == row.trial.target_input_tokens
                and row.observation.generated_tokens is not None)

    async def scaling(self, spec: dict):
        for block, design in enumerate(spec["blocks"], 1):
            for target in design["contexts"]:
                for retry in range(self.manifest["limits"]["cold_attempts_per_pair"]):
                    series = f"A/b{block}/n{target}/a{retry}"
                    cold = make_trial("scaling", series, "cold", design["seed"], target, spec["output_cap"], block)
                    result = await self.dispatch(cold, "scaling", True, attempt=retry)
                    if self.reusable(result) and result.observation.cached_input_tokens == 0:
                        warm = make_trial("scaling", series, "warm", design["seed"], target,
                                          spec["output_cap"], block)
                        await self.dispatch(warm, "scaling", True, workload=self.last_workload, pair_expected=True)
                        break
                else:
                    skipped = make_trial("scaling", series, "warm", design["seed"], target,
                                         spec["output_cap"], block)
                    self.skip(skipped, "scaling", "No verified cold completion was available for the pair.")

    async def conversation_round(self, suite: str, spec: dict, sessions: list[tuple[str, int, int, Conversation]],
                                 initial_size: int, turn: int, failed: set[str]):
        for series, seed, repetition, conversation in sessions:
            increment = spec["target_append_tokens"]
            parent = conversation.previous
            previous_size = parent.observation.server_input_tokens if parent else None
            target = previous_size + increment if previous_size is not None else initial_size + turn * increment
            trial = make_trial(suite, series, "append" if turn else "initial", seed, target,
                               spec["output_cap"], repetition, turn)
            if series in failed:
                self.skip(trial, suite, "The previous turn did not complete with exact usage and generated text.")
                continue
            row = await self.dispatch(trial, suite, True, conversation=conversation)
            if not self.reusable(row) or conversation.previous is not row or not conversation.response:
                failed.add(series)

    async def run(self):
        specs = self.manifest["experiments"]
        await self.scaling(specs["context_scaling"])
        spec = specs["incremental_prefill"]
        for target in spec["initial_contexts"]:
            for repetition, seed in enumerate(spec["sequence_seeds"], 1):
                session = (f"B/n{target}/r{repetition}", seed, repetition, Conversation())
                failed = set()
                for turn in range(spec["subsequent_turns"] + 1):
                    await self.conversation_round("incremental", spec, [session], target, turn, failed)
        spec = specs["sustained_decode"]
        for target in spec["contexts"]:
            for repetition, seed in enumerate(spec["trial_seeds"], 1):
                trial = make_trial("decode", f"C/n{target}/r{repetition}", "decode", seed, target,
                                   spec["output_cap"], repetition)
                await self.dispatch(trial, "decode", True)
        spec = specs["multi_session_retention"]
        for count in spec["session_counts"]:
            sessions = [(f"D/k{count}/s{index}", spec["group_seed"] + count * 100 + index,
                         index, Conversation()) for index in range(1, count + 1)]
            failed = set()
            for turn in range(spec["rounds_after_initial"] + 1):
                await self.conversation_round("retention", spec, sessions, spec["initial_context"], turn, failed)


async def run_baseline(directory: Path, config: RunConfig, manifest_path: Path, evidence_path: Path,
                       replay_path: Path | None = None) -> str:
    manifest = load_manifest(manifest_path)
    config = pinned_config(config, manifest)
    evidence = json.loads(evidence_path.read_text(encoding="utf-8-sig"))
    counter = check_assets(config, manifest, evidence)
    replay = {}
    if replay_path:
        replay = {row["trial"]["id"]: row for line in replay_path.read_text(encoding="utf-8").splitlines()
                  if (row := json.loads(line))["suite"] in ("incremental", "retention") and row["dispatched"]}
    frozen = manifest_path.read_bytes()
    atomic_write(directory / "experiment-manifest.yaml", frozen.decode("utf-8"))
    write_json(directory / "asset-verification.json", evidence)
    for name in ("requests.jsonl", "telemetry.jsonl", "probes.jsonl"):
        (directory / name).touch()
    capture = Capture()
    start = perf_counter()
    deadline = start + manifest["limits"]["run_timeout_s"]
    meta = {
        "suite": manifest["suite"], "status": "running", "manifest_sha256": digest(frozen),
        "started_at": datetime.now(UTC).isoformat(), "native_python": platform.python_version(),
        "host": hardware(config.machine_label, config.gpu_model), "replay_from": str(replay_path) if replay_path else None,
        "operating_conditions": {
            "background": "System-wide telemetry. Normal desktop processes and OS caches were left running.",
            "isolation": "No remote established Magnitude clients allowed. Loopback inference audited via serving-usage ledger on Windows.",
            "background_process_names": sorted({p.info["name"] for p in psutil.process_iter(["name"])
                                                 if p.info["name"] and any(label in p.info["name"].lower()
                                                 for label in ("magnitude", "ollama", "llama", "dsh", "chrome", "edge"))}),
        },
    }
    write_json(directory / "metadata.json", meta)
    audit = WindowsAudit(directory) if platform.system() == "Windows" else None
    paging = WindowsPaging()
    lifecycle = MagnitudeCLI(config.backend)
    restore_needed = False
    status = "incomplete"
    with run_lock(directory):
        telemetry = asyncio.create_task(sample_telemetry(directory / "telemetry.jsonl", 1, start,
                                                        config.telemetry_interval_s, lambda: capture.phase, paging.sample))
        monitor = asyncio.create_task(audit.watch()) if audit else None
        try:
            async with OpenAIBackend(config.backend) as backend:
                meta["magnitude_version"] = await lifecycle.verify_version()
                meta["initial_probe"] = await probe_server(backend)
                if not meta["initial_probe"]["ready"]:
                    raise ValueError("Magnitude did not pass the preflight service checks.")
                initial = await lifecycle.snapshot()
                meta["initial_model"] = initial
                drafter = initial.get("drafter") or {}
                if any(drafter.get(k) != v for k, v in manifest["model"]["drafter"].items()):
                    raise ValueError("The resident draft model differs from the frozen manifest.")
                if initial["other_resident_models"] or initial["residency"] not in UNLOADED_STATES | {"Ready"}:
                    raise ValueError("The inference host is not ready for an isolated baseline.")
                if audit:
                    audit.quiet("preflight")
                quiet = manifest["environment"]["quiet_baseline_seconds"]
                if initial["residency"] == "Ready":
                    capture.phase = "unloading"
                    restore_needed = True
                    await lifecycle.set_residency(False)
                meta["idle_model"] = await lifecycle.wait_for_residency("Unloaded")
                write_json(directory / "metadata.json", meta)
                capture.phase = "idle_system"
                print(f"Recording {quiet}s unloaded idle baseline", flush=True)
                await asyncio.sleep(quiet)
                if (await lifecycle.snapshot())["residency"] not in UNLOADED_STATES:
                    raise ValueError("The model became resident during the idle-system baseline.")
                if audit:
                    audit.quiet("idle_system_complete")
                capture.phase = "loading"
                await lifecycle.set_residency(True)
                meta["loaded_model"] = await lifecycle.wait_for_residency("Ready")
                restore_needed = False
                write_json(directory / "metadata.json", meta)
                capture.phase = "loaded_model"
                print(f"Recording {quiet}s loaded, idle model baseline", flush=True)
                await asyncio.sleep(quiet)
                if audit:
                    audit.quiet("loaded_model_complete")
                campaign = Campaign(directory, config, manifest, counter, capture, backend, deadline, audit, replay)
                await campaign.run()
                if audit:
                    audit.quiet("campaign_complete")
                status = "complete"
        except (KeyboardInterrupt, asyncio.CancelledError):
            status = "interrupted"
        except (ValueError, TimeoutError, OSError, IsolationError, sqlite3.Error) as error:
            meta["error"] = str(error)
            print(f"Stopped: {error}", flush=True)
        finally:
            if restore_needed:
                try:
                    await lifecycle.set_residency(True)
                    await lifecycle.wait_for_residency("Ready")
                except (ValueError, OSError, TimeoutError) as error:
                    meta["restore_error"] = str(error)
            if monitor:
                monitor.cancel()
                await asyncio.gather(monitor, return_exceptions=True)
            telemetry.cancel()
            result, = await asyncio.gather(telemetry, return_exceptions=True)
            if isinstance(result, Exception):
                meta["telemetry_error"] = type(result).__name__
            if audit:
                meta["isolation_issue"] = audit.issue
                audit.close()
            paging.close()
            meta.update(status=status, elapsed_s=perf_counter() - start, ended_at=datetime.now(UTC).isoformat())
            write_json(directory / "metadata.json", meta)
    return status
