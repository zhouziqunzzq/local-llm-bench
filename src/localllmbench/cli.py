"""Command-line entry point."""
import argparse
import asyncio
import json
import shutil
import sys
from pathlib import Path

from pydantic import ValidationError

from .backends.openai import BackendError, OpenAIBackend
from .baseline import run_baseline
from .baseline_reporting import render_baseline
from .benchmarks import make_plan
from .comparison import compare_runs
from .config import PROFILES, QUALIFICATION_PROFILE, RunConfig, load_config
from .persistence import create_run, read_requests, run_lock
from .qualification import run_qualification
from .reporting import render_run
from .runner import initialize, run_trials
from .telemetry import hardware
from .validation import validate
from .workloads import TokenCounter

EXIT_FAILURE = 1
EXIT_CONFIG = 2
EXIT_INCOMPLETE = 3
EXIT_INTERRUPT = 130


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="localllmbench")
    commands = root.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("discover", "List model IDs without sending a completion"),
        ("doctor", "Validate configuration, connectivity, and a short streamed completion"),
        ("run", "Run a benchmark profile"),
        ("live-smoke", "Explicit integration test against a loaded inference server"),
        ("validate", "Run the bounded token sizing and instrumentation validation suite"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--config", type=Path)
        command.add_argument("--model", help="Override the configured model ID")
        if name in {"run", "live-smoke", "validate"}:
            command.add_argument("--output-dir", type=Path)
        if name == "run":
            command.add_argument("--profile", choices=PROFILES, default="smoke")
            command.add_argument("--benchmark", choices=PROFILES["full"].benchmarks,
                                 help="Use one benchmark with the selected profile's sizes")
    resume = commands.add_parser("resume", help="Continue a saved benchmark plan")
    resume.add_argument("directory", type=Path)
    resume.add_argument("--max-requests", type=int, help="Request budget for this invocation")
    resume.add_argument("--max-duration-s", type=float, help="Time budget for this invocation")
    report = commands.add_parser("report", help="Regenerate offline tables and charts")
    report.add_argument("directory", type=Path)
    baseline = commands.add_parser("desktop-baseline", help="Run the frozen desktop baseline")
    baseline.add_argument("--config", type=Path, required=True)
    baseline.add_argument("--manifest", type=Path, required=True)
    baseline.add_argument("--asset-evidence", type=Path, required=True)
    baseline.add_argument("--output-dir", type=Path, required=True)
    baseline.add_argument("--replay-from", type=Path)
    compare = commands.add_parser("compare", help="Compare two saved benchmark runs")
    compare.add_argument("left", type=Path)
    compare.add_argument("right", type=Path)
    compare.add_argument("--output", type=Path)
    return root


def _require_model(config: RunConfig) -> None:
    if not config.backend.model or not config.backend.model.strip():
        raise ValueError("Set backend.model or pass --model with an exact ID from discover.")


def _remote_notice(config: RunConfig) -> None:
    if not config.backend.loopback:
        print("Sending inference requests to a non-loopback endpoint. "
              "Large workloads may incur provider charges, and network latency contributes to timing.",
              file=sys.stderr, flush=True)


async def _discover_or_doctor(args: argparse.Namespace, config: RunConfig) -> int:
    if args.command == "doctor":
        _require_model(config)
        TokenCounter.from_config(config)
        make_plan(config, "smoke")
    async with OpenAIBackend(config.backend) as backend:
        models = await backend.discover()
        if args.command == "discover":
            print(json.dumps({
                "models": models, "model_discovery": "available",
                "streaming": "unprobed; use doctor with a loaded model",
                "cache_usage": "unprobed", "native_prefill_timing": "unavailable in this adapter",
            }, indent=2))
            return 0
        if config.backend.model not in models:
            raise BackendError("Configured model ID is missing from the models route. Run discover.")
        _remote_notice(config)
        sample = await backend.complete([{"role": "user", "content": "Reply with the word ready."}], 8)
        print(json.dumps({
            "model_list": "available", "selected_model": config.backend.model,
            "streaming": sample.success, "ttft_s": sample.ttft_s,
            "prompt_usage": sample.server_input_tokens is not None,
            "completion_usage": sample.generated_tokens is not None,
            "cached_input_usage": sample.cached_input_tokens is not None,
            "native_prefill_timing": "unavailable in this adapter",
            "error": sample.error_message, "timeout_stage": sample.timeout_stage,
            "telemetry_enabled": config.telemetry, "nvidia_smi_available": bool(shutil.which("nvidia-smi")),
            "client": hardware(config.machine_label, config.gpu_model),
        }, indent=2))
        if sample.cancelled:
            return EXIT_INTERRUPT
        return 0 if sample.success else EXIT_FAILURE


async def _run(args: argparse.Namespace, config: RunConfig) -> int:
    _require_model(config)
    resume = args.command == "resume"
    live = args.command == "live-smoke"
    if resume:
        saved = json.loads((args.directory / "metadata.json").read_text(encoding="utf-8"))
        if saved["profile"] == QUALIFICATION_PROFILE:
            raise ValueError("Qualification stops for review and cannot be resumed into a larger stage.")
    if live:
        workload = config.workload.model_copy(update={
            "contexts": None, "initial_contexts": None, "increments": None,
            "decode_output_budgets": None, "short_output_tokens": None, "incremental_steps": None,
        })
        config = config.model_copy(update={"workload": workload, "repetitions": None, "warmups": None})
    counter = TokenCounter.from_config(config)
    if not resume and not live and args.profile == QUALIFICATION_PROFILE:
        make_plan(config, args.profile, args.benchmark)
        directory = create_run(config.output_dir)
        print(f"Run directory: {directory}", flush=True)
        status = await run_qualification(directory, config, counter)
        with run_lock(directory):
            output = render_run(directory)
        print(f"Status: {status}\nReport: {output}")
        return 0 if status == "complete" else EXIT_INTERRUPT if status == "interrupted" else EXIT_FAILURE
    async with OpenAIBackend(config.backend) as backend:
        if resume:
            directory = args.directory
            metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        else:
            profile, selected = ("smoke", None) if live else (args.profile, args.benchmark)
            make_plan(config, profile, selected)
            directory = create_run(config.output_dir)
            metadata = initialize(directory, config, profile, selected, counter)
        print(f"Run directory: {directory}", flush=True)
        _remote_notice(config)
        status = await run_trials(directory, config, metadata, backend, counter)

    try:
        with run_lock(directory):
            output = render_run(directory)
    except (ValueError, OSError, ImportError) as error:
        print(f"Could not render report: {error}", file=sys.stderr)
        return EXIT_INTERRUPT if status == "interrupted" else EXIT_FAILURE
    print(f"Status: {status}\nReport: {output}")
    if status == "interrupted":
        return EXIT_INTERRUPT
    if status == "complete_with_failures" or status == "context_limit_exceeded":
        return EXIT_FAILURE
    if status != "complete":
        print("Use resume to continue with the saved plan.", file=sys.stderr)
        return EXIT_INCOMPLETE
    if live:
        rows = read_requests(directory)
        decodes = [row for row in rows if row.trial.benchmark == "decode" and not row.trial.warmup]
        if not any(row.observation.decode_tokens_s is not None for row in decodes):
            print("Live smoke did not observe enough streamed output and reported tokens to measure decode.",
                  file=sys.stderr)
            return EXIT_FAILURE
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "desktop-baseline":
            config = load_config(args.config)
            directory = create_run(args.output_dir)
            print(f"Baseline directory: {directory}", flush=True)
            status = asyncio.run(run_baseline(directory, config, args.manifest, args.asset_evidence, args.replay_from))
            output = render_baseline(directory)
            print(f"Status: {status}\nReport: {output}")
            return 0 if status == "complete" else EXIT_INTERRUPT if status == "interrupted" else EXIT_FAILURE
        if args.command == "report":
            with run_lock(args.directory):
                meta = json.loads((args.directory / "metadata.json").read_text(encoding="utf-8"))
                print(render_baseline(args.directory) if meta.get("suite") == "desktop-baseline-v1"
                      else render_run(args.directory))
            return 0
        if args.command == "compare":
            output = args.output or args.left.parent / f"compare-{args.left.name}-{args.right.name}.html"
            if output.suffix.lower() != ".html":
                raise ValueError("Comparison output must be an HTML file.")
            path, count = compare_runs(args.left, args.right, output)
            print(f"Configuration differences: {count}\nComparison: {path}")
            return 0
        if args.command == "resume":
            config = load_config(args.directory / "config.yaml")
            overrides = {key: value for key, value in {
                "max_requests": args.max_requests, "max_duration_s": args.max_duration_s,
            }.items() if value is not None}
            config = RunConfig.model_validate(config.model_dump() | overrides)
        else:
            config = load_config(args.config)
            if args.model is not None:
                backend = config.backend.model_dump() | {"model": args.model}
                config = RunConfig.model_validate(config.model_dump() | {"backend": backend})
            if getattr(args, "output_dir", None) is not None:
                config.output_dir = args.output_dir
        if args.command in {"discover", "doctor"}:
            return asyncio.run(_discover_or_doctor(args, config))
        if args.command == "validate":
            _require_model(config)
            _remote_notice(config)
            directory, status = asyncio.run(validate(config))
            print(f"Status: {status}\nMeasurements: {directory / 'measurements.csv'}")
            return 0 if status == "complete" else EXIT_INTERRUPT if status == "interrupted" else EXIT_FAILURE
        return asyncio.run(_run(args, config))
    except KeyboardInterrupt:
        return EXIT_INTERRUPT
    except ValidationError as error:
        for issue in error.errors(include_url=False, include_input=False, include_context=False):
            print(f"Configuration error at {'.'.join(map(str, issue['loc']))}: {issue['msg']}",
                  file=sys.stderr)
        return EXIT_CONFIG
    except (ValueError, OSError, BackendError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return EXIT_FAILURE if isinstance(error, BackendError) else EXIT_CONFIG
