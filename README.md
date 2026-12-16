# LocalLLMBench

LocalLLMBench measures streaming LLM inference over an OpenAI-compatible HTTP API. The initial release focuses on long-context TTFT, cold and repeated prompts, incremental prefill, and decode throughput. It saves request-level timings and failures and generates an offline report.

## Install

Use Python 3.11 or newer. Run these commands from the repository root.

**Windows x64 (PowerShell)**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[test]'
.\.venv\Scripts\python.exe -m pytest
Copy-Item configs/example.yaml configs/local.yaml
```

Use `.\.venv\Scripts\localllmbench.exe` in place of `localllmbench` below, or activate the environment in PowerShell. Use the selector for your installed Python version if different.

**macOS ARM64 / Linux x64 or ARM64**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest
cp configs/example.yaml configs/local.yaml
```

The automated test suite uses mocked responses and can run while Magnitude is offline. Install `.[test,tokenizer]` if you have a matching local `tokenizer.json`.

## Validate prompt sizing

After smoke, use `localllmbench validate --config configs/local.yaml` for a bounded, separate instrumentation check. The suite covers five content types at input targets from 256 to 8,192 tokens, incremental prefixes, cache counters, reasoning and visible-output events, and a 512-token decode budget. Configure `workload.tokenizer_file` and `workload.chat_template_file` when matching local assets are available. The command compares that candidate count with server usage and saves an empirical correction when needed. It writes per-request JSONL, telemetry, and a CSV suitable for checking the before/after counts. See [instrumentation and desktop baseline configuration](docs/instrumentation.md).

The [long-context qualification](docs/qualification.md) is a separate native Windows profile for Magnitude. It captures unloaded and resident resource baselines, then stages one independently prefixed cold request at each target. It writes partial results and stops at the first failed stage for review.

## Validate a loaded model

The example targets Magnitude on the same machine. For a LAN server change `backend.base_url` and set `backend.api_key_env` to the name of an environment variable containing its API key. Never place the key in the YAML. Use `discover` to find the exact model ID. Then set `backend.model` and copy the server's existing context capacity into `backend.configured_context_window`. Record the engine version, quantization, model revision and relevant settings when known.

```bash
localllmbench discover --config configs/local.yaml
localllmbench doctor --config configs/local.yaml
localllmbench live-smoke --config configs/local.yaml
```

`discover` lists models. `doctor` also sends a short streamed prompt. `live-smoke` uses the built-in smoke sizes and repetition count and requires an observed decode-rate sample. Magnitude may load an available model on the first completion, so make sure the intended model is ready before measuring steady-state inference. If a compatible backend rejects the optional usage request with HTTP 400 or 422, set `backend.include_usage: false`. Rates that require absent token totals stay unavailable.

## Run benchmarks

```bash
localllmbench run --config configs/local.yaml --profile smoke
localllmbench report results/RUN-ID
localllmbench resume results/RUN-ID
localllmbench compare results/WINDOWS-RUN results/MAC-RUN
```

| Profile | Default committed workload |
| --- | --- |
| `smoke` | Six requests, using small prompts and all four MVP benchmarks |
| `standard` | Base contexts through 32K across cold, warm, decode and incremental series |
| `long-context` | Base contexts starting at 32K and a boundary case at the configured window |
| `agent` | Incremental synthetic histories mixing prose, code, JSON and tool output |
| `full` | All four MVP benchmarks and the broadest context and decode budgets |

Review a live smoke report before selecting a longer profile. Set `workload.contexts`, `initial_contexts`, `increments`, `decode_output_budgets`, and `incremental_steps` to tune a run. For example, after smoke validation, use `run --profile standard --benchmark incremental-prefill --config configs/local.yaml`. Default execution is sequential. The first invocation and each resume have request and duration budgets. `resume --max-requests N --max-duration-s SECONDS` can increase those budgets when cache preparation would otherwise exhaust them.

Exit codes are 0 for success, 1 for benchmark/backend failure, 2 for configuration or input errors, 3 for an incomplete run stopped by a limit, and 130 for interruption. An incomplete run includes every request attempt recorded before the stop. The report includes reliability and unavailable metrics. Rows marked as preparation and warm-up trials stay out of measured summaries.

## Read the results

Each run contains `metadata.json`, `config.yaml`, `requests.jsonl`, `telemetry.jsonl`, `summary.json`, `summary.csv`, `report.html`, and `charts/`. Keep the charts next to the report when moving it. Reports and comparisons regenerate from the files offline.

For matching prompt payloads on different hosts, set the same `workload.namespace`, seed, sizing configuration, tokenizer and profile. An unset namespace varies between runs to reduce stale prefix reuse. Match weights, quantization, engine, context settings, and sampling, and record whether the benchmark client ran on the inference host. Telemetry describes the benchmark client. Run it on the server host for server hardware telemetry.

Multi-session cache pressure, structured agent tool-call replay, maximum-stable-context automation, concurrent benchmarking, and other backend integrations are planned. The MVP records failures at tested sizes and approximates incremental agent prefill with synthetic messages.

See [measurement methodology](docs/methodology.md) and [Magnitude compatibility](docs/magnitude.md).

## Official desktop baseline

The official runner is separate from qualification. It accepts the frozen
`configs/desktop-baseline-v1-frozen.yaml` manifest, the qualified machine's
backend config, and a native GGUF hash evidence file. It captures unloaded and
loaded memory baselines, then runs context scaling, incremental prefill with
generated assistant history, sustained decode, and round-robin session
retention. The raw log records each dispatched request, each failed or skipped
case, and the model's replies used in later conversational turns.

On native Windows the runner watches the inference port for non-loopback peers
and checks the serving-usage ledger around each measured request. It stops if
the audit finds competing inference, if the service is no longer responsive, or
when a disconnected or timed-out request leaves native work unverified. Disk
and paging counters measure system-wide activity. Connection and usage audits
observe traffic without changing firewall or Magnitude network settings.

For repeated use, work from the repository root and provide a native output
directory. Specify the prior run's `requests.jsonl` with `--replay-from` when
the cross-host comparison requires matching conversational payloads. Replay
uses the original visible assistant text to build subsequent prompts, verifies
the payload hashes, and still records the new candidate's generated responses.
The prompt recipe and model asset hashes remain identical across hosts.

The offline report includes individual measurements, sample counts, medians
and ranges. The baseline uses no counted warm-up inference. Its unloaded and
loaded resource sampling periods are labeled separately.
