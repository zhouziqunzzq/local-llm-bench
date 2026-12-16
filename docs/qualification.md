# Desktop long-context qualification

The `long-context-qualification` profile sends exactly one mixed-content cold request per stage at input targets of 8,192, 16,384, 32,768, 65,536, 131,072, 196,608, and 245,760 tokens. Each request caps output at 64 tokens and sends `reasoning_effort: none`. The configured server context remains 262,144 tokens. The native Windows client verifies the pinned model revision, quantization, resident context and supported reasoning option via the Magnitude CLI.

## Run and stop rules

Use native Windows Python on the desktop hosting Magnitude. The config points to the tokenizer and embedded chat template preserved from the [instrumentation validation](instrumentation.md). Run from the repository root with the optional tokenizer dependencies installed, a free native Windows output directory, and an idle Magnitude server.

```powershell
localllmbench run --profile long-context-qualification --config configs/desktop-long-context-qualification.yaml --output-dir "$env:TEMP\localllmbench-qualification"
```

The runner checks the local service first. It stops only the pinned model, waits for Magnitude to confirm it is unloaded, and samples the quiet host for 15 seconds. It then loads the same model, confirms the resident allocation, and samples another 15 seconds before generation. These are system-wide samples with the Magnitude service available. The model, drafter and context settings are left configured as found.

Each prompt gets an independent deterministic prefix derived from the run namespace. The runner checks the local rendered token count before dispatch and compares the target with server-reported usage after completion. A reported zero verifies the cache miss at the API level. Missing cache usage leaves a best-effort miss. If the server reports reuse, the cold qualification stops. Other stop conditions include sizing mismatch, missing usage, reasoning output despite the override, an interrupted stream, a backend failure, a client timeout, and an unsuccessful post-stage probe. The profile has a 1,200-second per-request ceiling and a 5,400-second overall budget. Success remains success within those bounds even if TTFT is high.

The post-stage probe uses Magnitude's documented `/health` and `/inference/v1/models` routes to check responsiveness without inference. The request row is flushed before the probe. The runner retains all attempted stages and has no resume path into a larger context. [Magnitude model lifecycle](https://github.com/magnitudedev/magnitude/blob/main/docs/models.mdx) · [Magnitude API endpoints](https://github.com/magnitudedev/magnitude/blob/main/docs/api/endpoints.mdx)

## Read the report

`report.html` and `summary.json` distinguish actual server token counts, independent cache counters, TTFT, output counts, request completion and probe outcomes. Magnitude's backend HTTP or stream failure is separate from a client-side timeout. Telemetry includes RAM, VRAM, GPU utilization, temperature and power where available, pagefile occupancy, disk throughput and cumulative disk bytes. Optional Windows PDH counters report system memory pages read and written per second. Paging can include mapped files, so these counters measure system paging activity. Disk-byte totals use the first and last telemetry samples of each phase. Peaks can miss events between samples. [Microsoft Windows paging guidance](https://learn.microsoft.com/en-us/troubleshoot/windows-client/performance/how-to-determine-the-appropriate-page-file-size-for-64-bit-versions-of-windows)

`configs/desktop-baseline-v1.yaml` specifies a future experiment plan. It covers cold and warm context scaling, incremental prefill, sustained decode, and sequential round-robin cache retention across sessions. Cache retention is specified for a future executor. Candidate case sizes require qualification review before any baseline execution.
