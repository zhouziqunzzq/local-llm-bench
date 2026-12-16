# Instrumentation validation on the RTX 5070 desktop

LocalLLMBench 0.2 used native Windows AMD64 Python 3.14.3 over loopback to Magnitude service 0.3.34. The model was AtomicChat Qwen4 35B A3B Uncensored, AD-Q4_K_M GGUF, Hugging Face revision `dbc6fe05b1d4f517c2a7f166f092b7ff91c844fd`. The config records the stated 262,144-token server window. The validation suite completed 50 requests, and a separate cache check completed four. These were validation runs with one observation per condition.

## Prompt sizing

The v0.1 estimator uses about three UTF-8 bytes per token and a fixed message framing allowance. It overestimated prompt size across all five synthetic formats. The local counter now renders the chat template and generation suffix before encoding. It persists both asset fingerprints and can fit an empirical correction from streamed prompt usage when a matching template is unavailable or differs from the serving implementation.

The tested template was extracted from the loaded Q4_K_M shard. The [published Qwen4 compatibility tokenizer](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/419177e/tokenizer-compat) has the same 247,587 merges in the same order, and its 248,077 available vocabulary IDs matched the corresponding GGUF IDs. The GGUF contains 248,320 vocabulary entries. The text template and tokenizer matched server usage on the validation prompts. The documented [Magnitude token-count route](https://github.com/magnitudedev/magnitude/blob/main/docs/api/endpoints.mdx) returned 28 on a short Anthropic-format probe, matching the local rendering of that text. The benchmark validation used OpenAI Chat Completions usage fields.

| Content | Before, server counts at targets 256 / 1,024 / 4,096 / 8,192 | After, local and server counts | Mean absolute percent error before |
| --- | --- | --- | ---: |
| Prose | 208 / 760 / 2,961 / 5,947 | 256 / 1,024 / 4,096 / 8,192 | 24.91% |
| Code | 218 / 879 / 3,564 / 7,136 | 256 / 1,024 / 4,096 / 8,192 | 13.72% |
| JSON records | 244 / 933 / 3,738 / 7,480 | 256 / 1,024 / 4,096 / 8,192 | 7.75% |
| Synthetic tool output | 217 / 850 / 3,426 / 6,868 | 256 / 1,024 / 4,096 / 8,192 | 16.19% |
| Mixed agent material | 214 / 847 / 3,411 / 6,847 | 256 / 1,024 / 4,096 / 8,192 | 16.71% |

Mean absolute error fell from **554.6 tokens (15.86%) to 0 tokens** across 20 held-out prompts. The largest before error was 2,245 tokens. The local candidate also matched reported usage on the original calibration prompts. This deployment used the local tokenizer and template directly. When a correction is needed, `validate` saves it as `calibration.json` with model and token-counter provenance.

## Incremental prefix and cache preparation

Each cold probe starts with a fresh deterministic nonce at the front of the first user message. Magnitude reported zero cached tokens on all 40 single-prompt calibration probes. A reported zero verifies a cold result at the API accounting level. Without a counter, a fresh prompt is a best-effort miss and an expected reuse request remains unverified.

The controlled incremental sequence sent 1,024, 1,536, and 2,048 input tokens. Consecutive server counts grew by exactly 512. Rebuilding the original payloads from the saved seed and namespace reproduced their hashes and confirmed locally rendered shared prefixes of all 1,024 and 1,536 previous tokens. Magnitude reported 0 and 1,024 cached tokens on those two appends. The shared prefix describes the input. The reported cache counter describes what the engine reused.

The warm checks repeated the same message payload and output budget. At 1,024 tokens with a four-token output cap, the repeat reported zero cached tokens even though TTFT fell from 2.115 to 1.751 seconds. With an eight-token cap, the follow-up pairs showed:

| Input tokens | Cached on initial / repeat | Initial / repeat TTFT |
| ---: | ---: | ---: |
| 2,048 | 0 / 2,047 | 2.123 / 0.351 s |
| 4,096 | 0 / 4,095 | 2.403 / 0.412 s |

The cause of the 1,024-token miss remains undetermined.

## Streaming measurements

The default-reasoning probe received its first SSE event at 0.85624 s, reasoning at 0.85628 s, and visible answer text at 1.11492 s. It finished normally with 16 reported completion tokens. The engine emitted reasoning deltas while leaving the reasoning-token usage breakdown unavailable. Counts of streamed events stay separate from token counts.

The visible-only decode check used `reasoning_effort: none`, 1,024 reported input tokens, and a 512-token budget. Magnitude generated all 512 tokens over a 12.98 s delivery window at **39.36 tokens/s**. End-to-end output throughput was **34.30 tokens/s** over 14.93 s. The first visible answer arrived at 1.937 s. This checks sustained decode with reasoning disabled.

Five short streams delivered their generated events in under 50 ms. One four-token sample arrived within 58 microseconds after the first generated event, inflating the prior rate calculation. The implementation now leaves decode throughput unavailable for such delivery bursts, labels brief and sustained samples, and retains underlying timings, usage and end-to-end rate. The original raw capture and its derived values are preserved. A separate timing evidence file applies the new classification to the saved observations.

## Native Windows telemetry

All 151 telemetry samples contained CPU, system RAM, pagefile/swap, NVIDIA VRAM, disk read/write rates, GPU utilization, temperature, and power. Used RAM ranged from 29.64 to 30.16 GiB out of 31.93 GiB reported to Windows. VRAM ranged from 10,566 to 11,551 MiB out of 12,227 MiB. Disk counters provided system-wide throughput. These values include other host activity.

The native benchmark runner uses a Windows file lock. The WSL UNC share rejected it during setup for the supplemental check, before inference. Writing that run to native Windows storage and copying the completed bundle back succeeded. Use a native Windows output directory for the desktop baseline.

## Recommended baseline configuration

- Use native Windows Python and Magnitude loopback with the verified tokenizer and embedded template. Copy the assets to the comparison host and match their SHA-256 values. Record model revision, Magnitude version, quantization, the externally configured context capacity, and inference settings.
- Use temperature 0, fixed seeds and matching namespaces for equivalent payloads across hosts. Use a fresh namespace for a new campaign and compare cases by payload hash and actual reported input count.
- Keep default reasoning behavior for agent-style TTFT comparisons. Keep the explicitly disabled-reasoning decode control as its own case. Retain observed cache counts, synthetic prefixes, timeouts and first-visible timing alongside TTFT.
- Before sweeping long contexts, check reported prompt sizes and completion reliability at the next larger sizes and near the configured boundary. Text-only parity through 8,192 tokens leaves the long-context window, real DSH tool messages, allocator effects, and macOS behavior for later validation.
- Match warm-up counts, repetition schedules, output budgets, run limits, and telemetry cadence across machines. Use repeated measurements and keep p95 exploratory for small samples.

## Preserved local artifacts

- Original smoke from commit `5c68ca9` in `results/20261216T044403Z-4999342d5e`.
- Native instrumentation in `results/20261216T050018Z-db8833e6d3`, including request and telemetry JSONL, before/after CSV, summary, and separate prefix and timing evidence.
- Native warm cache follow-up in `results/20261216T050550Z-1413deaba8`.
- Tokenizer/template provenance and configuration in `results/calibration-assets`.
- Artifact checksums in `results/instrumentation-SHA256SUMS`.
