# Measurement methodology

## Context sizing and reproducibility

`backend.configured_context_window` records the model server's externally managed capacity. A trial's `target_input_tokens` specifies a desired prompt length. Its `max_output_tokens` caps generation and reserves capacity independently. The client uses the smaller of the input target and the configured window minus the output cap and safety margin. It records both that input budget and the local estimate, including the configured chat-template allowance for the first message and each appended message. Incremental series omit steps that would run beyond the available boundary. A server-reported input count plus output budget above the configured window is recorded and stops the invocation.

With a matching local tokenizer the client encodes each message's text without special tokens, adds the configured overhead, and persists the tokenizer SHA-256. Engine rendering can still produce a different token count. The fallback counts roughly one token per three UTF-8 bytes, with additional template and safety allowances. Tune these values against server usage before testing near capacity. Target and local count are estimates of the workload size. Server-reported prompt use is the measured token count when available.

The seed, plan, namespace, generation version and prefix key reproduce synthetic prompts without recording their text. The SHA-256 in each request covers its canonical JSON message array. A stable namespace across hosts gives identical workloads with matching settings. A fresh namespace per run reduces overlap with earlier requests. Fresh prefixes can still share template tokens and incidental subword prefixes.

## Cache preparation

- **Cold prefill and decode.** Each trial has a unique identifier at the start of the first user message. A cold trial with zero reported cached tokens is verified at the API accounting level. An absent counter yields a best-effort cache miss. Positive counts record observed reuse.
- **Warm cache.** Each repetition sends the same message array twice consecutively with the same output cap. The first request is the initial observation. Positive cached-token counts establish observed reuse. TTFT reduction is initial TTFT minus repeat TTFT for successful pairs in the same invocation. A warm-up executes its own pair with its own prefix.
- **Incremental prefill.** Each series starts with a fixed first message and appends synthetic assistant/user pairs. The earlier message objects remain byte-identical. Engine templates can change the generation suffix between requests. Synthetic assistant turns hold the workload constant and can differ from a real agent's replay of generated reasoning and tool calls.
- **Resume.** The saved plan skips completed trial IDs, including measured failures. Cancelled trials can be attempted again. For a partially completed cache series, the runner replays prior steps under the saved prefix before dispatching the first pending step. Preparation attempts count toward the invocation budget and stay out of measured summaries. Cache residency from the interrupted process can still affect the resumed invocation. No server reset is performed.

## Clock and rate definitions

Elapsed timings use the client monotonic performance clock. First SSE latency starts at request dispatch and ends at the first complete data event. TTFT is the time until the first nonempty generated text, reasoning, refusal, or generated tool-name/argument delta. Visibility and reasoning latencies are also available separately. Heartbeats and role metadata do not count as generated output. Event intervals include terminal and usage events. Client-side TTFT includes serialization, connection, queuing, network, prefill, any hidden initial work, and event delivery.

- **Effective input throughput** equals reported uncached input tokens divided by client TTFT. It combines prefill with request and delivery latency.
- **Engine-reported prefill throughput** is a separate optional metric. The initial adapter leaves it unavailable.
- **Client-observed decode throughput** estimates `(reported completion tokens − 1) / (last generated event time − first generated event time)`. The first event is treated as though it delivered one token. Server batching, hidden tokens and speculative decoding can affect the estimate. The value is absent for a single timed generation event, missing usage, or an unsuccessful stream.
- **End-to-end output throughput** divides reported completion tokens by total client request duration. Cache reuse is cached input over total input when both counts are available.

Missing counters remain null. A successful stream requires generated output, a recognized finish reason, and the SSE terminator. Partial observations are retained after failure. Summaries count measured outcomes, use successful trials for performance statistics, and use linearly interpolated quantiles and sample standard deviation. P50, p90 and p95 are exploratory below 20 usable observations. A zero timeout count can coexist with configuration errors, backend failures, or cancellations.

## Resource telemetry

Optional telemetry samples unprivileged system-wide CPU, available-memory-derived usage, swap/pagefile, and disk counter deltas. If `nvidia-smi` is present, it can include GPU utilization, VRAM, temperature and power. Apple Silicon uses system memory and swap statistics. Separate Apple GPU utilization, temperature and power counters are unavailable in the MVP. Run telemetry locally on each inference host for hardware comparisons, and use consistent sampling settings. Very short runs may finish before the first periodic sample.
