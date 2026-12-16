"""Client-derived rates and statistical summaries."""
from collections import defaultdict
from statistics import fmean, stdev

from .schemas import Observation, RequestResult

METRICS = (
    "first_event_s", "ttft_s", "first_reasoning_s", "first_visible_s", "first_refusal_s", "duration_s",
    "server_input_tokens", "cached_input_tokens", "uncached_input_tokens", "generated_tokens",
    "reasoning_tokens", "effective_input_tokens_s", "native_prefill_tokens_s",
    "decode_tokens_s", "decode_window_s", "end_to_end_output_tokens_s", "cache_reuse_rate",
)


def derive_rates(result: Observation) -> None:
    inputs, cached, output = result.server_input_tokens, result.cached_input_tokens, result.generated_tokens
    if inputs is not None and cached is not None:
        if cached <= inputs:
            result.uncached_input_tokens = inputs - cached
            if inputs:
                result.cache_reuse_rate = cached / inputs
        else:
            result.cached_input_tokens = None
    if not result.success:
        return
    if result.uncached_input_tokens is not None and result.ttft_s:
        result.effective_input_tokens_s = result.uncached_input_tokens / result.ttft_s
    if output is not None and result.duration_s > 0:
        result.end_to_end_output_tokens_s = output / result.duration_s
    first, last = result.ttft_s, result.last_generated_s
    if first is None or last is None:
        return
    result.decode_window_s = last - first
    result.decode_tokens_s = None
    if result.generated_events == 1 or last <= first:
        result.decode_sample = "single_event"
    elif result.decode_window_s < 0.05:
        result.decode_sample = "burst"
    elif output is not None and output > 1:
        result.decode_sample = "sustained" if output >= 128 and result.decode_window_s >= 1 else "brief"
        result.decode_tokens_s = (output - 1) / result.decode_window_s


def describe(values: list[float]) -> dict:
    ordered = sorted(values)
    count = len(ordered)

    def percentile(fraction: float) -> float:
        index = (count - 1) * fraction
        lower = int(index)
        return ordered[lower] + (ordered[min(lower + 1, count - 1)] - ordered[lower]) * (index - lower)

    return {
        "n": count,
        "mean": fmean(ordered) if count else None,
        "p50": percentile(0.5) if count else None,
        "p90": percentile(0.9) if count else None,
        "p95": percentile(0.95) if count else None,
        "min": ordered[0] if count else None,
        "max": ordered[-1] if count else None,
        "stdev": stdev(ordered) if count > 1 else None,
        "exploratory_percentiles": 0 < count < 20,
    }


def measured_rows(rows: list[RequestResult]) -> list[RequestResult]:
    latest = {row.trial.id: row for row in rows if not row.preparation and not row.trial.warmup}
    return list(latest.values())


def group_key(row: RequestResult) -> tuple:
    trial = row.trial
    return (
        trial.benchmark, trial.condition, trial.target_input_tokens, trial.max_output_tokens,
        trial.increment_tokens, trial.step,
    )


def summarize(rows: list[RequestResult]) -> dict:
    groups = defaultdict(list)
    pairs = {}
    for row in measured_rows(rows):
        groups[group_key(row)].append(row)
        if row.trial.benchmark == "warm-cache":
            pairs.setdefault(row.trial.series, {})[row.trial.condition] = row
    reduction = defaultdict(list)
    for pair in pairs.values():
        first, warm = pair.get("initial"), pair.get("repeat")
        if first and warm and first.invocation == warm.invocation:
            if first.observation.success and warm.observation.success:
                reduction[group_key(warm)].append(first.observation.ttft_s - warm.observation.ttft_s)

    results = []
    for key, group in groups.items():
        benchmark, condition, target, output, increment, step = key
        successes = [row.observation for row in group if row.observation.success]
        results.append({
            "benchmark": benchmark, "condition": condition, "target_input_tokens": target,
            "max_output_tokens": output, "increment_tokens": increment, "step": step,
            "requests": len(group), "success_rate": len(successes) / len(group),
            "timeouts": sum(row.observation.timeout_stage is not None for row in group),
            "timeout_rate": sum(row.observation.timeout_stage is not None for row in group) / len(group),
            "cancellations": sum(row.observation.cancelled for row in group),
            "context_limit_exceeded": sum(row.context_limit_exceeded for row in group),
            "cache_reported_zero": sum(row.cache_status == "reported-zero" for row in group),
            "cache_observed_hit": sum(row.cache_status == "observed-hit" for row in group),
            "estimated_input_tokens": describe([row.estimated_input_tokens for row in group
                                                if row.estimated_input_tokens is not None]),
            "reported_appended_tokens": describe([row.reported_appended_tokens for row in group
                                                  if row.reported_appended_tokens is not None]),
            "ttft_reduction_s": describe(reduction[key]),
            **{name: describe([value for record in successes
                               if (value := getattr(record, name)) is not None]) for name in METRICS},
        })
    return {
        "measured_trials": sum(len(group) for group in groups.values()),
        "warmup_attempts": sum(row.trial.warmup and not row.preparation for row in rows),
        "preparation_attempts": sum(row.preparation for row in rows),
        "persisted_attempts": len(rows),
        "groups": results,
    }
