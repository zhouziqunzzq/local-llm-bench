"""Deterministic, sequential trial plans for the supported benchmarks."""
from .config import Benchmark, PROFILES, QUALIFICATION_PROFILE, RunConfig
from .schemas import Trial

WORKLOAD_VERSION = 2


def make_plan(config: RunConfig, profile_name: str, selected: Benchmark | None = None) -> list[Trial]:
    profile = PROFILES[profile_name]
    workload = config.workload
    capacity = config.backend.configured_context_window
    if capacity is None:
        raise ValueError("Set backend.configured_context_window to the capacity of the loaded model.")
    if profile_name == QUALIFICATION_PROFILE:
        if (
            selected is not None or config.repetitions not in (None, 1) or config.warmups not in (None, 0)
            or (workload.contexts is not None and tuple(workload.contexts) != profile.contexts)
            or workload.short_output_tokens not in (None, 64) or workload.content not in (None, "mixed")
        ):
            raise ValueError("Qualification uses the fixed mixed-content plan with seven cold requests.")
        if capacity < max(profile.contexts) + profile.short_output_tokens + workload.context_safety_margin_tokens:
            raise ValueError("The qualification targets and output cap must fit the configured context.")
    benchmarks = (selected,) if selected else profile.benchmarks
    contexts = workload.contexts or profile.contexts
    if workload.contexts is None and profile_name in {"full", "long-context"}:
        contexts = sorted({size for size in contexts if size <= capacity} | {capacity})
    warmups = profile.warmups if config.warmups is None else config.warmups
    repetitions = profile.repetitions if config.repetitions is None else config.repetitions
    short = workload.short_output_tokens or profile.short_output_tokens
    content = workload.content or profile.content
    initial = workload.initial_contexts or profile.initial_contexts
    if selected == "incremental-prefill" and workload.contexts and not workload.initial_contexts:
        initial = workload.contexts
    steps = workload.incremental_steps or profile.incremental_steps
    overhead = workload.chat_template_overhead_tokens
    margin = workload.context_safety_margin_tokens
    plan: list[Trial] = []

    def add(benchmark: Benchmark, size: int, output: int, increment: int | None = None) -> None:
        if capacity - margin - output < overhead + 64:
            raise ValueError(f"Context window is too small for {benchmark} with {output} output tokens.")
        for rep in range(-warmups, repetitions):
            series = f"{benchmark}/{size}/{output}/{increment or 0}/{rep}"
            conditions = {
                "cold-prefill": ["cold"], "decode": ["decode"],
                "warm-cache": ["initial", "repeat"],
                "incremental-prefill": ["initial"] + ["append"] * steps,
            }[benchmark]
            for step, condition in enumerate(conditions):
                target = size + step * (increment or 0)
                if step and increment and target > capacity - margin - output:
                    break
                plan.append(Trial(
                    id=f"{series}/{step}", benchmark=benchmark, series=series,
                    condition=condition, repetition=rep, step=step, warmup=rep < 0,
                    target_input_tokens=target, max_output_tokens=output,
                    generation_seed=workload.seed, content_type=content, increment_tokens=increment,
                ))
                if len(plan) > 100_000:
                    raise ValueError("Trial plan exceeds 100,000 entries. Reduce configured trial counts.")

    for benchmark in benchmarks:
        if benchmark == "incremental-prefill":
            for context in sorted(set(initial)):
                for increment in sorted(set(workload.increments or profile.increments)):
                    add(benchmark, context, short, increment)
        elif benchmark == "decode":
            for context in sorted(set(workload.contexts or profile.decode_contexts)):
                for output in sorted(set(workload.decode_output_budgets or profile.decode_output_budgets)):
                    add(benchmark, context, output)
        else:
            for context in sorted(set(contexts)):
                add(benchmark, context, short)
    return plan
