"""Synthetic prompt content, token estimation, and boundary handling."""
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

from .config import Content, RunConfig
from .schemas import Trial

SERVICES = ("indexer", "ledger", "scheduler", "warehouse", "registry", "observer", "catalog")
OBJECTS = ("replica", "batch", "manifest", "queue", "snapshot", "partition", "checkpoint")
ACTIONS = ("inspected", "restarted", "compared", "verified", "reconciled", "isolated", "updated")
CAUSES = (
    "a mismatch between the manifest and the stored checkpoint",
    "an increase in processing latency after the rollout",
    "a backlog that accumulated during the scheduled maintenance window",
    "an incomplete transition between storage tiers",
    "a discrepancy in retention settings across worker pools",
    "a difference between the expected and observed batch sizes",
)
OUTCOMES = ("needs a second review", "was resolved after validation", "remains under observation",
            "will be checked during the next scheduled job", "was recorded for follow-up")


def digest(value: str | bytes) -> str:
    data = value.encode("utf-8") if isinstance(value, str) else value
    return hashlib.sha256(data).hexdigest()


class TokenCounter:
    def __init__(self, path: Path | None):
        self.tokenizer = None
        self.fingerprint = None
        if path is not None:
            try:
                from tokenizers import Tokenizer
            except ImportError:
                raise ValueError("Install LocalLLMBench with the tokenizer extra to use tokenizer_file.") from None
            data = path.read_bytes()
            self.fingerprint = digest(data)
            try:
                self.tokenizer = Tokenizer.from_buffer(data)
                self.tokenizer.no_truncation()
                self.tokenizer.no_padding()
            except Exception:
                raise ValueError("Could not load the configured tokenizer.json.") from None

    @property
    def name(self) -> str:
        return "local_tokenizer_plus_template_allowance" if self.tokenizer else "heuristic_utf8_bytes_per_3"

    def count(self, text: str) -> int:
        if self.tokenizer is not None:
            return len(self.tokenizer.encode(text, add_special_tokens=False).ids)
        return (len(text.encode("utf-8")) + 2) // 3


@dataclass
class Workload:
    messages: list[dict[str, str]]
    estimated_input_tokens: int
    input_budget_tokens: int
    template_allowance_tokens: int
    content_hash: str
    prefix_key: str


def _block(rng: random.Random, kind: Content, index: int) -> str:
    if kind == "mixed":
        kind = ("prose", "code", "json", "tool-output")[index % 4]
    service = rng.choice(SERVICES)
    item = rng.choice(OBJECTS)
    action = rng.choice(ACTIONS)
    ticket = rng.randrange(100000, 999999)
    duration = rng.randrange(15, 15000)
    if kind == "code":
        return (
            f"# {service}: {action} {item} after incident {ticket}\n"
            f"def check_{service}_{index}(records):\n"
            f"    return [record for record in records if record['{item}_latency'] > {duration}]\n"
        )
    if kind == "json":
        return json.dumps({"ticket": ticket, "service": service, "resource": item, "action": action,
                           "latency_ms": duration, "observation": rng.choice(CAUSES)}) + "\n"
    if kind == "tool-output":
        return (f"$ audit --service {service} --resource {item} --ticket {ticket}\n"
                f"elapsed_ms={duration} action={action} result={rng.choice(OUTCOMES)}\n")
    return (f"In review {ticket}, the {service} team {action} the {item} after "
            f"{rng.choice(CAUSES)}. The check took {duration} ms and {rng.choice(OUTCOMES)}.\n")


def _fit(text: str, rng: random.Random, kind: Content, budget: int, counter: TokenCounter) -> str:
    if counter.count(text) > budget:
        raise ValueError("Token budget is too small for the benchmark instruction and prefix.")
    # Grow by approximate character count, then fit with the configured token counter.
    parts = [text]
    length = len(text)
    index = 0
    while length < budget * 4 + 256:
        part = _block(rng, kind, index)
        parts.append(part)
        length += len(part)
        index += 1
    candidate = "".join(parts)
    low, high = len(text), len(candidate)
    while low < high:
        mid = (low + high + 1) // 2
        if counter.count(candidate[:mid]) <= budget:
            low = mid
        else:
            high = mid - 1
    return candidate[:low]


def build_workload(trial: Trial, config: RunConfig, counter: TokenCounter, namespace: str) -> Workload:
    settings = config.workload
    capacity = config.backend.configured_context_window
    if capacity is None:
        raise ValueError("Set backend.configured_context_window before constructing workloads.")
    available = capacity - trial.max_output_tokens - settings.context_safety_margin_tokens
    budget = min(trial.target_input_tokens, available)
    prefix_key = digest(f"{namespace}/{trial.generation_seed}/{trial.series}")[:24]
    if trial.benchmark == "decode":
        instruction = "Generate a numbered operations log with hundreds of detailed entries. Keep going."
    else:
        instruction = "Respond to the following project material with a concise operations summary."
    initial_target = trial.target_input_tokens - trial.step * (trial.increment_tokens or 0)
    initial_budget = min(initial_target, available)
    allowance = settings.chat_template_overhead_tokens
    initial_text = _fit(
        f"{prefix_key}\n{instruction}\n", random.Random(f"{prefix_key}/initial"),
        trial.content_type, initial_budget - allowance, counter,
    )
    messages = [{"role": "user", "content": initial_text}]
    estimated = allowance + counter.count(initial_text)
    for turn in range(1, trial.step + 1) if trial.increment_tokens else ():
        assistant = "Acknowledged. I have recorded that material."
        turn_target = min(initial_target + turn * trial.increment_tokens, available)
        assistant_cost = counter.count(assistant)
        added_template = 2 * settings.chat_template_overhead_tokens
        update = _fit(
            "Review this additional project material.\n", random.Random(f"{prefix_key}/{turn}"),
            trial.content_type, turn_target - estimated - assistant_cost - added_template, counter,
        )
        messages.extend(({"role": "assistant", "content": assistant}, {"role": "user", "content": update}))
        estimated += assistant_cost + added_template + counter.count(update)
        allowance += added_template
    if estimated > budget:
        raise ValueError("Estimated request exceeds its configured context budget.")
    return Workload(messages, estimated, budget, allowance,
                    digest(json.dumps(messages, sort_keys=True, separators=(",", ":"))), prefix_key)
