"""Synthetic prompt content, token estimation, and boundary handling."""
import hashlib
import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .calibration import Calibration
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
    def __init__(self, path: Path | None, template_path: Path | None = None,
                 reasoning_effort: str | None = None):
        self.tokenizer = None
        self.template = None
        self.fingerprint = None
        self.template_fingerprint = None
        self.reasoning_effort = reasoning_effort
        if template_path is not None:
            if path is None:
                raise ValueError("A chat template requires tokenizer_file.")
            try:
                from .chat_template import compile_template
            except ImportError:
                raise ValueError("Install the tokenizer extra to render a chat template.") from None
            data = template_path.read_bytes()
            self.template_fingerprint = digest(data)
            try:
                self.template = compile_template(data.decode("utf-8"))
            except Exception:
                raise ValueError("Could not compile the configured chat template.") from None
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
        if self.template is not None:
            return "local_tokenizer_and_chat_template"
        return "local_tokenizer_plus_template_allowance" if self.tokenizer else "heuristic_utf8_bytes_per_3"

    def count(self, text: str) -> int:
        if self.tokenizer is not None:
            return len(self.tokenizer.encode(text, add_special_tokens=False).ids)
        return (len(text.encode("utf-8")) + 2) // 3

    def count_messages(self, messages: list[dict[str, str]], allowance: int) -> int:
        token_ids = self.rendered_ids(messages)
        if token_ids is not None:
            return len(token_ids)
        return sum(self.count(message["content"]) + allowance for message in messages)

    def rendered_ids(self, messages: list[dict[str, str]]) -> list[int] | None:
        if self.template is None:
            return None
        try:
            effort = self.reasoning_effort
            rendered = self.template.render(
                messages=messages, tools=None, add_generation_prompt=True,
                reasoning_effort=None if effort == "none" else effort,
                enable_thinking=False if effort == "none" else None,
            )
        except Exception:
            raise ValueError("Could not render the configured chat template for this workload.") from None
        return self.tokenizer.encode(rendered, add_special_tokens=False).ids

    @classmethod
    def from_config(cls, config: RunConfig):
        return cls(config.workload.tokenizer_file, config.workload.chat_template_file,
                   config.backend.reasoning_effort)

    def calibration_source(self, config: RunConfig) -> dict:
        backend = config.backend
        return {
            "model": backend.model, "engine": backend.engine, "engine_version": backend.engine_version,
            "model_revision": backend.model_revision, "quantization": backend.quantization,
            "configuration_label": backend.configuration_label, "reasoning_effort": backend.reasoning_effort,
            "method": self.name, "tokenizer_sha256": self.fingerprint,
            "template_sha256": self.template_fingerprint,
            "message_allowance": config.workload.chat_template_overhead_tokens if self.template is None else None,
        }


def load_calibration(config: RunConfig, counter: TokenCounter) -> Calibration | None:
    path = config.workload.calibration_file
    if path is None:
        return None
    calibration = Calibration.model_validate_json(path.read_bytes())
    if calibration.source != counter.calibration_source(config):
        raise ValueError("Calibration provenance differs from the configured model or token counter.")
    return calibration


def message_hash(messages: list[dict[str, str]]) -> str:
    return digest(json.dumps(messages, sort_keys=True, separators=(",", ":")))


@dataclass
class Workload:
    messages: list[dict[str, str]]
    estimated_input_tokens: int
    input_budget_tokens: int
    template_allowance_tokens: int
    content_hash: str
    prefix_key: str
    uncalibrated_input_tokens: int
    previous_content_hash: str | None = None
    estimated_appended_tokens: int | None = None
    previous_rendered_tokens: int | None = None
    shared_rendered_prefix_tokens: int | None = None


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


def _fit(text: str, rng: random.Random, kind: Content, budget: int,
         count: Callable[[str], int], size_hint: int) -> str:
    if count(text) > budget:
        raise ValueError("Token budget is too small for the benchmark instruction and prefix.")
    parts = [text]
    length = len(text)
    index = 0
    char_target = max(256, size_hint * 4 + 256)
    char_limit = max(char_target, size_hint * 32 + 4096)
    while char_target <= char_limit:
        while length < char_target:
            part = _block(rng, kind, index)
            parts.append(part)
            length += len(part)
            index += 1
        candidate = "".join(parts)
        if count(candidate) >= budget:
            break
        char_target *= 2
    else:
        raise ValueError("Token counter did not reach the requested budget as synthetic text grew.")
    low, high = len(text), len(candidate)
    while low < high:
        mid = (low + high + 1) // 2
        if count(candidate[:mid]) <= budget:
            low = mid
        else:
            high = mid - 1
    return candidate[:low]


def build_workload(trial: Trial, config: RunConfig, counter: TokenCounter, namespace: str,
                   calibration: Calibration | None = None) -> Workload:
    settings = config.workload
    capacity = config.backend.configured_context_window
    if capacity is None:
        raise ValueError("Set backend.configured_context_window before constructing workloads.")
    available = capacity - trial.max_output_tokens - settings.context_safety_margin_tokens
    budget = min(trial.target_input_tokens, available)
    prefix_key = digest(f"{namespace}/{trial.generation_seed}/{trial.series}")[:24]
    instruction = ("Generate a numbered operations log with hundreds of detailed entries. Keep going."
                   if trial.benchmark == "decode" else
                   "Respond to the following project material with a concise operations summary.")
    increment = trial.increment_tokens or 0
    initial_target = trial.target_input_tokens - trial.step * increment
    initial_budget = min(initial_target, available)
    allowance = settings.chat_template_overhead_tokens
    messages = []
    previous_hash = None
    previous_count = None
    previous_ids = None

    def count_raw(items: list[dict[str, str]]) -> int:
        return counter.count_messages(items, allowance)

    def estimate(raw: int, step: int) -> int:
        return calibration.estimate(raw, trial.content_type, step) if calibration else raw

    def append_user(header: str, step: int, target: int, hint: int) -> None:
        rng_key = f"{prefix_key}/{step or 'initial'}"

        def count_with_user(text: str) -> int:
            return estimate(count_raw([*messages, {"role": "user", "content": text}]), step)

        content = _fit(header, random.Random(rng_key), trial.content_type, target, count_with_user, hint)
        messages.append({"role": "user", "content": content})

    append_user(f"{prefix_key}\n{instruction}\n", 0, initial_budget, initial_budget)
    for step in range(1, trial.step + 1) if increment else ():
        previous_hash = message_hash(messages)
        previous_ids = counter.rendered_ids(messages)
        previous_raw = len(previous_ids) if previous_ids is not None else count_raw(messages)
        previous_count = estimate(previous_raw, step - 1)
        messages.append({"role": "assistant", "content": "Acknowledged. I have recorded that material."})
        turn_target = min(initial_target + step * increment, available)
        append_user("Review this additional project material.\n", step, turn_target, increment)

    current_ids = counter.rendered_ids(messages)
    raw = len(current_ids) if current_ids is not None else count_raw(messages)
    estimated = estimate(raw, trial.step if increment else 0)
    if estimated > budget or (previous_count is not None and estimated < previous_count):
        raise ValueError("Estimated request exceeds its configured context budget or shrinks an appended prompt.")
    shared = None
    if previous_ids is not None and current_ids is not None:
        shared = next((index for index, (old, new) in enumerate(zip(previous_ids, current_ids))
                       if old != new), min(len(previous_ids), len(current_ids)))
    return Workload(
        messages, estimated, budget, 0 if counter.template is not None else len(messages) * allowance,
        message_hash(messages), prefix_key, raw, previous_hash,
        estimated - previous_count if previous_count is not None else None,
        len(previous_ids) if previous_ids is not None else None, shared,
    )
