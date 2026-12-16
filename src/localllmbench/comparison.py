"""Compare matching trial groups and surface configuration differences."""
import json
from collections import defaultdict
from pathlib import Path

from .metrics import group_key, measured_rows, summarize
from .persistence import atomic_write, read_requests
from .reporting import _page, _table


def compare_runs(left: Path, right: Path, output: Path) -> tuple[Path, int]:
    runs = [json.loads((path / "metadata.json").read_text(encoding="utf-8")) for path in (left, right)]
    requests = [measured_rows(read_requests(path)) for path in (left, right)]
    left_label, right_label = [f"{run['host']['machine_label']} ({path.name})"
                               for path, run in zip((left, right), runs, strict=True)]
    comparison_fields = ("benchmark_version", "workload_version", "token_count_method", "tokenizer_sha256",
                         "chat_template_sha256", "calibration_sha256",
                         "namespace", "profile", "selected_benchmark", "plan_hash", "workload_config_hash",
                         "status")
    backend_fields = ("base_url", "model", "engine", "engine_version", "model_revision", "quantization",
                      "configuration_label", "configured_context_window", "temperature", "reasoning_effort", "include_usage",
                      "output_limit_field", "connect_timeout_s", "read_timeout_s", "request_timeout_s")
    differences = []
    unknown = []
    for scope, fields in (("run", comparison_fields), ("backend", backend_fields)):
        settings = [run["backend"] if scope == "backend" else run for run in runs]
        for field in fields:
            a, b = [config.get(field) for config in settings]
            if a != b:
                differences.append([f"{scope}.{field}", a, b])
            if (a is None or b is None) and field in {
                "engine", "engine_version", "model_revision", "quantization", "configuration_label",
            }:
                unknown.append(field)

    def case_hashes(rows):
        hashes = defaultdict(set)
        for row in rows:
            if row.content_hash:
                hashes[group_key(row)].add(row.content_hash)
        return hashes

    hashes_a, hashes_b = map(case_hashes, requests)
    summaries = [
        {(item["benchmark"], item["condition"], item["target_input_tokens"], item["max_output_tokens"],
          item["increment_tokens"], item["step"]): item for item in summarize(rows)["groups"]}
        for rows in requests
    ]
    all_keys = dict.fromkeys([*summaries[0], *summaries[1]])
    table = []
    for key in all_keys:
        a, b = [summary.get(key) for summary in summaries]
        exact = bool(hashes_a[key]) and hashes_a[key] == hashes_b[key]
        values = [value for group in (a, b) for value in (
            (group["requests"], group["success_rate"], group["server_input_tokens"]["p50"],
             group["ttft_s"]["p50"], group["decode_tokens_s"]["p50"]) if group else (None,) * 5
        )]
        table.append([*key, "Match" if exact else "Unverified or different", *values])
    hardware_rows = [[field, runs[0]["host"].get(field), runs[1]["host"].get(field)]
                     for field in ("os", "architecture", "cpu_model", "gpu_model", "memory_bytes", "scope")]
    hardware_rows.append(["storage", runs[0].get("storage_description"), runs[1].get("storage_description")])
    headers = ["Setting", left_label, right_label]
    metrics = ["trials", "success rate", "p50 server input", "p50 TTFT (s)", "p50 decode (tok/s)"]
    body = (
        f"<section><h2>Run configuration differences</h2>{_table(headers, differences)}"
        f"<p>Engine settings to verify: {', '.join(unknown) or 'none recorded as unknown'}.</p></section>"
        f"<section><h2>Benchmark client hardware</h2>{_table(headers, hardware_rows)}</section>"
        "<section><h2>Side-by-side trial groups</h2><p>Interpret hardware differences using cases with "
        "matching payload hashes, equivalent server token counts, engine settings, and cache behavior.</p>"
        + _table(["Benchmark", "Condition", "Target input", "Output cap", "Increment", "Step", "Payload hashes",
                  *[f"{side} {metric}" for side in ("Left", "Right") for metric in metrics]], table)
        + "</section>"
    )
    atomic_write(output, _page("LocalLLMBench comparison", body))
    return output, len(differences)
