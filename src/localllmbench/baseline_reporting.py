"""Consolidated offline desktop baseline reporting."""
import csv
import html
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

from .metrics import describe
from .persistence import atomic_write, write_json
from .qualification import _resource_summary
from .reporting import _page, _table
from .workloads import digest


def _read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _units(value, factor):
    return value / factor if value is not None else None


def _stats(rows: list[dict], field: str) -> dict:
    details = describe([r["observation"][field] for r in rows
                        if r["observation"].get(field) is not None])
    return {key: details[key] for key in ("n", "min", "p50", "max")}


def _group_key(row: dict) -> tuple:
    trial = row["trial"]
    suite = row["suite"]
    if suite == "retention":
        return suite, int(trial["series"].split("/")[1][1:]), trial["step"], trial["condition"]
    if suite == "incremental":
        return suite, int(trial["series"].split("/")[1][1:]), trial["step"], trial["condition"]
    return suite, trial["target_input_tokens"], 0, trial["condition"]


def _charts(directory: Path, summaries: list[dict]) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    specs = (
        ("scaling", "ttft_s", "TTFT (s)", "Context scaling", "Input context (tokens)", True),
        ("decode", "decode_tokens_s", "Decode (tokens/s)", "Sustained decode", "Input context (tokens)", True),
        ("incremental", "ttft_s", "TTFT (s)", "Incremental prefill", "Turn", False),
        ("retention", "cached_input_tokens", "Cached input (tokens)", "Round-robin retention", "Round", False),
    )
    files = []
    root = directory / "charts"
    root.mkdir(exist_ok=True)
    for suite, metric, unit, title, xlabel, log_context in specs:
        points = defaultdict(list)
        for row in summaries:
            if row["suite"] != suite or not row[metric]["n"]:
                continue
            size = row["initial_target_or_sessions"]
            if log_context:
                label, x = row["condition"], size
            else:
                label, x = f"{size:,}" + (" sessions" if suite == "retention" else " initial tokens"), row["turn"]
            points[label].append((x, row[metric]["p50"], row[metric]["min"], row[metric]["max"]))
        if not points:
            continue
        fig, ax = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
        for label, series in points.items():
            xs, middle, low, high = zip(*sorted(series), strict=True)
            line, = ax.plot(xs, middle, marker="o", label=label)
            ax.fill_between(xs, low, high, alpha=0.15, color=line.get_color())
        if log_context:
            ax.set_xscale("log", base=2)
        ax.set(xlabel=xlabel, ylabel=unit, title=f"{title} · Median and observed range")
        ax.grid(alpha=0.25)
        ax.legend()
        path = root / f"{suite}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        files.append(path.relative_to(directory))
    return files


def render_baseline(directory: Path) -> Path:
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    rows = _read_lines(directory / "requests.jsonl")
    telemetry = _read_lines(directory / "telemetry.jsonl")
    samples = defaultdict(list)
    for reading in telemetry:
        samples[reading.get("phase")].append(reading)
    groups = defaultdict(list)
    by_suite = defaultdict(list)
    for row in rows:
        groups[_group_key(row)].append(row)
        by_suite[row["suite"]].append(row)
    summaries = []
    for key, group in groups.items():
        valid = [row for row in group if row["measured"] and row["observation"]["success"]
                 and row["trial"]["target_input_tokens"] == row["observation"]["server_input_tokens"]]
        summaries.append({
            "suite": key[0], "initial_target_or_sessions": key[1], "turn": key[2], "condition": key[3],
            "observations": len(group), "valid": len(valid),
            "failures": sum(row["dispatched"] and not row["observation"]["success"] for row in group),
            "skipped": sum(not row["dispatched"] for row in group),
            "ttft_s": _stats(valid, "ttft_s"), "decode_tokens_s": _stats(valid, "decode_tokens_s"),
            "cached_input_tokens": _stats(valid, "cached_input_tokens"),
            "server_input_tokens": _stats(valid, "server_input_tokens"),
            "generated_tokens": _stats(valid, "generated_tokens"),
            "finish_reasons": dict(Counter(row["observation"]["finish_reason"] or "unreported" for row in valid)),
        })
    benchmark_samples = [r for r in telemetry if r.get("phase", "").startswith("request/")]
    resources = {name: _resource_summary(readings) for name, readings in (
        ("idle_system", samples["idle_system"]), ("loaded_model", samples["loaded_model"]),
        ("benchmark_requests", benchmark_samples), ("entire_campaign", telemetry),
    )}
    request_resources = {
        row["trial"]["id"]: _resource_summary(samples[f"request/{row['trial']['id']}"]) for row in rows
    }
    for metric in ("disk_read_bytes_sampled", "disk_write_bytes_sampled", "net_pagefile_bytes"):
        deltas = [item[metric] for item in request_resources.values() if item[metric] is not None]
        resources["benchmark_requests"][metric] = sum(deltas) if deltas else None
    summary = {"status": metadata["status"], "error": metadata.get("error"), "groups": summaries,
               "resources": resources,
               "suites": {key: {
                   "records": len(value), "dispatched": sum(r["dispatched"] for r in value),
                   "successful": sum(r["observation"]["success"] for r in value),
                   "verified_misses": sum(r["cache_status"] == "reported-zero" for r in value),
                   "observed_hits": sum(r["cache_status"] == "observed-hit" for r in value),
               } for key, value in by_suite.items()}}
    write_json(directory / "summary.json", summary)

    case_headers = ["Suite", "Case", "Condition", "Measured", "Target input", "Actual input", "Appended input",
                    "Cached input", "Cache state", "Output cap", "Generated", "TTFT (s)", "Decode (tok/s)", "Duration (s)",
                    "Finish", "Error", "Peak RAM (GiB)", "Peak VRAM (MiB)", "Peak pagefile (GiB)",
                    "System disk read (GiB)", "System disk write (MiB)"]
    case_rows = []
    for row in rows:
        observation, trial = row["observation"], row["trial"]
        resource = request_resources[trial["id"]]
        case_rows.append([
            row["suite"], trial["id"], trial["condition"], row["measured"], trial["target_input_tokens"],
            observation["server_input_tokens"], row["reported_appended_tokens"], observation["cached_input_tokens"],
            row["cache_status"], trial["max_output_tokens"], observation["generated_tokens"], observation["ttft_s"],
            observation["decode_tokens_s"], observation["duration_s"] if row["dispatched"] else None,
            observation["finish_reason"], observation["error_type"], _units(resource["peak_ram_used_bytes"], 2**30),
            resource["peak_vram_used_mib"], _units(resource["peak_pagefile_used_bytes"], 2**30),
            _units(resource["disk_read_bytes_sampled"], 2**30), _units(resource["disk_write_bytes_sampled"], 2**20),
        ])
    csv_buffer = io.StringIO(newline="")
    writer = csv.writer(csv_buffer)
    writer.writerow(case_headers)
    writer.writerows(case_rows)
    atomic_write(directory / "observations.csv", csv_buffer.getvalue())

    def cells(stats):
        return [stats[f] for f in ("n", "p50", "min", "max")]

    aggregated = _table([
        "Suite", "Initial target / sessions", "Turn", "Condition", "Rows", "Usable", "Failed", "Skipped",
        "TTFT n", "TTFT median (s)", "TTFT min", "TTFT max", "Decode n", "Decode median (tok/s)", "Decode min",
        "Decode max", "Cache n", "Cache median (tokens)", "Cache min", "Cache max",
    ], [
        [item["suite"], item["initial_target_or_sessions"], item["turn"], item["condition"],
         item["observations"], item["valid"], item["failures"], item["skipped"],
         *cells(item["ttft_s"]), *cells(item["decode_tokens_s"]), *cells(item["cached_input_tokens"])]
        for item in summaries
    ])
    resource_table = _table([
        "Phase", "Samples", "Median RAM (GiB)", "Peak RAM (%)", "Median VRAM (MiB)", "Peak VRAM (%)",
        "Peak pagefile (GiB)", "Pagefile change (MiB)", "System read (GiB)", "System write (GiB)",
    ], [
        [name, item["samples"], _units(item["median_ram_used_bytes"], 2**30), item["peak_ram_percent"],
         item["median_vram_used_mib"], item["peak_vram_percent"], _units(item["peak_pagefile_used_bytes"], 2**30),
         _units(item["net_pagefile_bytes"], 2**20), _units(item["disk_read_bytes_sampled"], 2**30),
         _units(item["disk_write_bytes_sampled"], 2**30)] for name, item in resources.items()
    ])
    error = html.escape(str(metadata.get("error") or "None"))
    chart_files = _charts(directory, summaries)
    chart_html = "".join(f'<figure><img src="{path.as_posix()}" alt="{path.stem} median and range"></figure>'
                         for path in chart_files)
    body = (f"<p>Status <strong>{html.escape(metadata['status'])}</strong>. {len(rows)} recorded observations. "
            f"Run error: {error}.</p>"
            "<p>Groups show individual sample counts, medians and ranges. Aggregate timing uses successful "
            "measured requests at the exact size. No p95 estimates are reported. Disk counters are system-wide. "
            "Request disk and pagefile deltas are summed within sampled request windows. Campaign totals span "
            "the full interval. Run telemetry includes temperatures, power, GPU utilization, VRAM, RAM, "
            "pagefile and paging.</p>"
            f"<section><h2>Baseline resources</h2>{resource_table}</section>"
            f"<section><h2>Grouped results</h2>{aggregated}</section>"
            f"<section><h2>Measurements by suite</h2>{chart_html}</section>"
            f"<section><h2>Individual observations</h2>{_table(case_headers, case_rows)}</section>"
            f"<details><summary>Run metadata</summary><pre>{html.escape(json.dumps(metadata, indent=2))}</pre></details>")
    output = directory / "report.html"
    atomic_write(output, _page("LocalLLMBench desktop baseline v1", body))
    files = ("experiment-manifest.yaml", "asset-verification.json", "metadata.json", "requests.jsonl",
             "telemetry.jsonl", "probes.jsonl", "isolation.jsonl", "summary.json", "observations.csv", "report.html",
             *(p.as_posix() for p in chart_files))
    atomic_write(directory / "SHA256SUMS", "".join(
        f"{digest((directory / name).read_bytes())}  {name}\n"
        for name in files if (directory / name).exists()
    ))
    return output
