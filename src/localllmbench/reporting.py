"""Offline chart and HTML rendering from saved results."""
import csv
import html
import io
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from .metrics import measured_rows, summarize
from .persistence import atomic_write, read_requests, write_json
from .config import QUALIFICATION_CONTEXTS, QUALIFICATION_PROFILE
from .qualification import summarize_qualification
from .schemas import RequestResult

STYLE = """
body { font: 16px/1.5 system-ui, sans-serif; color: #182033; background: #fbfcff;
       max-width: 1180px; padding: 32px 24px; margin: auto; }
h1, h2 { line-height: 1.15; } section { margin: 36px 0; }
img { max-width: 100%; } table { border-collapse: collapse; width: 100%; }
th, td { border-bottom: 1px solid #ccd5e2; text-align: left; padding: 8px; }
th { background: #eaf0f7; } pre { white-space: pre-wrap; overflow-wrap: anywhere; }
details { margin: 16px 0; } .table { overflow-x: auto; }
"""


def _format(value: object) -> str:
    if value is None:
        return "Unavailable"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _table(headers: list[str], rows: list[list]) -> str:
    heading = "".join(f"<th scope='col'>{html.escape(header)}</th>" for header in headers)
    data = "".join("<tr>" + "".join(f"<td>{html.escape(_format(value))}</td>" for value in row)
                   + "</tr>" for row in rows)
    return f"<div class='table'><table><thead><tr>{heading}</tr></thead><tbody>{data}</tbody></table></div>"


def _page(title: str, body: str) -> str:
    title = html.escape(title)
    return (f"<!doctype html><html lang='en'><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>{title}</title><style>{STYLE}</style><main><h1>{title}</h1>{body}</main></html>\n")


def _flat_summary(groups: list[dict]) -> str:
    buffer = io.StringIO(newline="")
    flat = [
        {column: item for key, value in group.items()
         for column, item in ({f"{key}_{stat}": val for stat, val in value.items()}
                              if isinstance(value, dict) else {key: value}).items()}
        for group in groups
    ]
    writer = csv.DictWriter(buffer, fieldnames=list(flat[0]) if flat else ["benchmark", "condition", "requests"])
    writer.writeheader()
    writer.writerows(flat)
    return buffer.getvalue()


def _plot_context(path: Path, title: str, unit: str, rows: list[RequestResult], metric) -> bool:
    points = defaultdict(lambda: defaultdict(list))
    for row in rows:
        value = metric(row)
        server_count = row.observation.server_input_tokens
        context = server_count if server_count is not None else row.estimated_input_tokens
        if value is None or not context or not row.observation.success:
            continue
        trial = row.trial
        source = "server" if server_count is not None else "estimate"
        label = f"{trial.benchmark} / {trial.condition} / {source}"
        if trial.benchmark == "decode":
            label += f" / {trial.max_output_tokens} output cap"
        if trial.increment_tokens:
            label += f" / +{trial.increment_tokens} target"
        points[label][context].append(value)
    if not points:
        path.unlink(missing_ok=True)
        return False
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 4.8), layout="constrained")
    for series, values in points.items():
        xs = sorted(values)
        ax.plot(xs, [median(values[x]) for x in xs], marker="o", markersize=4, label=series)
    ax.set(xscale="log", xlabel="Input context (tokens, source in legend)", ylabel=unit, title=title)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


def _plot_reliability(path: Path, groups: list[dict]) -> bool:
    if not groups:
        path.unlink(missing_ok=True)
        return False
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 3.8), layout="constrained")
    xs = list(range(1, len(groups) + 1))
    ax.plot(xs, [100 * group["success_rate"] for group in groups], ".-", label="Success")
    ax.plot(xs, [100 * group["timeout_rate"] for group in groups], ".-", label="Timeout")
    ax.set(xlabel="Group number in the results table", ylabel="Requests (%)", ylim=(-4, 104),
           title="Measured request reliability")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


def _plot_resources(path: Path, samples: list[dict]) -> bool:
    if not samples:
        path.unlink(missing_ok=True)
        return False
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(9.5, 8), sharex=True, layout="constrained")
    by_invocation = defaultdict(list)
    for sample in samples:
        by_invocation[sample["invocation"]].append(sample)
    for invocation, records in by_invocation.items():
        xs = [row["elapsed_s"] for row in records]
        axes[0].plot(xs, [row["cpu_percent"] for row in records], label=f"CPU {invocation}")
        axes[1].plot(xs, [row["memory_used_bytes"] / 2**30 for row in records],
                     label=f"Memory {invocation}")
        axes[1].plot(xs, [row["swap_used_bytes"] / 2**30 for row in records],
                     label=f"Swap {invocation}")
        for field, label in (("disk_read_bytes_s", "Disk read"), ("disk_write_bytes_s", "Disk write")):
            axes[2].plot(xs, [row[field] / 2**20 if row[field] is not None else None for row in records],
                         label=f"{label} {invocation}")
        gpu_indices = sorted({gpu["index"] for row in records for gpu in row["gpus"] or []
                              if gpu["index"] is not None})
        for index in gpu_indices:
            gpu_samples = [next((gpu for gpu in row["gpus"] or [] if gpu["index"] == index), {})
                           for row in records]
            axes[0].plot(xs, [gpu.get("utilization_percent") for gpu in gpu_samples],
                         label=f"GPU {index:g} / invocation {invocation}")
            axes[1].plot(xs, [gpu["vram_used_mib"] / 1024 if gpu.get("vram_used_mib") is not None else None
                              for gpu in gpu_samples], label=f"VRAM {index:g} / invocation {invocation}")
    for ax, unit in zip(axes, ("Utilization (%)", "Memory (GiB)", "Throughput (MiB/s)"), strict=True):
        ax.set_ylabel(unit)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    axes[0].set_title("Benchmark client resource utilization")
    axes[2].set_xlabel("Seconds since invocation start")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


def _qualification_section(summary: dict) -> str:
    stages = {stage["target_input_tokens"]: stage for stage in summary["stages"]}
    rows = []
    resources = list(summary["resources"].items())
    resources.append(("Overall", summary["overall_resources"]))
    for target in QUALIFICATION_CONTEXTS:
        stage = stages.get(target)
        if stage is None:
            rows.append([target, None, None, None, None, None, None, "Unattempted", None, None])
            continue
        rows.append([
            target, stage["estimated_input_tokens"], stage["actual_input_tokens"],
            stage["cached_input_tokens"], stage["generated_tokens"], stage["ttft_s"], stage["duration_s"],
            stage["outcome"], stage["cache_status"], (stage["post_stage_probe"] or {}).get("ready"),
        ])
        resources.append((f"{target:,} input target", stage["resources"]))
    largest = summary["largest_qualified_context"]
    completed = summary["largest_successful_context"]
    largest_label = f"{largest:,} tokens" if largest is not None else "Unavailable"
    completed_label = f"{completed:,} tokens" if completed is not None else "Unavailable"
    context_table = _table(
        ["Target", "Local", "Actual", "Cached", "Generated", "TTFT (s)", "Duration (s)",
         "Outcome", "Cache verification", "Post-stage responsive"], rows,
    )
    resource_table = _table(
        ["Phase", "Samples", "RAM peak (GiB)", "RAM peak (%)", "VRAM peak (MiB)", "VRAM peak (%)",
         "Pagefile peak (GiB)", "Pagefile change (MiB)", "Disk read (GiB)", "Disk write (GiB)",
         "Disk read peak (MiB/s)", "Disk write peak (MiB/s)", "Pages in peak (/s)", "Pages out peak (/s)"],
        [[
            name, metrics["samples"], _scaled(metrics["peak_ram_used_bytes"], 2**30),
            metrics["peak_ram_percent"], metrics["peak_vram_used_mib"], metrics["peak_vram_percent"],
            _scaled(metrics["peak_pagefile_used_bytes"], 2**30), _scaled(metrics["net_pagefile_bytes"], 2**20),
            _scaled(metrics["disk_read_bytes_sampled"], 2**30),
            _scaled(metrics["disk_write_bytes_sampled"], 2**30),
            _scaled(metrics["peak_disk_read_bytes_s"], 2**20), _scaled(metrics["peak_disk_write_bytes_s"], 2**20),
            metrics["peak_memory_pages_in_s"], metrics["peak_memory_pages_out_s"],
        ] for name, metrics in resources],
    )
    return (
        "<section><h2>Long-context qualification</h2>"
        f"<p>Largest qualified input context <strong>{largest_label}</strong>. "
        f"Largest completed input context <strong>{completed_label}</strong>. Each context has one trial. "
        "A reported zero verifies a cache miss at the API level. An omitted cache counter leaves the miss unverified. "
        "The health and model-list checks verify service responsiveness without generating another response.</p>"
        f"{context_table}<h3>Resource peaks by phase</h3>{resource_table}"
        "<p>Telemetry is sampled and system-wide. Disk totals and pagefile changes use the first and last "
        "sample in each phase. Windows paging counters include memory-mapped files.</p></section>"
    )


def _scaled(value: int | float | None, scale: int) -> float | None:
    return value / scale if value is not None else None


def render_run(run: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    rows = read_requests(run)
    summary = summarize(rows)
    summary["status"] = metadata["status"]
    summary["planned_trials"] = metadata["trial_count"]
    telemetry_path = run / "telemetry.jsonl"
    samples = [json.loads(line) for line in telemetry_path.read_text(encoding="utf-8").splitlines()]
    qualification_section = ""
    if metadata["profile"] == QUALIFICATION_PROFILE:
        phases = [json.loads(line) for line in (run / "stages.jsonl").read_text(encoding="utf-8").splitlines()]
        qualification = summarize_qualification(rows, phases, samples, metadata["status"])
        summary["qualification"] = qualification
        qualification_section = _qualification_section(qualification)
    groups = summary["groups"]
    write_json(run / "summary.json", summary)
    atomic_write(run / "summary.csv", _flat_summary(groups))
    charts = run / "charts"
    charts.mkdir(exist_ok=True)
    measured = measured_rows(rows)
    ttft_rows = (measured if metadata["profile"] != QUALIFICATION_PROFILE else
                 [row for row in measured if row.observation.server_input_tokens is not None])
    specs = [
        ("ttft", "Time to first generated token", "Seconds", ttft_rows, "ttft_s"),
        ("input", "Client-derived effective uncached input throughput", "Tokens/s",
         measured, "effective_input_tokens_s"),
        ("native-prefill", "Engine-reported prefill throughput", "Tokens/s", measured, "native_prefill_tokens_s"),
        ("decode", "Client-observed decode throughput", "Tokens/s",
         [row for row in measured if row.trial.benchmark == "decode"], "decode_tokens_s"),
        ("cache-ttft", "Cold and repeated-prompt TTFT", "Seconds",
         [row for row in measured if row.trial.benchmark in {"cold-prefill", "warm-cache"}], "ttft_s"),
        ("incremental", "Incremental prefill TTFT", "Seconds",
         [row for row in measured if row.trial.benchmark == "incremental-prefill"], "ttft_s"),
        ("cache-reuse", "Server-reported cache reuse fraction", "Cached / input", measured, "cache_reuse_rate"),
    ]
    graph_files = []
    for name, title, unit, selected, field in specs:
        if _plot_context(charts / f"{name}.png", title, unit, selected,
                         lambda row: getattr(row.observation, field)):
            graph_files.append((name, title))
    if _plot_reliability(charts / "reliability.png", groups):
        graph_files.append(("reliability", "Measured request reliability"))
    if _plot_resources(charts / "resources.png", samples):
        graph_files.append(("resources", "Benchmark client resource utilization"))

    rows_table = _table(
        ["Group", "Benchmark", "Condition", "Target input", "Median estimated input",
         "Median server input", "Output cap", "Increment", "Step", "Trials", "Success",
         "Timeouts", "Median TTFT (s)", "TTFT p95 (s)", "Median decode (tok/s)",
         "Median cache reuse", "Zero-cache reports", "Observed cache hits", "Paired TTFT reduction (s)"],
        [[index, group["benchmark"], group["condition"], group["target_input_tokens"],
          group["estimated_input_tokens"]["p50"], group["server_input_tokens"]["p50"],
          group["max_output_tokens"], group["increment_tokens"], group["step"], group["requests"],
          group["success_rate"], group["timeouts"], group["ttft_s"]["p50"],
          f'{group["ttft_s"]["p95"]:.4g}*' if group["ttft_s"]["exploratory_percentiles"] else group["ttft_s"]["p95"],
          group["decode_tokens_s"]["p50"], group["cache_reuse_rate"]["p50"],
          group["cache_reported_zero"], group["cache_observed_hit"],
          group["ttft_reduction_s"]["p50"]] for index, group in enumerate(groups, 1)],
    )
    failed = [row for row in rows if not row.observation.success]
    failures = _table(["Trial", "Invocation", "Preparation", "HTTP", "Error", "Timeout stage"],
                      [[row.trial.id, row.invocation, row.preparation, row.observation.http_status,
                        row.observation.error_type, row.observation.timeout_stage] for row in failed])
    images = "".join(f'<figure><img src="charts/{name}.png" alt="{title}"></figure>'
                     for name, title in graph_files)
    unavailable = [title for name, title, *_ in specs if name not in dict(graph_files)]
    if not samples:
        unavailable.append("Benchmark client resource utilization")
    metrics_note = ", ".join(unavailable) or "None"
    body = (
        f"<p>Run status <strong>{html.escape(metadata['status'])}</strong>. "
        f"{summary['measured_trials']} measured trials and {summary['persisted_attempts']} persisted attempts.</p>"
        "<p>Latency and throughput summaries use successful measured trials. Percentiles from fewer than "
        "20 samples are exploratory (*). Rates use reported token totals where available. "
        "Effective input throughput includes client and server overhead in TTFT.</p>"
        f"<p>Charts without data: {html.escape(metrics_note)}.</p>"
        f"<details><summary>Run metadata</summary><pre>{html.escape(json.dumps(metadata, indent=2))}</pre></details>"
        f"{qualification_section}"
        f"<section><h2>Measured trial groups</h2>{rows_table}</section>"
        f"<section><h2>Charts</h2>{images}</section>"
        f"<section><h2>Failed or cancelled attempts ({len(failed)})</h2>{failures}</section>"
    )
    output = run / "report.html"
    atomic_write(output, _page("LocalLLMBench run", body))
    return output
