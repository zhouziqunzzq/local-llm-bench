"""Unprivileged benchmark-client hardware metadata and telemetry."""
import asyncio
import json
import platform
import shutil
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import psutil

from .persistence import append_line


def _system_query(command: list[str]) -> str | None:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL, timeout=2).strip()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None


def _cpu_name() -> str | None:
    system = platform.system()
    if system == "Windows":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    if system == "Darwin":
        return _system_query(["sysctl", "-n", "machdep.cpu.brand_string"])
    if system == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                name, _, value = line.partition(":")
                if name.strip() == "model name":
                    return value.strip()
        except OSError:
            pass
    return platform.processor() or None


def _nvidia_command(fields: str) -> list[str] | None:
    command = shutil.which("nvidia-smi")
    if not command:
        return None
    return [command, f"--query-gpu={fields}", "--format=csv,noheader,nounits"]


def _csv_rows(output: str | None) -> list[list[str]]:
    return [[item.strip() for item in line.split(",")] for line in output.splitlines()] if output else []


def hardware(label: str | None, gpu_model: str | None) -> dict:
    gpu = gpu_model
    if gpu is None and (command := _nvidia_command("name")):
        gpu = ", ".join(row[0] for row in _csv_rows(_system_query(command))) or None
    if gpu is None and platform.system() == "Darwin" and platform.machine() == "arm64":
        gpu = _cpu_name()
    return {
        "machine_label": label or platform.node() or None,
        "os": platform.platform(), "architecture": platform.machine(), "cpu_model": _cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False), "logical_cores": psutil.cpu_count(),
        "memory_bytes": psutil.virtual_memory().total, "gpu_model": gpu,
        "scope": "benchmark client",
    }


def _number(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None


async def _gpu_sample() -> list[dict]:
    fields = {
        "index": "index", "utilization.gpu": "utilization_percent",
        "memory.used": "vram_used_mib", "memory.total": "vram_total_mib",
        "temperature.gpu": "temperature_c", "power.draw": "power_w",
    }
    command = _nvidia_command(",".join(fields))
    if command is None:
        return []
    try:
        process = await asyncio.create_subprocess_exec(
            *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
    except OSError:
        return []
    try:
        async with asyncio.timeout(2):
            output, _ = await process.communicate()
    except (asyncio.CancelledError, TimeoutError) as error:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        await process.communicate()
        if isinstance(error, asyncio.CancelledError):
            raise
        return []
    if process.returncode:
        return []
    return [dict(zip(fields.values(), map(_number, row), strict=True))
            for row in _csv_rows(output.decode(errors="replace")) if len(row) == len(fields)]


def _disk_counters():
    try:
        return psutil.disk_io_counters()
    except (NotImplementedError, OSError, psutil.Error):
        return None


async def sample_telemetry(path: Path, invocation: int, start: float, interval: float,
                           phase: Callable[[], str] | None = None,
                           extra: Callable[[], dict] | None = None) -> None:
    psutil.cpu_percent()
    last_time, last_disk = perf_counter(), _disk_counters()
    while True:
        await asyncio.sleep(interval)
        now, disk = perf_counter(), _disk_counters()
        elapsed = now - last_time
        memory = psutil.virtual_memory()
        swap = psutil.swap_memory()
        sample_phase = {"phase": phase()} if phase else {}
        additional = extra() if extra else {}
        gpus = await _gpu_sample()
        append_line(path, json.dumps({
            "timestamp": datetime.now(UTC).isoformat(), "invocation": invocation,
            "elapsed_s": now - start, "cpu_percent": psutil.cpu_percent(),
            "memory_used_bytes": memory.total - memory.available, "memory_total_bytes": memory.total,
            "swap_used_bytes": swap.used, "swap_total_bytes": swap.total,
            "disk_read_bytes_total": disk.read_bytes if disk else None,
            "disk_write_bytes_total": disk.write_bytes if disk else None,
            "disk_read_bytes_s": (disk.read_bytes - last_disk.read_bytes) / elapsed
            if disk and last_disk else None,
            "disk_write_bytes_s": (disk.write_bytes - last_disk.write_bytes) / elapsed
            if disk and last_disk else None,
            "gpus": gpus or None,
            **sample_phase, **additional,
        }, allow_nan=False))
        last_time, last_disk = now, disk
