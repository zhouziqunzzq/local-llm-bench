"""Read-only settings verification and model lifecycle for qualification baselines."""
import asyncio
import json
import re
import shutil

from .config import BackendConfig


UNLOADED_STATES = frozenset({"Unloaded", "Stopped"})


class MagnitudeCLI:
    def __init__(self, backend: BackendConfig):
        self.backend = backend
        self.command = shutil.which("magnitude")
        if self.command is None:
            raise ValueError("Qualification requires the installed Magnitude CLI on PATH.")

    async def _run(self, *args: str, timeout: float = 30) -> str:
        process = await asyncio.create_subprocess_exec(
            self.command, *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        try:
            async with asyncio.timeout(timeout):
                stdout, _ = await process.communicate()
        except (asyncio.CancelledError, TimeoutError):
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
            await process.communicate()
            raise
        if process.returncode != 0:
            raise ValueError(f"Magnitude CLI {' '.join(args[:2])} returned exit code {process.returncode}.")
        return stdout.decode("utf-8-sig").strip()

    async def verify_version(self) -> str:
        version = await self._run("--version")
        if self.backend.engine_version is None or self.backend.engine_version not in re.findall(r"\d+\.\d+\.\d+", version):
            raise ValueError("Installed Magnitude CLI version differs from the qualification configuration.")
        return version

    async def snapshot(self) -> dict:
        inventory = json.loads(await self._run("models", "list", "--json"))
        models = inventory["models"]
        model = next((item for item in models if item["modelId"] == self.backend.model), None)
        if model is None:
            raise ValueError("The pinned model is missing from the local Magnitude inventory.")
        residency = model["acquisitionState"]["residencyState"]
        snapshot = {
            "model": model["modelId"],
            "revision": model["origin"].get("commit"),
            "quantization": model["presentation"].get("variantLabel"),
            "configured_context": model.get("contextChoice", {}).get("tokens"),
            "allocated_context": residency.get("allocation", {}).get("contextWindowTokens"),
            "residency": residency["_tag"],
            "other_resident_models": sum(
                item["modelId"] != self.backend.model
                and item.get("acquisitionState", {}).get("residencyState", {}).get("_tag") == "Ready"
                for item in models
            ),
            "reasoning": model.get("servingState", {}).get("capabilities", {}).get("reasoning"),
            "drafter": (model.get("drafter") or {}).get("reference"),
            "device_backend": residency.get("device", {}).get("backend"),
        }
        if (snapshot["revision"] != self.backend.model_revision
                or snapshot["quantization"] != self.backend.quantization
                or snapshot["configured_context"] != self.backend.configured_context_window):
            raise ValueError("Magnitude model revision, quantization, or configured context differs from the pinned settings.")
        if snapshot["residency"] == "Ready" and snapshot["allocated_context"] != self.backend.configured_context_window:
            raise ValueError("Magnitude resident context allocation differs from the configured window.")
        return snapshot

    async def set_residency(self, resident: bool) -> None:
        await self._run("models", "load" if resident else "stop", self.backend.model, timeout=180)

    async def wait_for_residency(self, expected: str, timeout: float = 120) -> dict:
        async with asyncio.timeout(timeout):
            while True:
                snapshot = await self.snapshot()
                accepted = UNLOADED_STATES if expected == "Unloaded" else {expected}
                if snapshot["residency"] in accepted:
                    return snapshot
                if snapshot["residency"] in {"Failed", "Error"}:
                    raise ValueError(f"Magnitude entered {snapshot['residency']} while waiting for {expected}.")
                await asyncio.sleep(1)
