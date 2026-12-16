"""Read-only native Windows isolation checks for the Magnitude benchmark."""
import asyncio
from datetime import UTC, datetime
from pathlib import Path
import sqlite3

import psutil

from .persistence import append_line
from .schemas import Observation


class IsolationError(RuntimeError):
    pass


class WindowsAudit:
    def __init__(self, directory: Path, port: int = 10100):
        ledger = Path.home() / ".magnitude" / "serving-usage.sqlite"
        self.database = sqlite3.connect(ledger.as_uri() + "?mode=ro", uri=True, timeout=2)
        self.port = port
        self.path = directory / "isolation.jsonl"
        self.cursor = self.database.execute("SELECT coalesce(max(rowid), 0) FROM usage").fetchone()[0]
        self.alarm = asyncio.Event()
        self.issue: str | None = None

    def connections(self) -> dict:
        connections = [c for c in psutil.net_connections(kind="tcp")
                       if c.laddr and c.laddr.port == self.port]
        listeners = sorted({str(c.laddr.ip) for c in connections if c.status == psutil.CONN_LISTEN})
        peers = [c.raddr.ip for c in connections if c.raddr and c.status == psutil.CONN_ESTABLISHED]
        return {"listen_addresses": listeners,
                "local_connections": sum(peer.startswith("127.") or peer == "::1" for peer in peers),
                "non_loopback_connections": sum(not (peer.startswith("127.") or peer == "::1") for peer in peers)}

    def entries(self) -> list[dict]:
        result = self.database.execute(
            "SELECT rowid, id, model, completed_at, input, cached, output, complete "
            "FROM usage WHERE rowid > ? ORDER BY rowid", (self.cursor,),
        )
        return [dict(zip(("rowid", "id", "model", "completed_at", "input", "cached", "output", "complete"),
                         row, strict=True)) for row in result]

    def record(self, **evidence):
        import json
        append_line(self.path, json.dumps({"utc": datetime.now(UTC).isoformat(), **evidence}))

    def quiet(self, phase: str):
        peers = self.connections()
        entries = self.entries()
        self.record(phase=phase, connections=peers, unattributed_ledger_entries=entries)
        if self.issue or peers["non_loopback_connections"] or entries:
            raise IsolationError(self.issue or "Unrelated inference activity or a non-loopback client was observed.")

    async def watch(self):
        try:
            while True:
                if self.connections()["non_loopback_connections"]:
                    self.issue = "A non-loopback Magnitude client connected during the campaign."
                    self.alarm.set()
                    return
                await asyncio.sleep(1)
        except (psutil.Error, OSError) as error:
            self.issue = f"The native connection monitor failed ({type(error).__name__})."
            self.alarm.set()

    async def reconcile(self, trial_id: str, observation: Observation, model: str):
        entries = []
        for _ in range(13):
            entries = self.entries()
            if entries or not observation.success:
                break
            await asyncio.sleep(0.25)
        if entries:
            self.cursor = entries[-1]["rowid"]
        entry = entries[0] if len(entries) == 1 else None
        match = entry is not None and entry["model"] == model and (
            entry["input"], entry["cached"], entry["output"]
        ) == (observation.server_input_tokens, observation.cached_input_tokens, observation.generated_tokens)
        self.record(trial=trial_id, matches_usage=match, entries=entries)
        if self.issue or len(entries) > 1 or (observation.success and not match):
            raise IsolationError(self.issue or f"Serving-usage audit could not uniquely match {trial_id}.")

    def close(self):
        self.database.close()
