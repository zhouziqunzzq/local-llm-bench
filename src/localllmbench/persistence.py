"""Durable append-only trials and atomic derived files."""
import json
import os
import tempfile
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .schemas import RequestResult


def create_run(root: Path) -> Path:
    run = root / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid4().hex[:10]}"
    run.mkdir(parents=True)
    return run


def atomic_write(path: Path, content: str) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w",
                                     encoding="utf-8", newline="") as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, value: object) -> None:
    atomic_write(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def append_line(path: Path, line: str) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_requests(run: Path, repair_tail: bool = False) -> list[RequestResult]:
    path = run / "requests.jsonl"
    requests = []
    with path.open("rb+" if repair_tail else "rb") as handle:
        while line := handle.readline():
            complete_line = line.endswith(b"\n")
            try:
                requests.append(RequestResult.model_validate_json(line))
            except ValueError:
                if complete_line or not repair_tail:
                    raise ValueError(f"Invalid request JSONL record at line {len(requests) + 1}.") from None
                handle.truncate(handle.tell() - len(line))
            else:
                if not complete_line and repair_tail:
                    handle.write(b"\n")
    return requests


@contextmanager
def run_lock(run: Path):
    with (run / ".run.lock").open("ab+") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            def acquire():
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            def acquire():
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

        try:
            acquire()
        except OSError:
            raise ValueError("Could not lock the run directory. Check whether another process is using it "
                             "or whether the filesystem supports native file locking.") from None
        yield
