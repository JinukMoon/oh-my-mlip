"""Exclusive per-directory lock for the one-command drivers (stdlib, Linux)."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path


class Busy(Exception):
    """Another campaign holds the lock on this directory."""


def acquire(directory: Path, name: str = "lock"):
    """Open and flock <directory>/<name> without blocking; keep the returned
    file object open for as long as the lock must be held. Raises Busy."""
    directory.mkdir(parents=True, exist_ok=True)
    fh = (directory / name).open("a+")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise Busy(str(directory / name)) from None
    fh.seek(0)
    fh.truncate()
    fh.write(str(os.getpid()))
    fh.flush()
    return fh


def write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)
