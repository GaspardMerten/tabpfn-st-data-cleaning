from __future__ import annotations

import os
import socket
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]


def tmp_path(path: Path) -> Path:
    """Per-process temp name next to `path`: two jobs never share one."""
    return path.with_name(f".{path.name}.{socket.gethostname()}.{os.getpid()}.tmp")


def atomic_write(path: Path, write) -> None:
    """Write via a temp file then rename, so a killed job never leaves a
    truncated file that looks complete."""
    tmp = tmp_path(path)
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def usable_cores() -> int:
    """Cores this process may use (the Slurm allocation, not the node)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1
