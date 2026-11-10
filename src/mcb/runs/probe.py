from __future__ import annotations

import os
import platform
import resource
import socket
import sys
import threading
from functools import cache

from ..io import usable_cores


def _cpu_model() -> str:
    cpu = platform.processor() or ""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return cpu


@cache
def _static_hardware() -> dict:
    return {"node": socket.gethostname(), "cpu_model": _cpu_model(),
            "n_cpus": usable_cores(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_cluster": os.environ.get("SLURM_CLUSTER_NAME")}


def hardware(gpu: bool = False) -> dict:
    """Where a run executed, for the runtime table: node, CPU model, usable
    cores, Slurm job, and the GPU when torch is loaded with CUDA."""
    hw = dict(_static_hardware())
    torch = sys.modules.get("torch")
    if gpu and torch is not None and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        hw["gpu"] = props.name
        hw["gpu_mem_gb"] = round(props.total_memory / 1e9, 1)
        hw["gpu_peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        hw["gpu_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
    return hw


def current_rss_mb() -> float | None:
    try:
        with open("/proc/self/statm") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
    except Exception:
        return None


def peak_rss_mb() -> float | None:
    try:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except Exception:
        return None


class PeakRSS:
    """Samples this process's RSS while a cell runs. ru_maxrss is a lifetime
    high-water mark, so it cannot give one cell's own peak. Exact per cell
    only with workers=1 (cells in other threads share the process)."""

    def __init__(self, every_s: float = 0.2):
        self.every_s = every_s
        # RSS before the cell (data already loaded, heap of earlier cells):
        # the cell's own footprint is peak - baseline.
        self.baseline = current_rss_mb() or 0.0
        self.peak = self.baseline
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _sample(self):
        v = current_rss_mb()
        if v is not None and v > self.peak:
            self.peak = v

    def _loop(self):
        while not self._stop.wait(self.every_s):
            self._sample()

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self._sample()
