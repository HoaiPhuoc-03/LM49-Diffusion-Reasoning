"""Wall time and peak GPU memory per phase (generate, old log-prob, update, ...), in GiB."""

from __future__ import annotations

import time
from collections import OrderedDict
from contextlib import contextmanager
from typing import Any, Iterator

import torch

GIB = 1024**3


class PhaseTimer:
    """Record one entry per phase run.

    Phases must not be nested: each phase resets the CUDA peak-memory counter, so a nested
    phase would hide the outer phase's peak. On CPU only the wall time is recorded.
    """

    def __init__(self, device: int | str | torch.device | None = None) -> None:
        self.device = torch.device(device) if device is not None else None
        self.records: list[dict[str, Any]] = []
        self.failed_in: str | None = None
        self._active: str | None = None

    def _cuda(self) -> bool:
        return self.device is not None and self.device.type == "cuda" and torch.cuda.is_available()

    @contextmanager
    def phase(self, name: str, **extra: Any) -> Iterator[dict[str, Any]]:
        """Time the block; ``extra`` (for example ``step=3``) is stored in the record."""
        if self._active is not None:
            raise RuntimeError(f"phase {name!r} started inside phase {self._active!r}")
        self._active = name
        record: dict[str, Any] = {"phase": name, **extra}
        if self._cuda():
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        try:
            yield record
        except BaseException as error:
            record["error"] = type(error).__name__
            if self.failed_in is None:
                self.failed_in = name
            raise
        finally:
            if self._cuda():
                torch.cuda.synchronize(self.device)
                record["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated(self.device) / GIB, 3)
                record["allocated_after_gib"] = round(torch.cuda.memory_allocated(self.device) / GIB, 3)
            record["seconds"] = round(time.perf_counter() - started, 4)
            self.records.append(record)
            self._active = None

    def summary(self) -> dict[str, Any]:
        """Totals per phase name, in first-seen order, plus the phase that raised first."""
        phases: OrderedDict[str, dict[str, Any]] = OrderedDict()
        for record in self.records:
            entry = phases.setdefault(record["phase"], {"count": 0, "seconds": 0.0, "peak_allocated_gib": None})
            entry["count"] += 1
            entry["seconds"] = round(entry["seconds"] + record["seconds"], 4)
            peak = record.get("peak_allocated_gib")
            if peak is not None:
                entry["peak_allocated_gib"] = peak if entry["peak_allocated_gib"] is None else max(entry["peak_allocated_gib"], peak)
        return {"phases": dict(phases), "failed_in": self.failed_in}


def gpu_info(device: int = 0) -> dict[str, Any]:
    """GPU name and memory, or a CPU marker when CUDA is unavailable."""
    if not torch.cuda.is_available():
        return {"device": "cpu", "torch": torch.__version__}
    props = torch.cuda.get_device_properties(device)
    return {
        "device": f"cuda:{device}",
        "name": props.name,
        "total_memory_gib": round(props.total_memory / GIB, 2),
        "capability": f"{props.major}.{props.minor}",
        "visible_gpus": torch.cuda.device_count(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
