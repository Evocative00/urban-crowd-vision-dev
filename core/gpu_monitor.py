"""Low-overhead NVIDIA GPU telemetry through NVML (``nvidia-ml-py``).

The monitor is best-effort: person detection must continue when NVML is not
installed, the NVIDIA driver is unavailable, or a Windows WDDM configuration
does not expose per-process VRAM. Device-level memory, utilization, temperature,
and power are sampled in a lightweight background thread when supported.
"""

from __future__ import annotations

import importlib.metadata
import math
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterable

from .performance import summarize_numeric


def resolve_cuda_device_index(device: str | None) -> int | None:
    """Resolve common Ultralytics/PyTorch device strings to one GPU index."""
    requested = "auto" if device is None else str(device).strip().lower()
    if requested in {"", "auto"}:
        try:
            import torch

            return 0 if torch.cuda.is_available() else None
        except Exception:
            return None
    if requested in {"cpu", "mps"}:
        return None
    if requested.startswith("cuda:"):
        requested = requested.split(":", maxsplit=1)[1]
    requested = requested.split(",", maxsplit=1)[0].strip()
    return int(requested) if requested.isdigit() else None


def _decode(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _finite_nonnegative(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(numeric) or numeric < 0:
        return None
    # NVML uses an unsigned all-ones sentinel when memory is unavailable.
    if numeric > 1e18:
        return None
    return numeric


def _bytes_to_mb(value: Any) -> float | None:
    numeric = _finite_nonnegative(value)
    return numeric / (1024.0 * 1024.0) if numeric is not None else None


def _distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


@dataclass(slots=True)
class _GpuSample:
    timestamp_monotonic: float
    device_memory_used_mb: float | None = None
    gpu_utilization_percent: float | None = None
    memory_utilization_percent: float | None = None
    temperature_c: float | None = None
    power_draw_w: float | None = None
    process_memory_used_mb: float | None = None


class NvmlGpuMonitor:
    """Sample one NVIDIA GPU and the current process through direct NVML calls."""

    def __init__(
        self,
        device_index: int | None,
        *,
        interval_seconds: float = 0.2,
        process_id: int | None = None,
    ) -> None:
        if interval_seconds <= 0.0:
            raise ValueError("interval_seconds must be > 0.")
        self.device_index = device_index
        self.interval_seconds = float(interval_seconds)
        self.process_id = int(process_id or os.getpid())

        self._pynvml: Any = None
        self._handle: Any = None
        self._initialized = False
        self._initialization_succeeded = False
        self._initialization_error: str | None = None
        self._samples: list[_GpuSample] = []
        self._errors: list[str] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._started_at_monotonic: float | None = None
        self._stopped_at_monotonic: float | None = None
        self._device_static: dict[str, Any] = {}

    @property
    def available(self) -> bool:
        return self._initialized and self._handle is not None

    def _record_error(self, message: str) -> None:
        text = str(message).strip()
        if not text:
            return
        with self._lock:
            if text not in self._errors:
                self._errors.append(text)

    def _initialize(self) -> None:
        if self._initialized or self._initialization_error is not None:
            return
        if self.device_index is None:
            self._initialization_error = "No CUDA device index was resolved."
            return
        try:
            import pynvml

            pynvml.nvmlInit()
            count = int(pynvml.nvmlDeviceGetCount())
            if not 0 <= int(self.device_index) < count:
                raise ValueError(
                    f"GPU index {self.device_index} is outside the NVML device range 0..{count - 1}."
                )
            handle = pynvml.nvmlDeviceGetHandleByIndex(int(self.device_index))
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            self._pynvml = pynvml
            self._handle = handle
            self._device_static = {
                "index": int(self.device_index),
                "uuid": _decode(pynvml.nvmlDeviceGetUUID(handle)),
                "name": _decode(pynvml.nvmlDeviceGetName(handle)),
                "driver_version": _decode(pynvml.nvmlSystemGetDriverVersion()),
                "memory_total_mb": round(float(memory.total) / (1024 * 1024), 3),
            }
            self._initialized = True
            self._initialization_succeeded = True
        except Exception as exc:
            self._initialization_error = f"{type(exc).__name__}: {exc}"
            try:
                if self._pynvml is not None:
                    self._pynvml.nvmlShutdown()
            except Exception:
                pass
            self._pynvml = None
            self._handle = None
            self._initialized = False

    def _running_processes(self) -> Iterable[Any]:
        if not self.available:
            return []
        processes: list[Any] = []
        for function_name in (
            "nvmlDeviceGetComputeRunningProcesses",
            "nvmlDeviceGetGraphicsRunningProcesses",
        ):
            function = getattr(self._pynvml, function_name, None)
            if not callable(function):
                continue
            try:
                processes.extend(function(self._handle) or [])
            except Exception as exc:
                # Process-level telemetry is optional and often restricted on WDDM.
                self._record_error(f"{function_name}: {type(exc).__name__}: {exc}")
        return processes

    def _process_memory_mb(self) -> float | None:
        values: list[float] = []
        for process in self._running_processes():
            try:
                if int(getattr(process, "pid")) != self.process_id:
                    continue
            except Exception:
                continue
            memory_mb = _bytes_to_mb(getattr(process, "usedGpuMemory", None))
            if memory_mb is not None:
                values.append(memory_mb)
        # The same process can appear in both compute and graphics tables. Taking
        # the maximum avoids double counting while retaining a valid measurement.
        return max(values) if values else None

    def sample_once(self) -> None:
        if not self.available:
            return
        try:
            memory = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            utilization = self._pynvml.nvmlDeviceGetUtilizationRates(self._handle)
            try:
                temperature = float(
                    self._pynvml.nvmlDeviceGetTemperature(
                        self._handle,
                        self._pynvml.NVML_TEMPERATURE_GPU,
                    )
                )
            except Exception as exc:
                temperature = None
                self._record_error(f"temperature: {type(exc).__name__}: {exc}")
            try:
                power_w = float(self._pynvml.nvmlDeviceGetPowerUsage(self._handle)) / 1000.0
            except Exception as exc:
                power_w = None
                self._record_error(f"power: {type(exc).__name__}: {exc}")

            sample = _GpuSample(
                timestamp_monotonic=time.perf_counter(),
                device_memory_used_mb=float(memory.used) / (1024 * 1024),
                gpu_utilization_percent=_finite_nonnegative(getattr(utilization, "gpu", None)),
                memory_utilization_percent=_finite_nonnegative(
                    getattr(utilization, "memory", None)
                ),
                temperature_c=temperature,
                power_draw_w=power_w,
                process_memory_used_mb=self._process_memory_mb(),
            )
            with self._lock:
                self._samples.append(sample)
        except Exception as exc:
            self._record_error(f"sample: {type(exc).__name__}: {exc}")

    def _worker(self) -> None:
        while not self._stop_event.wait(self.interval_seconds):
            self.sample_once()

    def start(self) -> "NvmlGpuMonitor":
        if self._thread is not None or self._started_at_monotonic is not None:
            return self
        self._started_at_monotonic = time.perf_counter()
        self._initialize()
        if not self.available:
            return self
        self.sample_once()
        self._thread = threading.Thread(
            target=self._worker,
            name="pynvml-gpu-monitor",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        if self._thread is not None:
            self._stop_event.set()
            self._thread.join(timeout=max(1.0, self.interval_seconds * 5.0))
            self._thread = None
        if self.available:
            self.sample_once()
        self._stopped_at_monotonic = time.perf_counter()
        summary = self.summary()
        self._shutdown()
        return summary

    def _shutdown(self) -> None:
        if self._initialized and self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass
        self._initialized = False
        self._handle = None

    def summary(self) -> dict[str, Any]:
        with self._lock:
            samples = list(self._samples)
            errors = list(self._errors)

        duration = None
        if self._started_at_monotonic is not None:
            end = self._stopped_at_monotonic or time.perf_counter()
            duration = round(max(0.0, end - self._started_at_monotonic), 3)

        def values(attribute: str) -> list[float]:
            return [
                float(value)
                for sample in samples
                if (value := getattr(sample, attribute)) is not None
            ]

        device_memory = values("device_memory_used_mb")
        process_memory = values("process_memory_used_mb")
        gpu_utilization = values("gpu_utilization_percent")
        memory_utilization = values("memory_utilization_percent")
        temperatures = values("temperature_c")
        power = values("power_draw_w")

        device_memory_summary = summarize_numeric(device_memory)
        if device_memory:
            device_memory_summary.update(
                {
                    "start_mb": round(device_memory[0], 3),
                    "end_mb": round(device_memory[-1], 3),
                    "peak_delta_from_start_mb": round(
                        max(device_memory) - device_memory[0], 3
                    ),
                }
            )
        else:
            device_memory_summary.update(
                {"start_mb": None, "end_mb": None, "peak_delta_from_start_mb": None}
            )

        process_memory_summary = summarize_numeric(process_memory)
        process_memory_summary.update(
            {
                "supported": bool(process_memory),
                "note": (
                    None
                    if process_memory
                    else (
                        "Per-process GPU memory was not exposed by NVML for this run. "
                        "This is common on some Windows WDDM configurations; "
                        "device-level memory is still reported."
                    )
                ),
            }
        )

        return {
            "backend": "pynvml (nvidia-ml-py direct NVML)",
            "package_version": _distribution_version("nvidia-ml-py"),
            "available": self._initialization_succeeded,
            "initialization_error": self._initialization_error,
            "device_index": self.device_index,
            "process_id": self.process_id,
            "sampling_interval_seconds": self.interval_seconds,
            "monitor_duration_seconds": duration,
            "sample_count": len(samples),
            **self._device_static,
            "device_memory_used_mb": device_memory_summary,
            "process_memory_used_mb": process_memory_summary,
            "gpu_utilization_percent": summarize_numeric(gpu_utilization),
            "memory_utilization_percent": summarize_numeric(memory_utilization),
            "temperature_c": summarize_numeric(temperatures),
            "power_draw_w": summarize_numeric(power),
            "errors": errors,
        }


# Backward-compatible alias for early V2.1 drafts.
NvidiaSmiGpuMonitor = NvmlGpuMonitor
