"""Small, dependency-light helpers for performance summaries."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from typing import Any


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    """Return a linearly interpolated percentile for a finite numeric sequence."""
    finite = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not finite:
        return None
    if not 0.0 <= percentile <= 100.0:
        raise ValueError("percentile must be in [0, 100].")
    if len(finite) == 1:
        return finite[0]

    position = (len(finite) - 1) * (percentile / 100.0)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return finite[lower]
    weight = position - lower
    return finite[lower] * (1.0 - weight) + finite[upper] * weight


def summarize_durations_ms(values: Sequence[float]) -> dict[str, Any]:
    """Summarize millisecond durations without requiring pandas or NumPy."""
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return {
            "samples": 0,
            "total_ms": 0.0,
            "mean_ms": None,
            "min_ms": None,
            "p50_ms": None,
            "p90_ms": None,
            "p95_ms": None,
            "max_ms": None,
            "stddev_ms": None,
            "frames_per_second_from_mean": None,
        }

    mean_ms = statistics.fmean(finite)
    return {
        "samples": len(finite),
        "total_ms": round(sum(finite), 3),
        "mean_ms": round(mean_ms, 3),
        "min_ms": round(min(finite), 3),
        "p50_ms": round(_percentile(finite, 50.0) or 0.0, 3),
        "p90_ms": round(_percentile(finite, 90.0) or 0.0, 3),
        "p95_ms": round(_percentile(finite, 95.0) or 0.0, 3),
        "max_ms": round(max(finite), 3),
        "stddev_ms": (
            round(statistics.pstdev(finite), 3) if len(finite) > 1 else 0.0
        ),
        "frames_per_second_from_mean": (
            round(1000.0 / mean_ms, 3) if mean_ms > 0.0 else None
        ),
    }


def summarize_numeric(values: Sequence[float]) -> dict[str, Any]:
    """Summarize generic scalar samples for GPU monitoring."""
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return {
            "samples": 0,
            "mean": None,
            "min": None,
            "max": None,
            "p50": None,
            "p95": None,
        }
    return {
        "samples": len(finite),
        "mean": round(statistics.fmean(finite), 3),
        "min": round(min(finite), 3),
        "max": round(max(finite), 3),
        "p50": round(_percentile(finite, 50.0) or 0.0, 3),
        "p95": round(_percentile(finite, 95.0) or 0.0, 3),
    }
