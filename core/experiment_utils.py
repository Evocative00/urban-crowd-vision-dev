"""Experiment identifiers, output paths, and lightweight bundling helpers."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_token(value: str, *, fallback: str = "run") -> str:
    token = _TOKEN_RE.sub("-", value.strip()).strip("-._")
    return token or fallback


def confidence_token(confidence: float) -> str:
    return f"c{int(round(float(confidence) * 100)):02d}"


def timestamp_token() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def build_experiment_id(
    *,
    model_name: str | Path,
    imgsz: int,
    confidence: float,
    max_frames: int | None,
    label: str | None = None,
    timestamp: str | None = None,
) -> str:
    model_stem = sanitize_token(Path(model_name).stem, fallback="model")
    frame_token = f"f{max_frames:04d}" if max_frames is not None else "fall"
    parts = [timestamp or timestamp_token()]
    if label:
        parts.append(sanitize_token(label))
    parts.extend([model_stem, f"i{int(imgsz)}", confidence_token(confidence), frame_token])
    return "_".join(parts)


def create_unique_directory(root: str | Path, preferred_name: str) -> Path:
    """Create a directory without overwriting an earlier experiment."""
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    base_name = sanitize_token(preferred_name)
    candidate = root_path / base_name
    suffix = 2
    while candidate.exists():
        candidate = root_path / f"{base_name}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def default_artifact_paths(run_directory: str | Path) -> dict[str, Path]:
    run_dir = Path(run_directory)
    return {
        "analysis_video": run_dir / "analysis_result.mp4",
        "presentation_video": run_dir / "presentation_h264.mp4",
        "frame_csv": run_dir / "frame_counts.csv",
        "detections_csv": run_dir / "detections.csv",
        "metadata": run_dir / "run_metadata.json",
        "summary": run_dir / "run_summary.json",
        "used_roi": run_dir / "used_roi_config.json",
    }


def flatten_for_csv(value: Any) -> Any:
    """Convert nested/optional values into stable CSV-friendly scalars."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (str, int, float)):
        return value
    return str(value)
