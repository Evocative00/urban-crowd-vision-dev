"""Presentation-video export helpers."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any


def resolve_ffmpeg(executable: str | Path | None = None) -> str | None:
    """Resolve FFmpeg from an explicit path, PATH, or ``imageio-ffmpeg``."""
    if executable is not None and str(executable).strip().lower() not in {"", "auto"}:
        candidate = str(executable)
        return shutil.which(candidate) or (candidate if Path(candidate).is_file() else None)

    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg

        bundled = str(imageio_ffmpeg.get_ffmpeg_exe())
        return bundled if Path(bundled).is_file() else None
    except Exception:
        return None


def _creation_flags() -> int:
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        return subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
    return 0


def ffmpeg_version_line(executable: str) -> str | None:
    try:
        result = subprocess.run(
            [executable, "-version"],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10.0,
            creationflags=_creation_flags(),
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    first_line = result.stdout.splitlines()[0].strip() if result.stdout else ""
    return first_line or None


def export_h264_presentation(
    source_path: str | Path,
    destination_path: str | Path,
    *,
    ffmpeg_path: str | Path | None = None,
    crf: int = 23,
    preset: str = "medium",
    required: bool = False,
) -> dict[str, Any]:
    """Convert an annotated analysis video to browser-friendly H.264 MP4.

    The analysis output is never deleted. A missing or incompatible FFmpeg
    installation is reported in the returned metadata. It only raises when
    ``required`` is true.
    """
    source = Path(source_path)
    destination = Path(destination_path)
    if not source.is_file():
        raise FileNotFoundError(f"Presentation source video not found: {source}")
    if source.resolve() == destination.resolve():
        raise ValueError("Source and H.264 destination paths must differ.")
    if not 0 <= crf <= 51:
        raise ValueError("H.264 CRF must be in [0, 51].")
    if not preset.strip():
        raise ValueError("H.264 preset must not be empty.")

    executable = resolve_ffmpeg(ffmpeg_path)
    result: dict[str, Any] = {
        "requested": True,
        "status": "pending",
        "source_path": str(source),
        "destination_path": str(destination),
        "ffmpeg_path": executable,
        "ffmpeg_version": ffmpeg_version_line(executable) if executable else None,
        "codec": "libx264",
        "crf": int(crf),
        "preset": preset,
        "pixel_format": "yuv420p",
        "faststart": True,
        "elapsed_seconds": None,
        "size_bytes": None,
        "error": None,
    }
    if executable is None:
        result.update(
            {
                "status": "skipped_ffmpeg_not_found",
                "error": (
                    "FFmpeg was not found on PATH. The analysis video remains valid; "
                    "install FFmpeg or pass --ffmpeg to create an H.264 presentation copy."
                ),
            }
        )
        if required:
            raise RuntimeError(result["error"])
        return result

    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        executable,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-map_metadata",
        "-1",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(destination),
    ]

    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=None,
            creationflags=_creation_flags(),
        )
    except Exception as exc:
        result.update(
            {
                "status": "failed",
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        if required:
            raise RuntimeError(result["error"]) from exc
        return result

    result["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    if completed.returncode != 0 or not destination.is_file():
        stderr_tail = "\n".join((completed.stderr or "").splitlines()[-20:])
        result.update(
            {
                "status": "failed",
                "error": stderr_tail or f"FFmpeg exited with code {completed.returncode}.",
            }
        )
        if required:
            raise RuntimeError(result["error"])
        return result

    result.update(
        {
            "status": "success",
            "size_bytes": destination.stat().st_size,
        }
    )
    return result
