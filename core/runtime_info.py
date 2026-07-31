"""Runtime, hashing, and JSON-output helpers."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    input_path = Path(path)
    digest = hashlib.sha256()
    with input_path.open("rb") as file_obj:
        while chunk := file_obj.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def package_version(distribution_name: str) -> str | None:
    try:
        return importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _resolved_ffmpeg_path() -> str | None:
    system_path = shutil.which("ffmpeg")
    if system_path:
        return system_path
    try:
        import imageio_ffmpeg

        candidate = str(imageio_ffmpeg.get_ffmpeg_exe())
        return candidate if Path(candidate).is_file() else None
    except Exception:
        return None


def collect_runtime_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "pandas_version": package_version("pandas"),
        "streamlit_version": package_version("streamlit"),
        "ultralytics_version": package_version("ultralytics"),
        "torch_version": package_version("torch"),
        "nvidia_ml_py_version": package_version("nvidia-ml-py"),
        "imageio_ffmpeg_version": package_version("imageio-ffmpeg"),
        "ffmpeg_path": _resolved_ffmpeg_path(),
        "nvidia_smi_path": shutil.which("nvidia-smi"),
    }
    try:
        import torch

        info.update(
            {
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_device_count": int(torch.cuda.device_count()),
                "cuda_version": getattr(torch.version, "cuda", None),
                "cudnn_version": (
                    torch.backends.cudnn.version()
                    if torch.backends.cudnn.is_available()
                    else None
                ),
            }
        )
        if torch.cuda.is_available():
            info["gpu_names"] = [
                torch.cuda.get_device_name(index)
                for index in range(torch.cuda.device_count())
            ]
    except Exception as exc:  # pragma: no cover - runtime dependent
        info["torch_runtime_error"] = str(exc)
    return info


def write_json(path: str | Path, data: dict[str, Any]) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp_path.replace(output_path)
    return output_path
