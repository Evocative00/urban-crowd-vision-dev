"""Unicode-safe OpenCV image I/O helpers.

OpenCV's ``cv2.imread`` and ``cv2.imwrite`` can fail on Windows when a path
contains non-ASCII characters such as Korean directory names.  These helpers
keep OpenCV responsible only for decoding/encoding image bytes while Python's
``Path`` API handles the filesystem path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


def read_image(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Read an image from any Python-supported path, including Unicode paths.

    Returns ``None`` when the file cannot be read or decoded, matching the
    practical behavior of ``cv2.imread``.
    """
    image_path = Path(path)
    try:
        payload = image_path.read_bytes()
    except OSError:
        return None
    if not payload:
        return None
    encoded = np.frombuffer(payload, dtype=np.uint8)
    if encoded.size == 0:
        return None
    try:
        return cv2.imdecode(encoded, int(flags))
    except cv2.error:
        return None


def write_image(
    path: str | Path,
    image: np.ndarray,
    params: Sequence[int] | None = None,
) -> bool:
    """Encode and write an image through Python's Unicode-safe file API.

    The file suffix determines the encoding (for example ``.jpg`` or ``.png``).
    The return value mirrors ``cv2.imwrite``: ``True`` on success, otherwise
    ``False``.
    """
    output_path = Path(path)
    suffix = output_path.suffix.lower()
    if not suffix:
        return False
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        success, encoded = cv2.imencode(suffix, image, list(params or []))
    except cv2.error:
        return False
    if not success or encoded is None or encoded.size == 0:
        return False

    try:
        with output_path.open("wb") as handle:
            handle.write(encoded.tobytes())
    except OSError:
        return False

    try:
        return output_path.is_file() and output_path.stat().st_size > 0
    except OSError:
        return False
