"""Manual far-person scale diagnostics for site preflight."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np


def effective_box_height_px(
    source_box_height_px: float,
    *,
    source_width: int,
    source_height: int,
    imgsz: int,
) -> float:
    if source_width <= 0 or source_height <= 0 or imgsz <= 0:
        raise ValueError("Source dimensions and imgsz must be positive.")
    scale = min(float(imgsz) / source_width, float(imgsz) / source_height)
    return float(source_box_height_px) * scale


def summarize_manual_boxes(
    boxes: Iterable[Iterable[float]],
    *,
    source_width: int,
    source_height: int,
    imgsz: int = 1280,
) -> dict[str, Any]:
    normalized: list[tuple[float, float, float, float]] = []
    for box in boxes:
        values = [float(value) for value in box]
        if len(values) != 4:
            raise ValueError("Each manual box must contain x1,y1,x2,y2.")
        x1, y1, x2, y2 = values
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Manual boxes must have positive width and height.")
        normalized.append((x1, y1, x2, y2))
    if not normalized:
        raise ValueError("At least one manual person box is required.")

    source_heights = np.asarray([box[3] - box[1] for box in normalized], dtype=float)
    effective_heights = np.asarray(
        [
            effective_box_height_px(
                height,
                source_width=source_width,
                source_height=source_height,
                imgsz=imgsz,
            )
            for height in source_heights
        ],
        dtype=float,
    )
    minimum_effective = float(np.min(effective_heights))
    p10_effective = float(np.percentile(effective_heights, 10))
    if minimum_effective >= 67.0:
        rating = "favorable"
    elif minimum_effective >= 40.0:
        rating = "caution"
    else:
        rating = "poor"

    return {
        "box_count": len(normalized),
        "source_box_height_px": {
            "minimum": round(float(np.min(source_heights)), 3),
            "p10": round(float(np.percentile(source_heights, 10)), 3),
            "median": round(float(np.median(source_heights)), 3),
            "maximum": round(float(np.max(source_heights)), 3),
        },
        "effective_height_at_imgsz_px": {
            "imgsz": int(imgsz),
            "minimum": round(minimum_effective, 3),
            "p10": round(p10_effective, 3),
            "median": round(float(np.median(effective_heights)), 3),
            "maximum": round(float(np.max(effective_heights)), 3),
        },
        "rating": rating,
        "rating_rule": {
            "favorable": "minimum effective person-box height >= 67 px",
            "caution": "minimum effective person-box height 40-66.999 px",
            "poor": "minimum effective person-box height < 40 px",
        },
        "interpretation": (
            "This is a camera-framing diagnostic, not a guaranteed recall estimate. "
            "Boxes should be drawn around the farthest clearly distinguishable people."
        ),
        "boxes_xyxy": [[round(value, 3) for value in box] for box in normalized],
    }
