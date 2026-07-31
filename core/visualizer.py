"""OpenCV rendering utilities for detections, ROIs, and count status."""

from __future__ import annotations

from typing import Mapping, Sequence

import cv2
import numpy as np

from .detector import Detection
from .roi_manager import ROIManager, ROIRegion


def _dim_color(
    color: tuple[int, int, int],
    factor: float = 0.55,
) -> tuple[int, int, int]:
    return tuple(int(max(0, min(255, value * factor))) for value in color)


def _region_color(region: ROIRegion | None) -> tuple[int, int, int]:
    return region.color_bgr if region is not None else (0, 220, 0)


def draw_annotations(
    frame: np.ndarray,
    *,
    detections: Sequence[Detection],
    assignments: Sequence[ROIRegion | None],
    roi_manager: ROIManager | None,
    raw_count: int,
    smoothed_count: int,
    roi_raw_counts: Mapping[str, int],
    outside_raw_count: int,
    frame_index: int,
    is_inference_frame: bool,
    draw_boxes: bool = True,
    draw_anchors: bool = True,
) -> np.ndarray:
    """Draw annotations in place and return the same frame.

    ROI labels deliberately display only instantaneous/raw counts. The global
    median-smoothed value is shown separately as a display aid because medians
    computed independently by ROI are not additive.
    """
    if roi_manager is not None:
        overlay = frame.copy()
        for region in roi_manager.regions:
            cv2.fillPoly(overlay, [roi_manager.contour(region.id)], region.color_bgr)
        cv2.addWeighted(overlay, 0.08, frame, 0.92, 0.0, dst=frame)

        for region in roi_manager.regions:
            contour = roi_manager.contour(region.id)
            cv2.polylines(frame, [contour], True, region.color_bgr, 3, cv2.LINE_AA)
            moments = cv2.moments(contour)
            if moments["m00"]:
                center_x = int(moments["m10"] / moments["m00"])
                center_y = int(moments["m01"] / moments["m00"])
            else:
                center_x, center_y = contour.reshape(-1, 2)[0].tolist()
            label = f"{region.id}: {roi_raw_counts.get(region.id, 0)}"
            cv2.putText(
                frame,
                label,
                (max(5, center_x - 70), max(25, center_y)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                region.color_bgr,
                2,
                cv2.LINE_AA,
            )

    if draw_boxes:
        for detection, region in zip(detections, assignments, strict=True):
            color = _region_color(region)
            if not is_inference_frame:
                color = _dim_color(color)
            cv2.rectangle(
                frame,
                (detection.x1, detection.y1),
                (detection.x2, detection.y2),
                color,
                2,
            )
            roi_label = region.id if region is not None else "outside"
            cv2.putText(
                frame,
                f"person {detection.confidence:.2f} | {roi_label}",
                (detection.x1, max(20, detection.y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
            if draw_anchors:
                anchor_x, anchor_y = detection.bottom_center
                cv2.circle(
                    frame,
                    (int(round(anchor_x)), int(round(anchor_y))),
                    4,
                    color,
                    -1,
                    cv2.LINE_AA,
                )

    status = "INFERENCE" if is_inference_frame else "CACHED"
    panel_lines = [
        f"Instant Total: {raw_count}",
        f"Stable Total (median): {smoothed_count}",
        f"Outside ROI (instant): {outside_raw_count}",
        f"Frame: {frame_index} | {status}",
        "ROI labels = instant counts",
    ]
    panel_width = 505
    panel_height = 22 + 27 * len(panel_lines)
    cv2.rectangle(frame, (10, 10), (panel_width, panel_height), (0, 0, 0), -1)
    for line_index, line in enumerate(panel_lines):
        cv2.putText(
            frame,
            line,
            (24, 40 + line_index * 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.64 if line_index < 4 else 0.50,
            (255, 255, 255),
            2 if line_index < 2 else 1,
            cv2.LINE_AA,
        )
    return frame
