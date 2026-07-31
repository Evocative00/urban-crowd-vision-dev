"""Calibration math for V2.3 video-to-map control points and map scale."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from .runtime_info import write_json


def _as_points(points: Iterable[Iterable[float]]) -> np.ndarray:
    array = np.asarray(list(points), dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("Points must have shape Nx2.")
    if len(array) < 2:
        raise ValueError("At least two points are required.")
    if not np.isfinite(array).all():
        raise ValueError("Points must be finite numbers.")
    return array


def validate_control_points(
    video_points: Iterable[Iterable[float]],
    map_points: Iterable[Iterable[float]],
) -> tuple[np.ndarray, np.ndarray]:
    source = _as_points(video_points)
    destination = _as_points(map_points)
    if len(source) != len(destination):
        raise ValueError("Video and map point counts must match.")
    if len(source) < 4:
        raise ValueError("At least four paired control points are required.")
    if np.linalg.matrix_rank(np.c_[source, np.ones(len(source))]) < 3:
        raise ValueError("Video control points are collinear or degenerate.")
    if np.linalg.matrix_rank(np.c_[destination, np.ones(len(destination))]) < 3:
        raise ValueError("Map control points are collinear or degenerate.")
    return source, destination


def compute_homography(
    video_points: Iterable[Iterable[float]],
    map_points: Iterable[Iterable[float]],
) -> dict[str, Any]:
    source, destination = validate_control_points(video_points, map_points)
    method = cv2.RANSAC if len(source) > 4 else 0
    matrix, mask = cv2.findHomography(source, destination, method=method, ransacReprojThreshold=3.0)
    if matrix is None or not np.isfinite(matrix).all():
        raise RuntimeError("Homography estimation failed.")
    projected = cv2.perspectiveTransform(source.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    errors = np.linalg.norm(projected - destination, axis=1)
    inlier_mask = (
        mask.reshape(-1).astype(bool).tolist() if mask is not None else [True] * len(source)
    )
    return {
        "matrix": [[float(value) for value in row] for row in matrix],
        "point_count": int(len(source)),
        "inlier_mask": inlier_mask,
        "reprojection_error_px": {
            "per_point": [round(float(value), 6) for value in errors],
            "mean": round(float(np.mean(errors)), 6),
            "median": round(float(np.median(errors)), 6),
            "max": round(float(np.max(errors)), 6),
        },
    }


def compute_map_scale(
    point_a: Iterable[float],
    point_b: Iterable[float],
    distance_meters: float,
    *,
    source: str = "map_measurement",
) -> dict[str, Any]:
    points = _as_points([point_a, point_b])
    distance_meters = float(distance_meters)
    if distance_meters <= 0.0:
        raise ValueError("distance_meters must be positive.")
    pixel_distance = float(np.linalg.norm(points[1] - points[0]))
    if pixel_distance <= 1e-9:
        raise ValueError("Scale points must not be identical.")
    meters_per_pixel = distance_meters / pixel_distance
    return {
        "source": source,
        "point_a_px": [float(points[0, 0]), float(points[0, 1])],
        "point_b_px": [float(points[1, 0]), float(points[1, 1])],
        "pixel_distance": round(pixel_distance, 6),
        "distance_meters": distance_meters,
        "meters_per_pixel": round(meters_per_pixel, 12),
        "square_meters_per_pixel": round(meters_per_pixel**2, 15),
    }


def provisional_spatial_grade(
    *,
    has_roi: bool,
    has_control_points: bool,
    map_scale: dict[str, Any] | None,
) -> str:
    if has_control_points and map_scale:
        source = str(map_scale.get("source", "")).lower()
        return "A" if source == "field_measurement" else "B"
    if has_roi or has_control_points:
        return "C"
    return "D"


def save_calibration_json(path: str | Path, data: dict[str, Any]) -> Path:
    return write_json(path, data)
