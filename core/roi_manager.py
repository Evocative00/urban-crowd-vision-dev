"""ROI schema, validation, persistence, and point-to-region assignment."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


ROI_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
DEFAULT_COLORS_BGR: tuple[tuple[int, int, int], ...] = (
    (0, 165, 255),
    (255, 180, 0),
    (80, 200, 120),
    (220, 120, 220),
    (120, 200, 255),
    (255, 120, 120),
)


def _orientation(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(
    a: tuple[float, float],
    b: tuple[float, float],
    point: tuple[float, float],
    eps: float = 1e-9,
) -> bool:
    return (
        min(a[0], b[0]) - eps <= point[0] <= max(a[0], b[0]) + eps
        and min(a[1], b[1]) - eps <= point[1] <= max(a[1], b[1]) + eps
        and abs(_orientation(a, b, point)) <= eps
    )


def _segments_intersect(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
    eps: float = 1e-9,
) -> bool:
    o1 = _orientation(a1, a2, b1)
    o2 = _orientation(a1, a2, b2)
    o3 = _orientation(b1, b2, a1)
    o4 = _orientation(b1, b2, a2)
    if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    ):
        return True
    return (
        (abs(o1) <= eps and _on_segment(a1, a2, b1, eps))
        or (abs(o2) <= eps and _on_segment(a1, a2, b2, eps))
        or (abs(o3) <= eps and _on_segment(b1, b2, a1, eps))
        or (abs(o4) <= eps and _on_segment(b1, b2, a2, eps))
    )


def _polygon_self_intersects(points: list[tuple[float, float]]) -> bool:
    edge_count = len(points)
    for first_index in range(edge_count):
        a1 = points[first_index]
        a2 = points[(first_index + 1) % edge_count]
        for second_index in range(first_index + 1, edge_count):
            if second_index == first_index + 1:
                continue
            if first_index == 0 and second_index == edge_count - 1:
                continue
            b1 = points[second_index]
            b2 = points[(second_index + 1) % edge_count]
            if _segments_intersect(a1, a2, b1, b2):
                return True
    return False


def _point_pair(point: Iterable[Any], *, field_name: str) -> tuple[float, float]:
    values = list(point)
    if len(values) != 2:
        raise ValueError(f"{field_name} entries must contain exactly two coordinates.")
    return float(values[0]), float(values[1])


@dataclass(slots=True)
class ROIRegion:
    """One polygon stored in source pixels and normalized coordinates."""

    id: str
    name: str
    points_px: list[tuple[float, float]]
    points_norm: list[tuple[float, float]]
    color_bgr: tuple[int, int, int] = (0, 165, 255)

    def validate(self) -> None:
        if not ROI_ID_PATTERN.fullmatch(self.id):
            raise ValueError(
                f"Invalid ROI id '{self.id}'. Start with a letter and use letters, digits, '_' or '-'."
            )
        if not self.name.strip():
            raise ValueError(f"ROI '{self.id}' name cannot be empty.")
        if len(self.points_px) < 3 or len(self.points_norm) < 3:
            raise ValueError(f"ROI '{self.id}' must contain at least three vertices.")
        if len(self.points_px) != len(self.points_norm):
            raise ValueError(f"ROI '{self.id}' pixel and normalized point counts differ.")
        if len(set(self.points_px)) < 3:
            raise ValueError(f"ROI '{self.id}' must contain at least three unique vertices.")
        if _polygon_self_intersects(self.points_px):
            raise ValueError(f"ROI '{self.id}' is self-intersecting.")
        contour = np.asarray(self.points_px, dtype=np.float32).reshape((-1, 1, 2))
        if abs(float(cv2.contourArea(contour))) < 1.0:
            raise ValueError(f"ROI '{self.id}' polygon area is too small or degenerate.")
        for x_norm, y_norm in self.points_norm:
            if not (0.0 <= x_norm <= 1.0 and 0.0 <= y_norm <= 1.0):
                raise ValueError(f"ROI '{self.id}' normalized coordinates must be within [0, 1].")
        if len(self.color_bgr) != 3 or any(
            not (0 <= int(value) <= 255) for value in self.color_bgr
        ):
            raise ValueError(f"ROI '{self.id}' color_bgr must contain three integers in [0, 255].")

    def points_for(self, width: int, height: int) -> np.ndarray:
        """Resolve the polygon for a target frame size using normalized coordinates."""
        if width < 1 or height < 1:
            raise ValueError("width and height must be positive.")
        max_x = width - 1
        max_y = height - 1
        points = [
            (
                int(round(min(max(x_norm, 0.0), 1.0) * max_x)),
                int(round(min(max(y_norm, 0.0), 1.0) * max_y)),
            )
            for x_norm, y_norm in self.points_norm
        ]
        return np.asarray(points, dtype=np.int32).reshape((-1, 1, 2))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "color_bgr": [int(value) for value in self.color_bgr],
            "points_px": [[round(x, 3), round(y, 3)] for x, y in self.points_px],
            "points_norm": [[round(x, 8), round(y, 8)] for x, y in self.points_norm],
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        source_width: int,
        source_height: int,
    ) -> "ROIRegion":
        points_px = [
            _point_pair(point, field_name="points_px")
            for point in (data.get("points_px") or [])
        ]
        points_norm = [
            _point_pair(point, field_name="points_norm")
            for point in (data.get("points_norm") or [])
        ]

        if not points_norm and points_px:
            max_x = max(1, source_width - 1)
            max_y = max(1, source_height - 1)
            points_norm = [(x / max_x, y / max_y) for x, y in points_px]
        if not points_px and points_norm:
            max_x = max(0, source_width - 1)
            max_y = max(0, source_height - 1)
            points_px = [(x * max_x, y * max_y) for x, y in points_norm]

        color_raw = list(data.get("color_bgr", [0, 165, 255]))
        if len(color_raw) != 3:
            raise ValueError("color_bgr must contain exactly three values.")
        region = cls(
            id=str(data["id"]),
            name=str(data.get("name") or data["id"]),
            points_px=points_px,
            points_norm=points_norm,
            color_bgr=tuple(int(value) for value in color_raw),
        )
        region.validate()
        return region


@dataclass(slots=True)
class ROIConfig:
    schema_version: str
    source_width: int
    source_height: int
    source_video: str | None = None
    first_frame_index: int = 0
    anchor_mode: str = "bottom_center"
    allow_overlap: bool = False
    regions: list[ROIRegion] = field(default_factory=list)

    def validate(self) -> None:
        if self.schema_version != "1.0":
            raise ValueError(f"Unsupported ROI schema_version: {self.schema_version}")
        if self.source_width <= 0 or self.source_height <= 0:
            raise ValueError("ROI source width and height must be positive.")
        if self.first_frame_index < 0:
            raise ValueError("first_frame_index must be >= 0.")
        if self.anchor_mode != "bottom_center":
            raise ValueError("Only anchor_mode='bottom_center' is supported in this version.")
        if self.allow_overlap:
            raise ValueError("This version does not support overlapping ROIs.")
        if not self.regions:
            raise ValueError("An ROI config must contain at least one region.")

        ids: set[str] = set()
        for region in self.regions:
            region.validate()
            if region.id in ids:
                raise ValueError(f"Duplicate ROI id: {region.id}")
            ids.add(region.id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source": {
                "width": self.source_width,
                "height": self.source_height,
                "video_name": self.source_video,
                "first_frame_index": self.first_frame_index,
            },
            "anchor_mode": self.anchor_mode,
            "allow_overlap": self.allow_overlap,
            "regions": [region.to_dict() for region in self.regions],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ROIConfig":
        source = data.get("source") or {}
        width = int(source.get("width", data.get("source_width", 0)))
        height = int(source.get("height", data.get("source_height", 0)))
        config = cls(
            schema_version=str(data.get("schema_version", "1.0")),
            source_width=width,
            source_height=height,
            source_video=source.get("video_name"),
            first_frame_index=int(source.get("first_frame_index", 0)),
            anchor_mode=str(data.get("anchor_mode", "bottom_center")),
            allow_overlap=bool(data.get("allow_overlap", False)),
            regions=[
                ROIRegion.from_dict(
                    region_data,
                    source_width=width,
                    source_height=height,
                )
                for region_data in data.get("regions", [])
            ],
        )
        config.validate()
        return config


def save_roi_config(config: ROIConfig, path: str | Path) -> Path:
    config.validate()
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(config.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp_path.replace(output_path)
    return output_path


def load_roi_config(path: str | Path) -> ROIConfig:
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"ROI config not found: {input_path}")
    data = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("ROI config root must be a JSON object.")
    return ROIConfig.from_dict(data)


class ROIManager:
    """Resolve ROI polygons and assign each anchor to at most one region."""

    def __init__(self, config: ROIConfig, *, frame_width: int, frame_height: int) -> None:
        config.validate()
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("frame_width and frame_height must be positive.")
        self.config = config
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self._contours: dict[str, np.ndarray] = {
            region.id: region.points_for(self.frame_width, self.frame_height)
            for region in config.regions
        }
        self._validate_no_interior_overlap()

    @property
    def regions(self) -> list[ROIRegion]:
        return self.config.regions

    def contour(self, region_id: str) -> np.ndarray:
        return self._contours[region_id]

    def _validate_no_interior_overlap(self) -> None:
        # Erode masks by one pixel so that adjacent ROIs may share only a boundary.
        masks: list[tuple[str, np.ndarray]] = []
        kernel = np.ones((3, 3), dtype=np.uint8)
        for region in self.regions:
            mask = np.zeros((self.frame_height, self.frame_width), dtype=np.uint8)
            cv2.fillPoly(mask, [self.contour(region.id)], 255)
            masks.append((region.id, cv2.erode(mask, kernel, iterations=1)))

        for index, (region_id, mask) in enumerate(masks):
            for other_id, other_mask in masks[index + 1 :]:
                if cv2.countNonZero(cv2.bitwise_and(mask, other_mask)) > 0:
                    raise ValueError(
                        f"ROI polygons '{region_id}' and '{other_id}' overlap. "
                        "Only shared boundaries are allowed."
                    )

    def assign_point(self, point: tuple[float, float]) -> ROIRegion | None:
        """Assign by maximum interior distance; shared-edge ties follow config order."""
        candidates: list[tuple[float, int, ROIRegion]] = []
        for index, region in enumerate(self.regions):
            distance = float(cv2.pointPolygonTest(self.contour(region.id), point, True))
            if distance >= 0.0:
                candidates.append((distance, -index, region))
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return candidates[0][2]

    def assignment_for_anchors(
        self,
        anchors: Iterable[tuple[float, float]],
    ) -> list[ROIRegion | None]:
        return [self.assign_point(anchor) for anchor in anchors]

    def metadata(self) -> dict[str, Any]:
        return {
            "source_resolution": [self.config.source_width, self.config.source_height],
            "resolved_resolution": [self.frame_width, self.frame_height],
            "anchor_mode": self.config.anchor_mode,
            "allow_overlap": self.config.allow_overlap,
            "regions": [
                {
                    "id": region.id,
                    "name": region.name,
                    "color_bgr": list(region.color_bgr),
                    "resolved_points_px": self.contour(region.id).reshape(-1, 2).tolist(),
                }
                for region in self.regions
            ],
        }
