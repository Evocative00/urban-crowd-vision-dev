"""Evaluation-zone geometry for V2.2.2 annotation and scoring.

The zone is dataset configuration, never a global camera assumption.  The approved
Mixkit preliminary evaluation uses a bottom-centre anchor with ``y >= 350``.
Future field videos may use a full frame, a different horizontal threshold, or a
polygon without changing the annotation/evaluation engine.
"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Any, Mapping, Sequence


SUPPORTED_ZONE_TYPES = {
    "full_frame",
    "anchor_y_min",
    "anchor_y_max",
    "anchor_in_polygon",
}
SUPPORTED_ANCHORS = {"bottom_center", "center"}


def normalize_box(box: Sequence[float | int]) -> tuple[float, float, float, float]:
    if len(box) != 4:
        raise ValueError("A bounding box must contain exactly four values.")
    x1, y1, x2, y2 = (float(value) for value in box)
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        raise ValueError("Bounding-box coordinates must be finite.")
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def box_anchor(
    box: Sequence[float | int],
    anchor: str = "bottom_center",
) -> tuple[float, float]:
    x1, y1, x2, y2 = normalize_box(box)
    if anchor == "bottom_center":
        return ((x1 + x2) / 2.0, y2)
    if anchor == "center":
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    raise ValueError(f"Unsupported evaluation anchor: {anchor}")


def normalize_evaluation_zone(
    zone: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if zone is None:
        return None
    normalized = deepcopy(dict(zone))
    enabled = bool(normalized.get("enabled", True))
    normalized["enabled"] = enabled
    zone_type = str(normalized.get("type", "full_frame"))
    if zone_type not in SUPPORTED_ZONE_TYPES:
        raise ValueError(
            f"Unsupported evaluation-zone type {zone_type!r}; "
            f"supported: {sorted(SUPPORTED_ZONE_TYPES)}"
        )
    normalized["type"] = zone_type
    anchor = str(normalized.get("anchor", "bottom_center"))
    if anchor not in SUPPORTED_ANCHORS:
        raise ValueError(
            f"Unsupported evaluation anchor {anchor!r}; "
            f"supported: {sorted(SUPPORTED_ANCHORS)}"
        )
    normalized["anchor"] = anchor
    normalized.setdefault("zone_id", "evaluation_zone")
    normalized.setdefault("coordinate_space", "source_image_pixels")
    normalized.setdefault("inclusive", True)
    normalized.setdefault("outside_policy", "qualitative_only")
    normalized.setdefault("scope", "dataset_specific")
    normalized.setdefault(
        "description",
        "Dataset-specific quantitative evaluation zone.",
    )

    if zone_type in {"anchor_y_min", "anchor_y_max"}:
        key = "min_y" if zone_type == "anchor_y_min" else "max_y"
        value = float(normalized[key])
        if not math.isfinite(value):
            raise ValueError(f"{key} must be finite.")
        normalized[key] = value
    elif zone_type == "anchor_in_polygon":
        points = normalized.get("points_xy")
        if not isinstance(points, list) or len(points) < 3:
            raise ValueError("anchor_in_polygon requires at least three points_xy.")
        normalized["points_xy"] = [
            [float(point[0]), float(point[1])] for point in points
        ]
    return normalized


def _point_on_segment(
    point: tuple[float, float],
    first: tuple[float, float],
    second: tuple[float, float],
    *,
    tolerance: float = 1e-8,
) -> bool:
    px, py = point
    ax, ay = first
    bx, by = second
    cross = (px - ax) * (by - ay) - (py - ay) * (bx - ax)
    if abs(cross) > tolerance:
        return False
    dot = (px - ax) * (px - bx) + (py - ay) * (py - by)
    return dot <= tolerance


def point_in_polygon(
    point: tuple[float, float],
    points: Sequence[Sequence[float | int]],
    *,
    inclusive: bool = True,
) -> bool:
    polygon = [(float(value[0]), float(value[1])) for value in points]
    if len(polygon) < 3:
        return False
    if inclusive:
        for index, first in enumerate(polygon):
            second = polygon[(index + 1) % len(polygon)]
            if _point_on_segment(point, first, second):
                return True
    x, y = point
    inside = False
    previous = polygon[-1]
    for current in polygon:
        x1, y1 = previous
        x2, y2 = current
        intersects = ((y1 > y) != (y2 > y)) and (
            x < (x2 - x1) * (y - y1) / ((y2 - y1) or 1e-12) + x1
        )
        if intersects:
            inside = not inside
        previous = current
    return inside


def anchor_in_evaluation_zone(
    anchor_point: tuple[float, float],
    zone: Mapping[str, Any] | None,
) -> bool:
    normalized = normalize_evaluation_zone(zone)
    if normalized is None or not normalized["enabled"]:
        return True
    zone_type = normalized["type"]
    if zone_type == "full_frame":
        return True
    _, y = anchor_point
    inclusive = bool(normalized.get("inclusive", True))
    if zone_type == "anchor_y_min":
        boundary = float(normalized["min_y"])
        return y >= boundary if inclusive else y > boundary
    if zone_type == "anchor_y_max":
        boundary = float(normalized["max_y"])
        return y <= boundary if inclusive else y < boundary
    if zone_type == "anchor_in_polygon":
        return point_in_polygon(
            anchor_point,
            normalized["points_xy"],
            inclusive=inclusive,
        )
    raise AssertionError(f"Unhandled zone type: {zone_type}")


def box_in_evaluation_zone(
    box: Sequence[float | int],
    zone: Mapping[str, Any] | None,
) -> bool:
    normalized = normalize_evaluation_zone(zone)
    anchor = "bottom_center" if normalized is None else str(normalized["anchor"])
    return anchor_in_evaluation_zone(box_anchor(box, anchor), normalized)


def candidate_zone_membership(
    candidate_box: Sequence[float | int],
    sources: Sequence[Mapping[str, Any]],
    zone: Mapping[str, Any] | None,
) -> dict[str, Any]:
    normalized = normalize_evaluation_zone(zone)
    anchor_name = "bottom_center" if normalized is None else str(normalized["anchor"])
    representative_anchor = box_anchor(candidate_box, anchor_name)
    representative_in_scope = anchor_in_evaluation_zone(
        representative_anchor,
        normalized,
    )
    source_membership: list[dict[str, Any]] = []
    for source in sources:
        source_anchor = box_anchor(source["bbox_xyxy"], anchor_name)
        source_membership.append(
            {
                "model_label": str(source.get("model_label", "model")),
                "detection_id": str(source.get("detection_id", "")),
                "anchor_x": round(source_anchor[0], 3),
                "anchor_y": round(source_anchor[1], 3),
                "in_scope": anchor_in_evaluation_zone(source_anchor, normalized),
            }
        )
    any_source_in_scope = any(item["in_scope"] for item in source_membership)
    all_source_in_scope = all(item["in_scope"] for item in source_membership)
    if representative_in_scope and all_source_in_scope:
        status = "in_scope"
    elif any_source_in_scope or representative_in_scope:
        status = "boundary"
    else:
        status = "out_of_scope"
    return {
        "evaluation_anchor": {
            "mode": anchor_name,
            "x": round(representative_anchor[0], 3),
            "y": round(representative_anchor[1], 3),
        },
        "evaluation_zone_status": status,
        "requires_review": status in {"in_scope", "boundary"},
        "source_zone_membership": source_membership,
    }


def horizontal_boundary_y(zone: Mapping[str, Any] | None) -> float | None:
    normalized = normalize_evaluation_zone(zone)
    if normalized is None or not normalized["enabled"]:
        return None
    if normalized["type"] == "anchor_y_min":
        return float(normalized["min_y"])
    if normalized["type"] == "anchor_y_max":
        return float(normalized["max_y"])
    return None


def evaluation_zone_label(zone: Mapping[str, Any] | None) -> str:
    normalized = normalize_evaluation_zone(zone)
    if normalized is None or not normalized["enabled"]:
        return "full-frame evaluation"
    zone_id = str(normalized.get("zone_id", "evaluation_zone"))
    anchor = str(normalized.get("anchor", "bottom_center"))
    if normalized["type"] == "anchor_y_min":
        operator = ">=" if normalized.get("inclusive", True) else ">"
        return f"{zone_id}: {anchor} y {operator} {normalized['min_y']:g}"
    if normalized["type"] == "anchor_y_max":
        operator = "<=" if normalized.get("inclusive", True) else "<"
        return f"{zone_id}: {anchor} y {operator} {normalized['max_y']:g}"
    if normalized["type"] == "anchor_in_polygon":
        return f"{zone_id}: {anchor} in polygon"
    return f"{zone_id}: full frame"
