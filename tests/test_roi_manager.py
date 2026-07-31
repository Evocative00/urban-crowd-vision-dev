from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.roi_manager import ROIConfig, ROIManager, ROIRegion, load_roi_config, save_roi_config


def make_region(
    region_id: str,
    points_norm: list[tuple[float, float]],
    *,
    width: int = 100,
    height: int = 100,
) -> ROIRegion:
    return ROIRegion(
        id=region_id,
        name=region_id,
        points_px=[
            (x * (width - 1), y * (height - 1))
            for x, y in points_norm
        ],
        points_norm=points_norm,
        color_bgr=(0, 165, 255),
    )


def test_save_load_scaling_and_assignment(tmp_path: Path) -> None:
    config = ROIConfig(
        schema_version="1.0",
        source_width=100,
        source_height=100,
        regions=[
            make_region(
                "left",
                [(0.0, 0.0), (0.49, 0.0), (0.49, 1.0), (0.0, 1.0)],
            ),
            make_region(
                "right",
                [(0.51, 0.0), (1.0, 0.0), (1.0, 1.0), (0.51, 1.0)],
            ),
        ],
    )
    path = save_roi_config(config, tmp_path / "roi.json")
    loaded = load_roi_config(path)
    manager = ROIManager(loaded, frame_width=200, frame_height=200)

    assert manager.assign_point((20.0, 100.0)).id == "left"
    assert manager.assign_point((180.0, 100.0)).id == "right"
    assert manager.assign_point((100.0, 100.0)) is None
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["anchor_mode"] == "bottom_center"
    assert payload["source"]["width"] == 100


def test_adjacent_regions_share_boundary_and_first_region_wins() -> None:
    config = ROIConfig(
        schema_version="1.0",
        source_width=100,
        source_height=100,
        regions=[
            make_region(
                "left",
                [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)],
            ),
            make_region(
                "right",
                [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)],
            ),
        ],
    )
    manager = ROIManager(config, frame_width=100, frame_height=100)
    assert manager.assign_point((49.5, 50.0)).id == "left"


def test_interior_overlap_is_rejected() -> None:
    config = ROIConfig(
        schema_version="1.0",
        source_width=100,
        source_height=100,
        regions=[
            make_region(
                "a",
                [(0.0, 0.0), (0.7, 0.0), (0.7, 1.0), (0.0, 1.0)],
            ),
            make_region(
                "b",
                [(0.3, 0.0), (1.0, 0.0), (1.0, 1.0), (0.3, 1.0)],
            ),
        ],
    )
    with pytest.raises(ValueError, match="overlap"):
        ROIManager(config, frame_width=100, frame_height=100)


def test_self_intersection_is_rejected() -> None:
    bow_tie = ROIRegion(
        id="bad",
        name="Bad",
        points_px=[(10, 10), (80, 80), (10, 80), (80, 10)],
        points_norm=[(0.1, 0.1), (0.8, 0.8), (0.1, 0.8), (0.8, 0.1)],
        color_bgr=(0, 165, 255),
    )
    config = ROIConfig(
        schema_version="1.0",
        source_width=100,
        source_height=100,
        regions=[bow_tie],
    )
    with pytest.raises(ValueError, match="self-intersecting"):
        config.validate()
