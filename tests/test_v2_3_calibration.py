from __future__ import annotations

import numpy as np

from core.v2_3_calibration import (
    compute_homography,
    compute_map_scale,
    provisional_spatial_grade,
)


def test_exact_homography_has_near_zero_error() -> None:
    source = [[0, 0], [100, 0], [100, 100], [0, 100], [50, 50]]
    destination = [[10, 20], [210, 20], [210, 220], [10, 220], [110, 120]]
    result = compute_homography(source, destination)
    assert result["point_count"] == 5
    assert result["reprojection_error_px"]["max"] < 1e-5


def test_map_scale() -> None:
    result = compute_map_scale([0, 0], [100, 0], 25.0)
    assert np.isclose(result["meters_per_pixel"], 0.25)
    assert np.isclose(result["square_meters_per_pixel"], 0.0625)


def test_provisional_spatial_grade() -> None:
    assert provisional_spatial_grade(has_roi=False, has_control_points=False, map_scale=None) == "D"
    assert provisional_spatial_grade(has_roi=True, has_control_points=False, map_scale=None) == "C"
    assert provisional_spatial_grade(has_roi=True, has_control_points=True, map_scale={"source": "map_measurement"}) == "B"
    assert provisional_spatial_grade(has_roi=True, has_control_points=True, map_scale={"source": "field_measurement"}) == "A"
