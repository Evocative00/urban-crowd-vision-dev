from __future__ import annotations

import pytest

from core.v2_3_person_scale import effective_box_height_px, summarize_manual_boxes


def test_effective_height_accounts_for_4k_downscale() -> None:
    assert effective_box_height_px(201, source_width=3840, source_height=2160, imgsz=1280) == pytest.approx(67.0)


def test_person_scale_ratings() -> None:
    favorable = summarize_manual_boxes(
        [[0, 0, 100, 210], [20, 0, 120, 240]],
        source_width=3840,
        source_height=2160,
        imgsz=1280,
    )
    assert favorable["rating"] == "favorable"

    caution = summarize_manual_boxes(
        [[0, 0, 100, 150]],
        source_width=3840,
        source_height=2160,
        imgsz=1280,
    )
    assert caution["rating"] == "caution"

    poor = summarize_manual_boxes(
        [[0, 0, 100, 90]],
        source_width=3840,
        source_height=2160,
        imgsz=1280,
    )
    assert poor["rating"] == "poor"
