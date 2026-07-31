from __future__ import annotations

import math

from annotate_v2_2 import Viewport


def test_viewport_round_trip_and_zoom_anchor() -> None:
    viewport = Viewport(1920, 1080, 960, 540)
    source = (700.0, 400.0)
    display = viewport.source_to_display(source)
    recovered = viewport.display_to_source(display)
    assert math.isclose(source[0], recovered[0], abs_tol=2.1)
    assert math.isclose(source[1], recovered[1], abs_tol=2.1)
    anchor_display = (300, 200)
    before = viewport.display_to_source(anchor_display)
    viewport.set_zoom_at(2.0, anchor_display)
    after = viewport.display_to_source(anchor_display)
    assert math.isclose(before[0], after[0], abs_tol=1.5)
    assert math.isclose(before[1], after[1], abs_tol=1.5)
