from __future__ import annotations

import json
from pathlib import Path

from core.roi_manager import load_roi_config


ROOT = Path(__file__).resolve().parents[1]


def test_frozen_mixkit_baseline_values() -> None:
    data = json.loads((ROOT / "config" / "v2_3_mixkit_frozen_baseline.json").read_text(encoding="utf-8"))
    assert data["status"] == "frozen"
    assert data["model"]["family"] == "YOLO11s"
    assert data["model"]["imgsz"] == 1280
    assert data["model"]["confidence"] == 0.15
    assert data["prohibited_usage"]


def test_mixkit_y350_roi() -> None:
    config = load_roi_config(ROOT / "config" / "v2_3_mixkit_y350_roi.json")
    assert len(config.regions) == 1
    points = config.regions[0].points_px
    assert points[0][1] == 350.0
    assert points[1][1] == 350.0
