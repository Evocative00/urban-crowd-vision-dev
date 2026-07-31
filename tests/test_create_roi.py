from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from create_roi import full_frame_config, save_preview
from core.roi_manager import ROIManager


def create_video(path: Path) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        5.0,
        (64, 48),
    )
    assert writer.isOpened()
    writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()


def test_full_frame_headless_config_and_preview(tmp_path: Path) -> None:
    video_path = tmp_path / "input.mp4"
    preview_path = tmp_path / "preview.jpg"
    create_video(video_path)

    config = full_frame_config(video_path, name="All")
    manager = ROIManager(config, frame_width=64, frame_height=48)
    assert manager.assign_point((0.0, 0.0)).id == "roi_01"
    assert manager.assign_point((63.0, 47.0)).id == "roi_01"

    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    save_preview(frame, config, preview_path)
    assert preview_path.exists() and preview_path.stat().st_size > 0
