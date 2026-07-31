"""Interactive manual far-person box measurement for V2.3 field preflight."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from core.runtime_info import utc_now_iso, write_json
from core.unicode_image_io import write_image
from core.v2_3_person_scale import summarize_manual_boxes
from core.v2_3_site_profile import (
    load_site_profile,
    project_path_string,
    resolve_source_video,
    update_site_profile,
)
from core.v2_3_video_qc import probe_video_opencv, read_frame


PROJECT_ROOT = Path(__file__).resolve().parent
HELP = [
    "Drag left mouse: box a farthest clearly distinguishable person",
    "U: undo | R: reset | S: save | Q/Esc: cancel",
    "Draw 3-5 farthest people; do not draw the closest people only.",
]


def edit_boxes(
    frame: np.ndarray,
    *,
    max_display_width: int = 1500,
    max_display_height: int = 850,
) -> list[tuple[float, float, float, float]]:
    height, width = frame.shape[:2]
    scale = min(max_display_width / width, max_display_height / height, 1.0)
    display_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    boxes: list[tuple[float, float, float, float]] = []
    start_point: tuple[int, int] | None = None
    current_point: tuple[int, int] | None = None
    window = "V2.3 Far-person Scale"

    def to_source(x: int, y: int) -> tuple[int, int]:
        return (
            min(max(int(round(x / scale)), 0), width - 1),
            min(max(int(round(y / scale)), 0), height - 1),
        )

    def callback(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        nonlocal start_point, current_point
        point = to_source(x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            start_point = point
            current_point = point
        elif event == cv2.EVENT_MOUSEMOVE and start_point is not None:
            current_point = point
        elif event == cv2.EVENT_LBUTTONUP and start_point is not None:
            x1, y1 = start_point
            x2, y2 = point
            left, right = sorted((x1, x2))
            top, bottom = sorted((y1, y2))
            if right - left >= 4 and bottom - top >= 4:
                boxes.append((float(left), float(top), float(right), float(bottom)))
            start_point = None
            current_point = None

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, *display_size)
    cv2.setMouseCallback(window, callback)
    try:
        while True:
            canvas = frame.copy()
            for index, (x1, y1, x2, y2) in enumerate(boxes, start=1):
                cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 3)
                cv2.putText(canvas, f"F{index}", (int(x1), max(24, int(y1) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)
            if start_point is not None and current_point is not None:
                cv2.rectangle(canvas, start_point, current_point, (255, 255, 255), 2)
            cv2.rectangle(canvas, (8, 8), (940, 45 + 31 * len(HELP)), (0, 0, 0), -1)
            for index, line in enumerate(HELP):
                cv2.putText(canvas, line, (20, 38 + index * 31), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"Boxes: {len(boxes)}", (20, 38 + len(HELP) * 31), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2, cv2.LINE_AA)
            display = cv2.resize(canvas, display_size, interpolation=cv2.INTER_AREA)
            cv2.imshow(window, display)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("u"), ord("U")) and boxes:
                boxes.pop()
            elif key in (ord("r"), ord("R")):
                boxes.clear()
            elif key in (ord("q"), ord("Q"), 27):
                raise RuntimeError("Person-scale measurement cancelled.")
            elif key in (ord("s"), ord("S")):
                if len(boxes) < 1:
                    print("Draw at least one far-person box before saving.")
                    continue
                return boxes
    finally:
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the farthest visible person scale for a V2.3 site.")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--video", default=None)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--imgsz", type=int, default=1280)
    args = parser.parse_args()

    profile_path = Path(args.profile).expanduser().resolve()
    profile = load_site_profile(profile_path)
    video = Path(args.video).expanduser().resolve() if args.video else resolve_source_video(profile, project_root=PROJECT_ROOT)
    probe = probe_video_opencv(video)
    if not 0 <= args.frame_index < max(1, probe.frame_count):
        raise ValueError("frame-index is outside the video.")
    frame = read_frame(video, args.frame_index)
    boxes = edit_boxes(frame)
    summary = summarize_manual_boxes(
        boxes,
        source_width=probe.width,
        source_height=probe.height,
        imgsz=args.imgsz,
    )
    output_dir = profile_path.parent / "person_scale"
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "manual_person_scale.json"
    preview_path = output_dir / "manual_person_scale_preview.jpg"
    payload = {
        "schema_version": "2.3-person-scale-1.0",
        "created_at_utc": utc_now_iso(),
        "video_path": str(video),
        "frame_index": args.frame_index,
        "timestamp_sec": round(args.frame_index / probe.fps, 6),
        "source_width": probe.width,
        "source_height": probe.height,
        **summary,
    }
    write_json(json_path, payload)
    preview = frame.copy()
    for index, (x1, y1, x2, y2) in enumerate(boxes, start=1):
        cv2.rectangle(preview, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 4)
        cv2.putText(preview, f"F{index}", (int(x1), max(30, int(y1) - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(preview, f"Rating: {summary['rating']}", (30, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3, cv2.LINE_AA)
    if not write_image(preview_path, preview, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
        raise RuntimeError(f"Could not save preview: {preview_path}")
    stored_json = project_path_string(json_path, project_root=PROJECT_ROOT)
    stored_preview = project_path_string(preview_path, project_root=PROJECT_ROOT)
    update_site_profile(
        profile_path,
        artifacts={"latest_person_scale_json": stored_json, "latest_person_scale_preview": stored_preview},
        gates={"person_scale": "passed" if summary["rating"] != "poor" else "review_required"},
        status="person_scale_measured",
    )
    print(json.dumps({"status": "success", "rating": summary["rating"], "json": str(json_path), "preview": str(preview_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
