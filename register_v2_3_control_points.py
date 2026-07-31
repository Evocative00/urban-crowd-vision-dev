"""Interactive video-to-map control-point registration for V2.3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from core.runtime_info import sha256_file, utc_now_iso, write_json
from core.unicode_image_io import read_image, write_image
from core.v2_3_calibration import compute_homography
from core.v2_3_site_profile import (
    load_site_profile,
    project_path_string,
    resolve_source_video,
    update_site_profile,
)
from core.v2_3_video_qc import probe_video_opencv, read_frame


PROJECT_ROOT = Path(__file__).resolve().parent
HELP = [
    "Click a ground point in VIDEO (left), then the same point in MAP (right).",
    "U: undo pending/last pair | R: reset | S: save (minimum 4 pairs)",
    "Q/Esc: cancel. Use fixed ground features, not people or vehicles.",
]


def _fit(image: np.ndarray, max_width: int, max_height: int) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale


def collect_pairs(video_frame: np.ndarray, map_image: np.ndarray) -> list[dict[str, list[float]]]:
    left, left_scale = _fit(video_frame, 820, 720)
    right, right_scale = _fit(map_image, 820, 720)
    pane_height = max(left.shape[0], right.shape[0])
    left_width = left.shape[1]
    right_width = right.shape[1]
    header_height = 145
    canvas_width = left_width + right_width + 10
    window = "V2.3 Video-Map Control Points"
    pairs: list[dict[str, list[float]]] = []
    pending_video: tuple[float, float] | None = None

    def callback(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        nonlocal pending_video
        if event != cv2.EVENT_LBUTTONDOWN or y < header_height:
            return
        pane_y = y - header_height
        if x < left_width:
            if 0 <= pane_y < left.shape[0]:
                pending_video = [
                    min(max(x / left_scale, 0.0), video_frame.shape[1] - 1.0),
                    min(max(pane_y / left_scale, 0.0), video_frame.shape[0] - 1.0),
                ]
        elif x >= left_width + 10 and pending_video is not None:
            map_x_display = x - left_width - 10
            if 0 <= map_x_display < right.shape[1] and 0 <= pane_y < right.shape[0]:
                map_point = [
                    min(max(map_x_display / right_scale, 0.0), map_image.shape[1] - 1.0),
                    min(max(pane_y / right_scale, 0.0), map_image.shape[0] - 1.0),
                ]
                pairs.append({"video_px": [float(pending_video[0]), float(pending_video[1])], "map_px": [float(map_point[0]), float(map_point[1])]})
                pending_video = None

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, min(canvas_width, 1700), min(header_height + pane_height, 900))
    cv2.setMouseCallback(window, callback)
    try:
        while True:
            canvas = np.full((header_height + pane_height, canvas_width, 3), 20, np.uint8)
            canvas[header_height : header_height + left.shape[0], :left_width] = left
            canvas[header_height : header_height + right.shape[0], left_width + 10 : left_width + 10 + right_width] = right
            cv2.putText(canvas, "VIDEO", (20, header_height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, "MAP / AERIAL IMAGE", (left_width + 30, header_height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
            for index, line in enumerate(HELP):
                cv2.putText(canvas, line, (18, 32 + index * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.61, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"Pairs: {len(pairs)} | Pending video point: {pending_video is not None}", (18, 126), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (0, 210, 255), 2, cv2.LINE_AA)
            for index, pair in enumerate(pairs, start=1):
                vx = int(round(pair["video_px"][0] * left_scale))
                vy = int(round(pair["video_px"][1] * left_scale)) + header_height
                mx = int(round(pair["map_px"][0] * right_scale)) + left_width + 10
                my = int(round(pair["map_px"][1] * right_scale)) + header_height
                color = (0, 255, 255)
                cv2.circle(canvas, (vx, vy), 7, color, -1, cv2.LINE_AA)
                cv2.circle(canvas, (mx, my), 7, color, -1, cv2.LINE_AA)
                cv2.putText(canvas, f"P{index:02d}", (vx + 9, vy - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
                cv2.putText(canvas, f"P{index:02d}", (mx + 9, my - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
            if pending_video is not None:
                vx = int(round(pending_video[0] * left_scale))
                vy = int(round(pending_video[1] * left_scale)) + header_height
                cv2.circle(canvas, (vx, vy), 8, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(canvas, "Select same point on MAP", (vx + 10, vy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("u"), ord("U")):
                if pending_video is not None:
                    pending_video = None
                elif pairs:
                    pairs.pop()
            elif key in (ord("r"), ord("R")):
                pairs.clear()
                pending_video = None
            elif key in (ord("q"), ord("Q"), 27):
                raise RuntimeError("Control-point registration cancelled.")
            elif key in (ord("s"), ord("S")):
                if pending_video is not None:
                    print("Complete or undo the pending video point first.")
                    continue
                if len(pairs) < 4:
                    print("At least four paired points are required.")
                    continue
                compute_homography([item["video_px"] for item in pairs], [item["map_px"] for item in pairs])
                return pairs
    finally:
        cv2.destroyAllWindows()


def build_preview(video_frame: np.ndarray, map_image: np.ndarray, pairs: list[dict[str, list[float]]]) -> np.ndarray:
    left, _ = _fit(video_frame, 960, 720)
    right, _ = _fit(map_image, 960, 720)
    left_scale = left.shape[1] / video_frame.shape[1]
    right_scale = right.shape[1] / map_image.shape[1]
    height = max(left.shape[0], right.shape[0])
    canvas = np.full((height, left.shape[1] + right.shape[1] + 10, 3), 20, np.uint8)
    canvas[: left.shape[0], : left.shape[1]] = left
    canvas[: right.shape[0], left.shape[1] + 10 :] = right
    for index, pair in enumerate(pairs, start=1):
        vx = int(round(pair["video_px"][0] * left_scale))
        vy = int(round(pair["video_px"][1] * left_scale))
        mx = int(round(pair["map_px"][0] * right_scale)) + left.shape[1] + 10
        my = int(round(pair["map_px"][1] * right_scale))
        for x, y in ((vx, vy), (mx, my)):
            cv2.circle(canvas, (x, y), 8, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(canvas, f"P{index:02d}", (x + 10, max(24, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Register paired video/map ground control points for a V2.3 site.")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--map-image", required=True)
    parser.add_argument("--video", default=None)
    parser.add_argument("--frame-index", type=int, default=0)
    args = parser.parse_args()

    profile_path = Path(args.profile).expanduser().resolve()
    profile = load_site_profile(profile_path)
    video = Path(args.video).expanduser().resolve() if args.video else resolve_source_video(profile, project_root=PROJECT_ROOT)
    map_path = Path(args.map_image).expanduser().resolve()
    map_image = read_image(map_path)
    if map_image is None:
        raise FileNotFoundError(f"Could not read map image: {map_path}")
    probe = probe_video_opencv(video)
    frame = read_frame(video, args.frame_index)
    pairs = collect_pairs(frame, map_image)
    homography = compute_homography([item["video_px"] for item in pairs], [item["map_px"] for item in pairs])
    output_dir = profile_path.parent / "calibration"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_json = output_dir / "control_points.json"
    preview_path = output_dir / "control_points_preview.jpg"
    payload = {
        "schema_version": "2.3-control-points-1.0",
        "created_at_utc": utc_now_iso(),
        "video_path": str(video),
        "video_sha256": sha256_file(video),
        "video_frame_index": args.frame_index,
        "video_dimensions": {"width": probe.width, "height": probe.height},
        "map_image_path": str(map_path),
        "map_image_sha256": sha256_file(map_path),
        "map_dimensions": {"width": map_image.shape[1], "height": map_image.shape[0]},
        "pairs": [
            {"id": f"P{index:02d}", **pair}
            for index, pair in enumerate(pairs, start=1)
        ],
        "homography_video_to_map_pixels": homography,
        "spatial_interpretation": "Map-pixel projection only until map scale is registered.",
    }
    write_json(output_json, payload)
    preview = build_preview(frame, map_image, pairs)
    if not write_image(preview_path, preview, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
        raise RuntimeError(f"Could not save calibration preview: {preview_path}")
    stored_json = project_path_string(output_json, project_root=PROJECT_ROOT)
    stored_preview = project_path_string(preview_path, project_root=PROJECT_ROOT)
    update_site_profile(
        profile_path,
        artifacts={"control_points": stored_json, "control_points_preview": stored_preview},
        gates={"control_points": "passed"},
        status="control_points_ready",
        spatial_grade="C",
        spatial_paths={"control_points_path": stored_json},
    )
    print(json.dumps({"status": "success", "point_count": len(pairs), "mean_reprojection_error_px": homography["reprojection_error_px"]["mean"], "json": str(output_json), "preview": str(preview_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
