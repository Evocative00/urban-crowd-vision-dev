"""Register map-image scale from a known map-measured distance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from core.runtime_info import sha256_file, utc_now_iso, write_json
from core.unicode_image_io import read_image, write_image
from core.v2_3_calibration import compute_map_scale, provisional_spatial_grade
from core.v2_3_site_profile import (
    load_site_profile,
    project_path_string,
    update_site_profile,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def collect_two_points(image: np.ndarray) -> list[tuple[float, float]]:
    height, width = image.shape[:2]
    scale = min(1500 / width, 820 / height, 1.0)
    display_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    points: list[tuple[float, float]] = []
    window = "V2.3 Map Scale"

    def callback(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x / scale, y / scale))

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, *display_size)
    cv2.setMouseCallback(window, callback)
    try:
        while True:
            canvas = image.copy()
            for index, point in enumerate(points, start=1):
                px, py = int(round(point[0])), int(round(point[1]))
                cv2.circle(canvas, (px, py), 9, (0, 255, 255), -1, cv2.LINE_AA)
                cv2.putText(canvas, f"S{index}", (px + 12, max(25, py - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
            if len(points) == 2:
                cv2.line(canvas, (int(points[0][0]), int(points[0][1])), (int(points[1][0]), int(points[1][1])), (0, 255, 255), 4, cv2.LINE_AA)
            cv2.rectangle(canvas, (8, 8), (860, 104), (0, 0, 0), -1)
            cv2.putText(canvas, "Click two map points whose distance is known.", (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, "U: undo | R: reset | S: save | Q/Esc: cancel", (20, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            display = cv2.resize(canvas, display_size, interpolation=cv2.INTER_AREA)
            cv2.imshow(window, display)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("u"), ord("U")) and points:
                points.pop()
            elif key in (ord("r"), ord("R")):
                points.clear()
            elif key in (ord("q"), ord("Q"), 27):
                raise RuntimeError("Map-scale registration cancelled.")
            elif key in (ord("s"), ord("S")):
                if len(points) != 2:
                    print("Select exactly two points before saving.")
                    continue
                return points
    finally:
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Register meters-per-pixel from a known map distance.")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--map-image", required=True)
    parser.add_argument("--distance-meters", type=float, required=True)
    parser.add_argument(
        "--source",
        choices=["map_measurement", "field_measurement"],
        default="map_measurement",
        help="Use field_measurement only when the distance was physically measured on site.",
    )
    args = parser.parse_args()

    profile_path = Path(args.profile).expanduser().resolve()
    profile = load_site_profile(profile_path)
    map_path = Path(args.map_image).expanduser().resolve()
    image = read_image(map_path)
    if image is None:
        raise FileNotFoundError(f"Could not read map image: {map_path}")
    points = collect_two_points(image)
    scale_data = compute_map_scale(points[0], points[1], args.distance_meters, source=args.source)
    output_dir = profile_path.parent / "calibration"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_json = output_dir / "map_scale.json"
    preview_path = output_dir / "map_scale_preview.jpg"
    payload = {
        "schema_version": "2.3-map-scale-1.0",
        "created_at_utc": utc_now_iso(),
        "map_image_path": str(map_path),
        "map_image_sha256": sha256_file(map_path),
        "map_dimensions": {"width": image.shape[1], "height": image.shape[0]},
        **scale_data,
        "limitation": "Map-derived scale supports provisional Grade B, not field-measured Grade A.",
    }
    write_json(output_json, payload)
    preview = image.copy()
    a = tuple(int(round(value)) for value in points[0])
    b = tuple(int(round(value)) for value in points[1])
    cv2.line(preview, a, b, (0, 255, 255), 5, cv2.LINE_AA)
    cv2.circle(preview, a, 10, (0, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(preview, b, 10, (0, 255, 255), -1, cv2.LINE_AA)
    label = f"{args.distance_meters:g} m | {scale_data['meters_per_pixel']:.6f} m/px"
    cv2.putText(preview, label, (30, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3, cv2.LINE_AA)
    if not write_image(preview_path, preview, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
        raise RuntimeError(f"Could not save map-scale preview: {preview_path}")

    control_points = profile.get("artifacts", {}).get("control_points")
    grade = provisional_spatial_grade(
        has_roi=bool(profile.get("artifacts", {}).get("roi_config")),
        has_control_points=bool(control_points),
        map_scale=payload,
    )
    stored_json = project_path_string(output_json, project_root=PROJECT_ROOT)
    stored_preview = project_path_string(preview_path, project_root=PROJECT_ROOT)
    update_site_profile(
        profile_path,
        artifacts={"map_scale": stored_json, "map_scale_preview": stored_preview},
        gates={"map_scale": "passed", "density_output": "candidate_ready_requires_projection_validation"},
        status="map_scale_ready",
        spatial_grade=grade,
        spatial_paths={"map_scale_path": stored_json},
    )
    print(json.dumps({"status": "success", "spatial_grade": grade, "meters_per_pixel": scale_data["meters_per_pixel"], "json": str(output_json), "preview": str(preview_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
