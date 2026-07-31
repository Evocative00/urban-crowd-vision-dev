"""Interactive OpenCV editor for multiple non-overlapping polygonal ROIs."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from core.unicode_image_io import write_image
from core.roi_manager import (
    DEFAULT_COLORS_BGR,
    ROIConfig,
    ROIManager,
    ROIRegion,
    save_roi_config,
)


HELP_LINES = [
    "Left click: add vertex",
    "Right click or Enter: finish current ROI",
    "U: undo vertex | D: delete last ROI | R: reset",
    "S: validate and save | Q/Esc: cancel",
]


def read_first_frame(video_path: Path) -> tuple[np.ndarray, float, int, int, int]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame = capture.read()
        if not ok or frame is None:
            raise RuntimeError(f"Could not read the first frame: {video_path}")
        return frame, fps, width, height, total_frames
    finally:
        capture.release()


def build_region(
    *,
    region_index: int,
    points_px: list[tuple[int, int]],
    width: int,
    height: int,
    provided_names: list[str],
) -> ROIRegion:
    region_id = f"roi_{region_index + 1:02d}"
    name = (
        provided_names[region_index]
        if region_index < len(provided_names)
        else f"ROI {region_index + 1}"
    )
    max_x = max(1, width - 1)
    max_y = max(1, height - 1)
    return ROIRegion(
        id=region_id,
        name=name,
        points_px=[(float(x), float(y)) for x, y in points_px],
        points_norm=[(x / max_x, y / max_y) for x, y in points_px],
        color_bgr=DEFAULT_COLORS_BGR[region_index % len(DEFAULT_COLORS_BGR)],
    )


def full_frame_config(video_path: Path, *, name: str) -> ROIConfig:
    _frame, _fps, width, height, _total_frames = read_first_frame(video_path)
    region = build_region(
        region_index=0,
        points_px=[(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)],
        width=width,
        height=height,
        provided_names=[name],
    )
    return ROIConfig(
        schema_version="1.0",
        source_width=width,
        source_height=height,
        source_video=video_path.name,
        first_frame_index=0,
        anchor_mode="bottom_center",
        allow_overlap=False,
        regions=[region],
    )


def save_preview(
    frame: np.ndarray,
    config: ROIConfig,
    output_path: Path,
) -> Path:
    manager = ROIManager(
        config,
        frame_width=frame.shape[1],
        frame_height=frame.shape[0],
    )
    preview = frame.copy()
    overlay = preview.copy()
    for region in manager.regions:
        contour = manager.contour(region.id)
        cv2.fillPoly(overlay, [contour], region.color_bgr)
    cv2.addWeighted(overlay, 0.10, preview, 0.90, 0.0, dst=preview)
    for region in manager.regions:
        contour = manager.contour(region.id)
        cv2.polylines(preview, [contour], True, region.color_bgr, 4, cv2.LINE_AA)
        first_x, first_y = contour.reshape(-1, 2)[0].tolist()
        cv2.putText(
            preview,
            region.id,
            (first_x + 8, max(30, first_y + 30)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            region.color_bgr,
            2,
            cv2.LINE_AA,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not write_image(output_path, preview):
        raise RuntimeError(f"Could not save ROI preview: {output_path}")
    return output_path


def edit_rois(
    video_path: Path,
    output_path: Path,
    *,
    preview_path: Path | None,
    names: list[str],
    max_display_width: int = 1400,
    max_display_height: int = 850,
) -> Path:
    frame, _fps, width, height, _total_frames = read_first_frame(video_path)
    scale = min(max_display_width / width, max_display_height / height, 1.0)
    display_width = max(1, int(round(width * scale)))
    display_height = max(1, int(round(height * scale)))

    current_points: list[tuple[int, int]] = []
    regions: list[ROIRegion] = []
    window_name = "ROI Editor"

    def finalize_current() -> bool:
        if len(current_points) < 3:
            print("Current ROI needs at least three vertices.")
            return False
        candidate = build_region(
            region_index=len(regions),
            points_px=current_points.copy(),
            width=width,
            height=height,
            provided_names=names,
        )
        candidate_config = ROIConfig(
            schema_version="1.0",
            source_width=width,
            source_height=height,
            source_video=video_path.name,
            regions=[*regions, candidate],
        )
        try:
            ROIManager(candidate_config, frame_width=width, frame_height=height)
        except ValueError as exc:
            print(f"ROI rejected: {exc}")
            return False
        regions.append(candidate)
        current_points.clear()
        print(f"Added {candidate.id}: {candidate.name}")
        return True

    def mouse_callback(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        source_x = min(max(int(round(x / scale)), 0), width - 1)
        source_y = min(max(int(round(y / scale)), 0), height - 1)
        if event == cv2.EVENT_LBUTTONDOWN:
            current_points.append((source_x, source_y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            finalize_current()

    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, display_width, display_height)
        cv2.setMouseCallback(window_name, mouse_callback)
    except cv2.error as exc:
        raise RuntimeError(
            "OpenCV GUI could not be opened. Run create_roi.py on a desktop session, "
            "or use --full-frame for a headless full-frame ROI."
        ) from exc

    try:
        while True:
            canvas = frame.copy()
            for region in regions:
                contour = np.asarray(region.points_px, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(canvas, [contour], True, region.color_bgr, 3, cv2.LINE_AA)
                first_x, first_y = contour.reshape(-1, 2)[0].tolist()
                cv2.putText(
                    canvas,
                    region.id,
                    (first_x + 8, max(28, first_y + 28)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    region.color_bgr,
                    2,
                    cv2.LINE_AA,
                )

            if current_points:
                contour = np.asarray(current_points, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(canvas, [contour], False, (255, 255, 255), 2, cv2.LINE_AA)
                for point_x, point_y in current_points:
                    cv2.circle(
                        canvas,
                        (point_x, point_y),
                        5,
                        (255, 255, 255),
                        -1,
                        cv2.LINE_AA,
                    )

            panel_height = 34 + 27 * len(HELP_LINES)
            cv2.rectangle(canvas, (8, 8), (730, panel_height), (0, 0, 0), -1)
            for index, line in enumerate(HELP_LINES):
                cv2.putText(
                    canvas,
                    line,
                    (20, 37 + index * 27),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.63,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            display = cv2.resize(
                canvas,
                (display_width, display_height),
                interpolation=cv2.INTER_AREA,
            )
            cv2.imshow(window_name, display)
            key = cv2.waitKey(20) & 0xFF

            if key in (13, 10):
                finalize_current()
            elif key in (ord("u"), ord("U")) and current_points:
                current_points.pop()
            elif key in (ord("d"), ord("D")) and regions:
                removed = regions.pop()
                print(f"Deleted {removed.id}: {removed.name}")
            elif key in (ord("r"), ord("R")):
                current_points.clear()
                regions.clear()
                print("All ROIs cleared.")
            elif key in (ord("q"), ord("Q"), 27):
                raise RuntimeError("ROI editing was cancelled; no file was saved.")
            elif key in (ord("s"), ord("S")):
                if current_points and not finalize_current():
                    continue
                if not regions:
                    print("Create at least one ROI before saving.")
                    continue
                config = ROIConfig(
                    schema_version="1.0",
                    source_width=width,
                    source_height=height,
                    source_video=video_path.name,
                    first_frame_index=0,
                    anchor_mode="bottom_center",
                    allow_overlap=False,
                    regions=regions,
                )
                ROIManager(config, frame_width=width, frame_height=height)
                save_roi_config(config, output_path)
                if preview_path is not None:
                    save_preview(frame, config, preview_path)
                return output_path
    finally:
        cv2.destroyAllWindows()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Draw and save multiple polygonal ROIs on a video's first frame."
    )
    parser.add_argument("--input", "-i", required=True, help="Input video path")
    parser.add_argument(
        "--output",
        "-o",
        default="config/roi_config.json",
        help="Output ROI JSON",
    )
    parser.add_argument(
        "--preview",
        default=None,
        help="Optional ROI preview image path",
    )
    parser.add_argument(
        "--names",
        default="",
        help="Optional comma-separated ROI display names in drawing order",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=1400,
        help="Maximum editor window width",
    )
    parser.add_argument(
        "--max-height",
        type=int,
        default=850,
        help="Maximum editor window height",
    )
    parser.add_argument(
        "--full-frame",
        action="store_true",
        help="Create one full-frame ROI without opening a GUI",
    )
    parser.add_argument(
        "--full-frame-name",
        default="Full Frame",
        help="Display name used with --full-frame",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    video_path = Path(args.input)
    output_path = Path(args.output)
    preview_path = Path(args.preview) if args.preview else None
    names = [name.strip() for name in args.names.split(",") if name.strip()]

    if args.full_frame:
        config = full_frame_config(video_path, name=args.full_frame_name)
        save_roi_config(config, output_path)
        if preview_path is not None:
            frame, _fps, _width, _height, _total_frames = read_first_frame(video_path)
            save_preview(frame, config, preview_path)
        saved_path = output_path
    else:
        saved_path = edit_rois(
            video_path,
            output_path,
            preview_path=preview_path,
            names=names,
            max_display_width=args.max_width,
            max_display_height=args.max_height,
        )
    print(f"Saved ROI config: {saved_path}")
    if preview_path is not None:
        print(f"Saved ROI preview: {preview_path}")


if __name__ == "__main__":
    main()
