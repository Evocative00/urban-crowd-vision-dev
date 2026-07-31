"""Environment inspection and optional short local smoke test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from core.experiment_utils import (
    build_experiment_id,
    create_unique_directory,
    default_artifact_paths,
)
from core.runtime_info import collect_runtime_info, sha256_file
from people_counter_core import count_people_in_video


PROJECT_ROOT = Path(__file__).resolve().parent


def inspect_video(path: Path) -> dict[str, object]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return {"exists": path.exists(), "opened": False, "path": str(path)}
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS)) or 0.0
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        return {
            "exists": True,
            "opened": True,
            "path": str(path.resolve()),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "fps": fps,
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "frames": frames,
            "duration_sec": round(frames / fps, 3) if fps > 0 else None,
        }
    finally:
        capture.release()


def inspect_model(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {"exists": False, "path": str(path)}
    return {
        "exists": True,
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect CUDA/model/video status and optionally run a short V2.1 smoke test."
    )
    parser.add_argument(
        "--input",
        default="data/raw_videos/crossing.mp4",
        help="Input video path",
    )
    parser.add_argument(
        "--model",
        default=str(PROJECT_ROOT / "models" / "yolo11n.pt"),
        help="Local model path",
    )
    parser.add_argument(
        "--roi-config",
        default=str(PROJECT_ROOT / "config" / "roi_crossing_example.json"),
        help="ROI JSON path used for the smoke test",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, 0, cuda:0, or mps")
    parser.add_argument("--run-smoke", action="store_true", help="Run short YOLO inference")
    parser.add_argument("--smoke-frames", type=int, default=60, help="Frames in smoke test")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--warmup-iterations", type=int, default=3)
    parser.add_argument(
        "--output-root",
        default="outputs/smoke_tests",
        help="Root directory for unique smoke-test runs",
    )
    parser.add_argument(
        "--presentation-h264",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--ffmpeg", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    input_path = Path(args.input)
    model_path = Path(args.model)
    roi_path = Path(args.roi_config) if args.roi_config else None

    report: dict[str, object] = {
        "runtime": collect_runtime_info(),
        "video": inspect_video(input_path),
        "model": inspect_model(model_path),
        "roi_config": {
            "exists": bool(roi_path and roi_path.is_file()),
            "path": str(roi_path.resolve()) if roi_path and roi_path.exists() else str(roi_path),
            "sha256": sha256_file(roi_path) if roi_path and roi_path.is_file() else None,
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.run_smoke:
        if not input_path.is_file():
            raise FileNotFoundError(f"Smoke-test input video not found: {input_path}")
        if not model_path.is_file():
            raise FileNotFoundError(f"Smoke-test model not found: {model_path}")
        run_id = build_experiment_id(
            model_name=model_path,
            imgsz=args.imgsz,
            confidence=args.conf,
            max_frames=args.smoke_frames,
            label="smoke_v2_1",
        )
        output_dir = create_unique_directory(args.output_root, run_id)
        artifacts = default_artifact_paths(output_dir)
        summary = count_people_in_video(
            input_path=input_path,
            output_path=artifacts["analysis_video"],
            csv_path=artifacts["frame_csv"],
            model_name=model_path,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            process_every=1,
            smoothing_window=5,
            roi_config_path=roi_path if roi_path and roi_path.is_file() else None,
            detections_csv_path=artifacts["detections_csv"],
            metadata_path=artifacts["metadata"],
            summary_path=artifacts["summary"],
            used_roi_config_path=(
                artifacts["used_roi"] if roi_path and roi_path.is_file() else None
            ),
            max_frames=args.smoke_frames,
            presentation_video_path=(
                artifacts["presentation_video"] if args.presentation_h264 else None
            ),
            ffmpeg_path=args.ffmpeg,
            warmup_iterations=args.warmup_iterations,
            experiment_id=output_dir.name,
            run_label="V2.1 environment smoke test",
        )
        print("\nSMOKE TEST SUMMARY")
        print(
            json.dumps(
                {
                    "output_directory": str(output_dir.resolve()),
                    "summary": summary,
                },
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
