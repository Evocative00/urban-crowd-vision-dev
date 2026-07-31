from __future__ import annotations

import argparse
import json

from people_counter_core import count_people_in_video


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple people-counting demo for a video file.")
    parser.add_argument("--input", "-i", required=True, help="Input video path, e.g. sample.mp4")
    parser.add_argument("--output", "-o", default="result_people_count.mp4", help="Output annotated video path")
    parser.add_argument("--csv", default="people_counts.csv", help="Output CSV path")
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO model name or local .pt path")
    parser.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    parser.add_argument("--imgsz", type=int, default=1280, help="Inference image size")
    parser.add_argument("--device", default=None, help="Optional device: cpu, 0, cuda:0")
    parser.add_argument("--process-every", type=int, default=1, help="Analyze every Nth frame")
    parser.add_argument("--smoothing-window", type=int, default=5, help="Median smoothing window")
    args = parser.parse_args()

    summary = count_people_in_video(
        input_path=args.input,
        output_path=args.output,
        csv_path=args.csv,
        model_name=args.model,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        process_every=args.process_every,
        smoothing_window=args.smoothing_window,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
