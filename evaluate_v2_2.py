"""Evaluate C/D confidence sweeps against completed V2.2 human ground truth."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from core.experiment_utils import create_unique_directory, timestamp_token
from core.v2_2_evaluation import run_evaluation


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_ROOT / "data" / "v2_2_eval" / "crossing_v2_2_24f"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "v2_2_evaluations"


def _default_prediction_paths(dataset: Path) -> list[Path]:
    return [
        dataset / "predictions" / "C_predictions.json",
        dataset / "predictions" / "D_predictions.json",
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare C/D at confidence 0.25/0.30/0.35/0.40 using the completed "
            "24-frame human ground truth."
        )
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument(
        "--prediction",
        action="append",
        default=None,
        help="Prediction JSON path. Repeat for multiple models; defaults to C and D in the dataset.",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.25, 0.30, 0.35, 0.40],
    )
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    parser.add_argument("--ignore-iou-threshold", type=float, default=0.50)
    parser.add_argument("--hard-negative-iou-threshold", type=float, default=0.30)
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--failure-frames", type=int, default=5)
    parser.add_argument(
        "--exclude-review-images-from-bundle",
        action="store_true",
        help="Do not include failure-overlay JPGs in the upload bundle.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset = Path(args.dataset).expanduser().resolve()
    if not dataset.is_dir():
        raise FileNotFoundError(f"Dataset not found: {dataset}")
    prediction_paths = (
        [Path(value).expanduser().resolve() for value in args.prediction]
        if args.prediction
        else _default_prediction_paths(dataset)
    )
    missing = [path for path in prediction_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing prediction files. Run run_v2_2_prepare.bat first:\n"
            + "\n".join(str(path) for path in missing)
        )
    output_root = Path(args.output_root).expanduser().resolve()
    preferred_name = f"{timestamp_token()}_{dataset.name}_C-D_conf-sweep"
    output_directory = create_unique_directory(output_root, preferred_name)
    # run_evaluation requires a path that does not exist because it creates it.
    output_directory.rmdir()
    result = run_evaluation(
        dataset_directory=dataset,
        prediction_paths=prediction_paths,
        confidence_thresholds=args.thresholds,
        output_directory=output_directory,
        iou_threshold=args.iou_threshold,
        ignore_iou_threshold=args.ignore_iou_threshold,
        hard_negative_iou_threshold=args.hard_negative_iou_threshold,
        failure_frames_per_configuration=args.failure_frames,
        include_review_images_in_bundle=not args.exclude_review_images_from_bundle,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("\nUpload this file for review:")
    print(result["evaluation_bundle_zip"])


if __name__ == "__main__":
    main()
