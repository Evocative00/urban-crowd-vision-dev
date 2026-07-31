"""Run the approved V2.2.3 low-confidence C/D expansion evaluation.

This command is deliberately isolated from the annotated dataset.  It creates a
new experiment directory, stores base-0.10 predictions there, evaluates the
approved threshold grid, and writes one upload bundle for review.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from core.experiment_utils import create_unique_directory, timestamp_token
from core.runtime_info import collect_runtime_info, sha256_file, utc_now_iso, write_json
from core.v2_2_3_lowconf import (
    DEFAULT_BASE_CONFIDENCE,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_PRECISION_FLOOR,
    DEFAULT_THRESHOLDS,
    V2_2_3_SCHEMA_VERSION,
    build_upload_bundle,
    normalize_thresholds,
    rank_configurations,
    run_low_confidence_prediction,
    selection_report_markdown,
    validate_completed_dataset,
    write_prediction_summary_csv,
    write_ranking_csv,
)
from core.v2_2_evaluation import run_evaluation


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_ROOT / "data" / "v2_2_eval" / "crossing_v2_2_24f"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "v2_2_3_lowconf"
DEFAULT_MODELS = {
    "C": PROJECT_ROOT / "models" / "yolo11n.pt",
    "D": PROJECT_ROOT / "models" / "yolo11s.pt",
}


def _hash_if_file(path: Path) -> str | None:
    return sha256_file(path) if path.is_file() else None


def _dataset_integrity_snapshot(dataset_directory: Path) -> dict[str, str | None]:
    paths = {
        "dataset_manifest.json": dataset_directory / "dataset_manifest.json",
        "candidates.json": dataset_directory / "candidates.json",
        "annotations/ground_truth.json": dataset_directory
        / "annotations"
        / "ground_truth.json",
        "annotations/ground_truth_counts.csv": dataset_directory
        / "annotations"
        / "ground_truth_counts.csv",
        "annotations/ground_truth_boxes.csv": dataset_directory
        / "annotations"
        / "ground_truth_boxes.csv",
        "predictions/C_predictions.json": dataset_directory
        / "predictions"
        / "C_predictions.json",
        "predictions/D_predictions.json": dataset_directory
        / "predictions"
        / "D_predictions.json",
    }
    return {name: _hash_if_file(path) for name, path in paths.items()}


def _copy_project_version(experiment_directory: Path) -> None:
    version_path = PROJECT_ROOT / "VERSION"
    if version_path.is_file():
        shutil.copy2(version_path, experiment_directory / "PROJECT_VERSION")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Re-infer C/D at base confidence 0.10 on the completed 24 Mixkit frames "
            "and evaluate confidence 0.10/0.12/0.15/0.18/0.20/0.22/0.25."
        )
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--model-c", default=str(DEFAULT_MODELS["C"]))
    parser.add_argument("--model-d", default=str(DEFAULT_MODELS["D"]))
    parser.add_argument("--base-confidence", type=float, default=DEFAULT_BASE_CONFIDENCE)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--device", default="0")
    parser.add_argument("--warmup-iterations", type=int, default=3)
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=list(DEFAULT_THRESHOLDS),
    )
    parser.add_argument("--precision-floor", type=float, default=DEFAULT_PRECISION_FLOOR)
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    parser.add_argument("--ignore-iou-threshold", type=float, default=0.50)
    parser.add_argument("--hard-negative-iou-threshold", type=float, default=0.30)
    parser.add_argument(
        "--failure-frames",
        type=int,
        default=3,
        help="Worst-frame overlays per model/threshold. Three limits bundle size.",
    )
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument(
        "--exclude-review-images-from-bundle",
        action="store_true",
        help="Do not include failure-overlay JPGs in the upload bundle.",
    )
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    dataset = Path(args.dataset).expanduser().resolve()
    model_paths = {
        "C": Path(args.model_c).expanduser().resolve(),
        "D": Path(args.model_d).expanduser().resolve(),
    }
    for label, model_path in model_paths.items():
        if not model_path.is_file():
            raise FileNotFoundError(f"Model {label} not found: {model_path}")

    thresholds = normalize_thresholds(
        args.thresholds,
        base_confidence=args.base_confidence,
    )
    preflight = validate_completed_dataset(dataset)
    manifest = preflight.pop("manifest")
    integrity_before = _dataset_integrity_snapshot(dataset)

    output_root = Path(args.output_root).expanduser().resolve()
    preferred_name = (
        f"{timestamp_token()}_{preflight['dataset_id']}_C-D_base010_i{int(args.imgsz)}"
    )
    experiment = create_unique_directory(output_root, preferred_name)
    _copy_project_version(experiment)
    write_json(experiment / "preflight.json", preflight)

    predictions_directory = experiment / "predictions"
    predictions_directory.mkdir(parents=True, exist_ok=False)
    prediction_summaries: list[dict[str, Any]] = []
    prediction_paths: list[Path] = []

    for label in ("C", "D"):
        prediction_path = predictions_directory / f"{label}_base010_predictions.json"
        summary = run_low_confidence_prediction(
            dataset_directory=dataset,
            manifest=manifest,
            model_label=label,
            model_path=model_paths[label],
            output_path=prediction_path,
            base_confidence=args.base_confidence,
            imgsz=args.imgsz,
            device=args.device,
            warmup_iterations=args.warmup_iterations,
        )
        prediction_summaries.append(summary)
        prediction_paths.append(prediction_path)

    prediction_summary_csv = write_prediction_summary_csv(
        experiment / "prediction_summary.csv",
        prediction_summaries,
    )
    write_json(
        experiment / "prediction_summary.json",
        {
            "schema_version": V2_2_3_SCHEMA_VERSION,
            "created_at_utc": utc_now_iso(),
            "predictions": prediction_summaries,
        },
    )

    evaluation_directory = experiment / "evaluation"
    evaluation_result = run_evaluation(
        dataset_directory=dataset,
        prediction_paths=prediction_paths,
        confidence_thresholds=thresholds,
        output_directory=evaluation_directory,
        iou_threshold=args.iou_threshold,
        ignore_iou_threshold=args.ignore_iou_threshold,
        hard_negative_iou_threshold=args.hard_negative_iou_threshold,
        failure_frames_per_configuration=args.failure_frames,
        include_review_images_in_bundle=not args.exclude_review_images_from_bundle,
    )

    ranking = rank_configurations(
        evaluation_result["summary_rows"],
        precision_floor=args.precision_floor,
    )
    ranking_json = experiment / "model_selection.json"
    ranking_csv = experiment / "model_selection_ranking.csv"
    ranking_report = experiment / "model_selection_report.md"
    write_json(ranking_json, ranking)
    write_ranking_csv(ranking_csv, ranking)
    ranking_report.write_text(selection_report_markdown(ranking), encoding="utf-8")

    integrity_after = _dataset_integrity_snapshot(dataset)
    changed = [
        name
        for name, value in integrity_before.items()
        if integrity_after.get(name) != value
    ]
    immutability = {
        "schema_version": V2_2_3_SCHEMA_VERSION,
        "dataset_directory": str(dataset),
        "before": integrity_before,
        "after": integrity_after,
        "unchanged": not changed,
        "changed_files": changed,
    }
    write_json(experiment / "source_dataset_immutability.json", immutability)
    if changed:
        raise RuntimeError(
            "V2.2.3 detected unexpected changes in the annotated source dataset: "
            + ", ".join(changed)
        )

    experiment_metadata = {
        "schema_version": V2_2_3_SCHEMA_VERSION,
        "status": "success",
        "created_at_utc": utc_now_iso(),
        "purpose": "Low-confidence expansion evaluation; Mixkit 24-frame scope only.",
        "full_594_frame_run_authorized": False,
        "dataset_directory": str(dataset),
        "dataset_id": preflight["dataset_id"],
        "frame_count": preflight["frame_count"],
        "base_confidence": float(args.base_confidence),
        "thresholds": thresholds,
        "imgsz": int(args.imgsz),
        "device": str(args.device),
        "warmup_iterations": int(args.warmup_iterations),
        "precision_floor": float(args.precision_floor),
        "iou_threshold": float(args.iou_threshold),
        "ignore_iou_threshold": float(args.ignore_iou_threshold),
        "hard_negative_iou_threshold": float(args.hard_negative_iou_threshold),
        "failure_frames_per_configuration": int(args.failure_frames),
        "runtime": collect_runtime_info(),
        "models": {
            label: {
                "path": str(path),
                "sha256": sha256_file(path),
            }
            for label, path in model_paths.items()
        },
        "prediction_summaries": prediction_summaries,
        "provisional_selected_configuration": ranking["selected_configuration"],
        "lower_test_boundary_selected": ranking["lower_test_boundary_selected"],
        "source_dataset_unchanged": immutability["unchanged"],
        "next_gate": (
            "Upload v2_2_3_lowconf_evaluation_bundle.zip. Do not run the full "
            "594-frame video until the result is reviewed."
        ),
    }
    metadata_path = experiment / "experiment_metadata.json"
    write_json(metadata_path, experiment_metadata)

    bundle_path = experiment / "v2_2_3_lowconf_evaluation_bundle.zip"
    build_upload_bundle(
        experiment_directory=experiment,
        bundle_path=bundle_path,
        exclude_path_parts=(
            ("failure_overlays",)
            if args.exclude_review_images_from_bundle
            else ()
        ),
    )

    selected = ranking["selected_configuration"]
    return {
        "status": "success",
        "schema_version": V2_2_3_SCHEMA_VERSION,
        "experiment_directory": str(experiment),
        "prediction_summary_csv": str(prediction_summary_csv),
        "evaluation_summary_csv": evaluation_result["evaluation_summary_csv"],
        "model_selection_json": str(ranking_json),
        "model_selection_ranking_csv": str(ranking_csv),
        "model_selection_report_md": str(ranking_report),
        "experiment_metadata_json": str(metadata_path),
        "upload_bundle_zip": str(bundle_path),
        "configuration_count": evaluation_result["configuration_count"],
        "provisional_selected_configuration": selected,
        "lower_test_boundary_selected": ranking["lower_test_boundary_selected"],
        "source_dataset_unchanged": True,
        "full_594_frame_run_authorized": False,
    }


def main() -> None:
    args = build_parser().parse_args()
    result = run(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("\nUpload this file for review:")
    print(result["upload_bundle_zip"])
    print("\nThe full 594-frame run remains blocked.")


if __name__ == "__main__":
    main()
