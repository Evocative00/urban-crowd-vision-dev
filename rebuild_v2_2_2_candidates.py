"""Rebuild V2.2.2 Mixkit candidates from stored C/D predictions without GPU inference."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from core.runtime_info import utc_now_iso, write_json
from core.v2_2_dataset import (
    CANDIDATES_FILENAME,
    GROUND_TRUTH_FILENAME,
    MANIFEST_FILENAME,
    create_initial_ground_truth,
    export_ground_truth,
    merge_prediction_union,
    read_json,
    validate_candidate_union,
)
from core.v2_2_preparation import write_preparation_artifacts


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_ROOT / "data" / "v2_2_eval" / "crossing_v2_2_24f"
DEFAULT_ZONE_CONFIG = PROJECT_ROOT / "config" / "v2_2_mixkit_evaluation_zone.json"


def _has_human_work(ground_truth: dict[str, Any]) -> bool:
    return any(
        frame.get("annotations")
        or frame.get("rejected_candidate_ids")
        or frame.get("review_status") in {"in_progress", "completed"}
        for frame in ground_truth.get("frames", [])
    )


def _backup_existing(dataset: Path) -> Path:
    stamp = utc_now_iso().replace(":", "").replace("-", "")
    backup = dataset / "backups" / f"before_v2_2_2_rebuild_{stamp}"
    backup.mkdir(parents=True, exist_ok=False)
    members = [
        dataset / MANIFEST_FILENAME,
        dataset / CANDIDATES_FILENAME,
        dataset / "annotations" / GROUND_TRUTH_FILENAME,
        dataset / "annotations" / "ground_truth_counts.csv",
        dataset / "annotations" / "ground_truth_boxes.csv",
        dataset / "annotations" / "ground_truth_coco.json",
        dataset / "annotations" / "annotation_quality.json",
        dataset / "candidate_summary.csv",
        dataset / "candidate_audit.json",
        dataset / "preparation_summary.json",
        dataset / "preparation_bundle.zip",
    ]
    for source in members:
        if source.is_file():
            target = backup / source.relative_to(dataset)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    return backup


def rebuild(
    *,
    dataset_directory: Path,
    zone_config_path: Path,
    merge_iou: float,
    allow_reset_human_annotations: bool,
) -> dict[str, Any]:
    dataset = dataset_directory.expanduser().resolve()
    if not dataset.is_dir():
        raise FileNotFoundError(f"Dataset not found: {dataset}")
    manifest_path = dataset / MANIFEST_FILENAME
    ground_truth_path = dataset / "annotations" / GROUND_TRUTH_FILENAME
    prediction_paths = [
        dataset / "predictions" / "C_predictions.json",
        dataset / "predictions" / "D_predictions.json",
    ]
    for path in [manifest_path, ground_truth_path, *prediction_paths, zone_config_path]:
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    manifest = read_json(manifest_path)
    existing_ground_truth = read_json(ground_truth_path)
    if _has_human_work(existing_ground_truth) and not allow_reset_human_annotations:
        raise ValueError(
            "Human annotation work already exists. This rebuild changes candidate IDs. "
            "Do not continue unless you intentionally pass --allow-reset-human-annotations."
        )

    backup_directory = _backup_existing(dataset)
    zone = read_json(zone_config_path)
    prediction_documents = [read_json(path) for path in prediction_paths]

    manifest["schema_version"] = "2.2.2"
    manifest["updated_at_utc"] = utc_now_iso()
    manifest["evaluation_zone"] = zone
    if isinstance(manifest.get("sample_plan"), dict):
        manifest["sample_plan"]["schema_version"] = "2.2.2"
        manifest["sample_plan"]["evaluation_zone"] = zone

    candidates = merge_prediction_union(
        dataset_id=str(manifest["dataset_id"]),
        frames=manifest["frames"],
        prediction_documents=prediction_documents,
        merge_iou_threshold=merge_iou,
        evaluation_zone=zone,
    )
    audit = validate_candidate_union(
        candidates,
        prediction_documents=prediction_documents,
    )
    if not audit["valid"]:
        raise RuntimeError("Candidate audit failed: " + "; ".join(audit["errors"]))

    write_json(dataset / CANDIDATES_FILENAME, candidates)
    ground_truth = create_initial_ground_truth(
        dataset_id=str(manifest["dataset_id"]),
        manifest=manifest,
    )
    ground_truth_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(ground_truth_path, ground_truth)
    exports = export_ground_truth(
        dataset_directory=dataset,
        ground_truth=ground_truth,
        candidates=candidates,
    )

    manifest["candidate_union"] = {
        "path": CANDIDATES_FILENAME,
        "matching_algorithm": candidates["matching_algorithm"],
        "merge_iou_threshold": merge_iou,
        "candidate_count": audit["candidate_count"],
        "review_candidate_count": audit["review_candidate_count"],
        "out_of_scope_candidate_count": audit["out_of_scope_candidate_count"],
        "boundary_candidate_count": audit["boundary_candidate_count"],
        "candidate_audit": audit,
        "evaluation_zone": zone,
    }
    manifest["ground_truth"] = {
        "path": f"annotations/{GROUND_TRUTH_FILENAME}",
        "status": "created_blank_for_v2_2_2",
    }
    manifest["v2_2_2_rebuild"] = {
        "rebuilt_at_utc": utc_now_iso(),
        "reused_stored_predictions": True,
        "gpu_inference_rerun": False,
        "backup_directory": str(backup_directory),
        "evaluation_zone": zone,
        "matching_algorithm": candidates["matching_algorithm"],
    }
    write_json(manifest_path, manifest)

    preview_directory = dataset / "candidate_previews"
    if preview_directory.is_dir():
        shutil.rmtree(preview_directory)
    artifacts = write_preparation_artifacts(
        dataset_directory=dataset,
        manifest=manifest,
        prediction_documents=prediction_documents,
        candidates=candidates,
        bundle_name="v2_2_2_rebuild_bundle.zip",
    )

    summary = {
        "status": "success",
        "version": "2.2.2",
        "dataset_directory": str(dataset),
        "gpu_inference_rerun": False,
        "backup_directory": str(backup_directory),
        "matching_algorithm": candidates["matching_algorithm"],
        "evaluation_zone": zone,
        "candidate_audit": audit,
        "exports": exports,
        "artifacts": artifacts,
        "next_command": (
            f'python annotate_v2_2.py --dataset "{dataset}"'
        ),
    }
    write_json(dataset / "v2_2_2_rebuild_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Rebuild the approved V2.2.2 one-to-one C/D candidate union and "
            "Mixkit-only y>=350 evaluation zone from stored predictions."
        )
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--zone-config", default=str(DEFAULT_ZONE_CONFIG))
    parser.add_argument("--merge-iou", type=float, default=0.50)
    parser.add_argument(
        "--allow-reset-human-annotations",
        action="store_true",
        help="Destructively reset existing human annotations after making a backup.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not (0.0 <= args.merge_iou <= 1.0):
        raise ValueError("--merge-iou must be in [0, 1].")
    summary = rebuild(
        dataset_directory=Path(args.dataset),
        zone_config_path=Path(args.zone_config).expanduser().resolve(),
        merge_iou=args.merge_iou,
        allow_reset_human_annotations=bool(args.allow_reset_human_annotations),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
