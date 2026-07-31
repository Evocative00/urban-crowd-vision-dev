"""Prepare the approved 24-frame V2.2 evaluation dataset and C/D candidate union."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import cv2

from core.detector import UltralyticsPersonDetector
from core.evaluation_zone import horizontal_boundary_y, normalize_evaluation_zone
from core.runtime_info import collect_runtime_info, sha256_file, utc_now_iso, write_json
from core.unicode_image_io import read_image, write_image
from core.v2_2_dataset import (
    CANDIDATES_FILENAME,
    GROUND_TRUTH_FILENAME,
    MANIFEST_FILENAME,
    create_contact_sheet,
    create_initial_ground_truth,
    create_manifest,
    export_ground_truth,
    extract_sample_frames,
    merge_prediction_union,
    prediction_document,
    validate_candidate_union,
    read_json,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_ID = "crossing_v2_2_24f"
DEFAULT_SAMPLE_PLAN = PROJECT_ROOT / "config" / "v2_2_crossing_sample_plan.json"
DEFAULT_VIDEO = PROJECT_ROOT / "data" / "raw_videos" / "crossing.mp4"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "v2_2_eval"
DEFAULT_MODELS = {
    "C": PROJECT_ROOT / "models" / "yolo11n.pt",
    "D": PROJECT_ROOT / "models" / "yolo11s.pt",
}


def _prediction_path(dataset_directory: Path, label: str) -> Path:
    return dataset_directory / "predictions" / f"{label}_predictions.json"


def _prediction_count_map(document: dict[str, Any]) -> dict[str, int]:
    return {
        str(frame.get("frame_id")): len(frame.get("detections", []))
        for frame in document.get("frames", [])
        if isinstance(frame, dict) and frame.get("frame_id")
    }


def _candidate_preview(
    *,
    dataset_directory: Path,
    frame_record: dict[str, Any],
    candidate_frame: dict[str, Any],
    output_path: Path,
    evaluation_zone: dict[str, Any] | None = None,
) -> Path:
    image = read_image(dataset_directory / str(frame_record["image_path"]))
    if image is None:
        raise RuntimeError(f"Could not read {frame_record['image_path']} for preview.")

    boundary_y = horizontal_boundary_y(evaluation_zone)
    if boundary_y is not None:
        line_y = int(round(boundary_y))
        if line_y > 0:
            top = min(line_y, image.shape[0])
            image[:top] = (image[:top].astype("float32") * 0.52).astype("uint8")
        if 0 <= line_y < image.shape[0]:
            cv2.line(
                image,
                (0, line_y),
                (image.shape[1] - 1, line_y),
                (0, 140, 255),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                image,
                "ABOVE: QUALITATIVE ONLY",
                (15, max(25, line_y - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (0, 140, 255),
                2,
                cv2.LINE_AA,
            )

    for candidate in candidate_frame.get("candidates", []):
        x1, y1, x2, y2 = [int(round(float(value))) for value in candidate["bbox_xyxy"]]
        if not bool(candidate.get("requires_review", True)):
            color = (125, 125, 125)
        else:
            labels = set(str(value) for value in candidate.get("model_labels", []))
            if labels == {"C", "D"}:
                color = (0, 220, 255)
            elif labels == {"C"}:
                color = (255, 220, 0)
            else:
                color = (255, 0, 255)
        segment = 14
        for x in range(x1, x2, segment * 2):
            cv2.line(image, (x, y1), (min(x + segment, x2), y1), color, 2)
            cv2.line(image, (x, y2), (min(x + segment, x2), y2), color, 2)
        for y in range(y1, y2, segment * 2):
            cv2.line(image, (x1, y), (x1, min(y + segment, y2)), color, 2)
            cv2.line(image, (x2, y), (x2, min(y + segment, y2)), color, 2)
    cv2.rectangle(image, (8, 8), (1050, 72), (0, 0, 0), -1)
    cv2.putText(
        image,
        (
            f"Frame {frame_record['frame_index']} | total={candidate_frame.get('candidate_count', 0)} "
            f"review={candidate_frame.get('review_candidate_count', 0)} "
            f"qual-only={candidate_frame.get('out_of_scope_candidate_count', 0)}"
        ),
        (20, 43),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.74,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not write_image(output_path, image, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
        raise RuntimeError(f"Could not write candidate preview: {output_path}")
    return output_path

def _write_preparation_artifacts(
    *,
    dataset_directory: Path,
    manifest: dict[str, Any],
    prediction_documents: list[dict[str, Any]],
    candidates: dict[str, Any],
    bundle_name: str = "preparation_bundle.zip",
) -> dict[str, str]:
    prediction_counts = {
        str(document["model_label"]): _prediction_count_map(document)
        for document in prediction_documents
    }
    candidate_frames = {
        str(frame["frame_id"]): frame for frame in candidates.get("frames", [])
    }
    evaluation_zone = normalize_evaluation_zone(
        manifest.get("evaluation_zone") or candidates.get("evaluation_zone")
    )
    rows: list[dict[str, Any]] = []
    preview_paths: list[Path] = []
    preview_indices = {0, 46, 240, 293, 516, 560}
    for frame_record in manifest["frames"]:
        frame_id = str(frame_record["frame_id"])
        candidate_frame = candidate_frames.get(
            frame_id,
            {
                "candidate_count": 0,
                "review_candidate_count": 0,
                "out_of_scope_candidate_count": 0,
                "boundary_candidate_count": 0,
                "candidates": [],
            },
        )
        shared = 0
        c_only = 0
        d_only = 0
        for candidate in candidate_frame.get("candidates", []):
            labels = set(str(value) for value in candidate.get("model_labels", []))
            if labels == {"C", "D"}:
                shared += 1
            elif labels == {"C"}:
                c_only += 1
            elif labels == {"D"}:
                d_only += 1
        rows.append(
            {
                "frame_id": frame_id,
                "frame_index": frame_record["frame_index"],
                "timestamp_sec": frame_record.get("timestamp_sec", ""),
                "sample_type": frame_record.get("sample_type", ""),
                "tags": "|".join(str(value) for value in frame_record.get("tags", [])),
                "C_prediction_count": prediction_counts.get("C", {}).get(frame_id, 0),
                "D_prediction_count": prediction_counts.get("D", {}).get(frame_id, 0),
                "union_candidate_count": candidate_frame.get("candidate_count", 0),
                "review_candidate_count": candidate_frame.get(
                    "review_candidate_count", 0
                ),
                "out_of_scope_candidate_count": candidate_frame.get(
                    "out_of_scope_candidate_count", 0
                ),
                "boundary_candidate_count": candidate_frame.get(
                    "boundary_candidate_count", 0
                ),
                "matched_pair_count": candidate_frame.get("matched_pair_count", 0),
                "shared_C_D": shared,
                "C_only": c_only,
                "D_only": d_only,
            }
        )
        if int(frame_record["frame_index"]) in preview_indices:
            preview_paths.append(
                _candidate_preview(
                    dataset_directory=dataset_directory,
                    frame_record=frame_record,
                    candidate_frame=candidate_frame,
                    output_path=dataset_directory
                    / "candidate_previews"
                    / f"{frame_id}.jpg",
                    evaluation_zone=evaluation_zone,
                )
            )

    summary_csv = dataset_directory / "candidate_summary.csv"
    with summary_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    audit = validate_candidate_union(
        candidates,
        prediction_documents=prediction_documents,
    )
    audit_path = dataset_directory / "candidate_audit.json"
    write_json(audit_path, audit)
    preparation_summary = {
        "schema_version": "2.2.2",
        "dataset_id": manifest.get("dataset_id"),
        "created_at_utc": utc_now_iso(),
        "sampled_frame_count": len(manifest.get("frames", [])),
        "candidate_count": sum(int(row["union_candidate_count"]) for row in rows),
        "review_candidate_count": sum(
            int(row["review_candidate_count"]) for row in rows
        ),
        "out_of_scope_candidate_count": sum(
            int(row["out_of_scope_candidate_count"]) for row in rows
        ),
        "boundary_candidate_count": sum(
            int(row["boundary_candidate_count"]) for row in rows
        ),
        "prediction_totals": {
            label: sum(counts.values()) for label, counts in prediction_counts.items()
        },
        "candidate_composition": {
            "shared_C_D": sum(int(row["shared_C_D"]) for row in rows),
            "C_only": sum(int(row["C_only"]) for row in rows),
            "D_only": sum(int(row["D_only"]) for row in rows),
        },
        "matching_algorithm": candidates.get("matching_algorithm"),
        "candidate_audit": audit,
        "evaluation_zone": evaluation_zone,
        "review_gate": (
            "Mixkit-only y>=350 scope and one-to-one C/D matching approved. "
            "Manual annotation may begin after this audit is valid."
        ),
    }
    summary_json = dataset_directory / "preparation_summary.json"
    write_json(summary_json, preparation_summary)

    bundle_path = dataset_directory / bundle_name
    members = [
        dataset_directory / MANIFEST_FILENAME,
        dataset_directory / CANDIDATES_FILENAME,
        summary_csv,
        summary_json,
        audit_path,
        dataset_directory / "sample_contact_sheet.jpg",
        *[_prediction_path(dataset_directory, label) for label in ("C", "D")],
        *preview_paths,
    ]
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for member in members:
            if member.is_file():
                archive.write(
                    member,
                    arcname=str(member.relative_to(dataset_directory)).replace("\\", "/"),
                )
    return {
        "candidate_summary_csv": str(summary_csv),
        "preparation_summary_json": str(summary_json),
        "candidate_audit_json": str(audit_path),
        "preparation_bundle_zip": str(bundle_path),
        "candidate_preview_directory": str(dataset_directory / "candidate_previews"),
    }

def _run_model_predictions(
    *,
    dataset_directory: Path,
    manifest: dict[str, Any],
    model_label: str,
    model_path: Path,
    imgsz: int,
    base_confidence: float,
    device: str,
    warmup_iterations: int,
) -> dict[str, Any]:
    detector = UltralyticsPersonDetector(
        model_path,
        conf=base_confidence,
        imgsz=imgsz,
        device=device,
    )
    frames = manifest["frames"]
    if not frames:
        raise ValueError("Dataset manifest has no frames.")
    first_image = read_image(dataset_directory / str(frames[0]["image_path"]))
    if first_image is None:
        raise RuntimeError(f"Could not read {frames[0]['image_path']}")
    warmup = detector.warmup(first_image, iterations=warmup_iterations)

    detections_by_frame: dict[str, list[dict[str, Any]]] = {}
    for position, frame_record in enumerate(frames, start=1):
        image_path = dataset_directory / str(frame_record["image_path"])
        image = read_image(image_path)
        if image is None:
            raise RuntimeError(f"Could not read sampled frame: {image_path}")
        detections = detector.predict(image)
        detections_by_frame[str(frame_record["frame_id"])] = [
            {
                "detection_id": f"{model_label}_{frame_record['frame_id']}_{index:04d}",
                "bbox_xyxy": [
                    detection.x1,
                    detection.y1,
                    detection.x2,
                    detection.y2,
                ],
                "confidence": detection.confidence,
                "class_id": detection.class_id,
            }
            for index, detection in enumerate(detections)
        ]
        print(
            f"[{model_label}] {position:02d}/{len(frames):02d} "
            f"{frame_record['frame_id']}: {len(detections)} detections"
        )

    model_info = detector.model_info
    model_info["warmup"] = warmup
    document = prediction_document(
        dataset_id=str(manifest["dataset_id"]),
        model_label=model_label,
        model_info=model_info,
        frames=frames,
        detections_by_frame=detections_by_frame,
        base_confidence=base_confidence,
        imgsz=imgsz,
    )
    output_path = _prediction_path(dataset_directory, model_label)
    write_json(output_path, document)
    return document


def _ensure_manifest(
    *,
    dataset_directory: Path,
    dataset_id: str,
    video_path: Path,
    sample_plan: dict[str, Any],
    force: bool,
) -> dict[str, Any]:
    manifest_path = dataset_directory / MANIFEST_FILENAME
    if force and dataset_directory.exists():
        shutil.rmtree(dataset_directory)
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        current_video_sha = sha256_file(video_path)
        stored_video_sha = str(manifest.get("video", {}).get("sha256", ""))
        if stored_video_sha and current_video_sha != stored_video_sha:
            raise ValueError(
                "The existing V2.2 dataset was created from a different video. "
                "Use --force only after backing up any annotations."
            )
        manifest["schema_version"] = "2.2.2"
        manifest["sample_plan"] = dict(sample_plan)
        manifest["evaluation_zone"] = normalize_evaluation_zone(
            sample_plan.get("evaluation_zone")
        )
        return manifest

    dataset_directory.mkdir(parents=True, exist_ok=True)
    video_info, frames = extract_sample_frames(
        video_path=video_path,
        dataset_directory=dataset_directory,
        plan=sample_plan,
        jpeg_quality=95,
    )
    manifest = create_manifest(
        dataset_id=dataset_id,
        dataset_directory=dataset_directory,
        video_info=video_info,
        plan=sample_plan,
        frames=frames,
    )
    write_json(manifest_path, manifest)
    create_contact_sheet(
        dataset_directory=dataset_directory,
        frames=frames,
        output_path=dataset_directory / "sample_contact_sheet.jpg",
        columns=4,
    )
    return manifest


def prepare_dataset(args: argparse.Namespace) -> dict[str, Any]:
    video_path = Path(args.input).expanduser().resolve()
    plan_path = Path(args.sample_plan).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    dataset_directory = output_root / args.dataset_id
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")
    if not plan_path.is_file():
        raise FileNotFoundError(f"Sample plan not found: {plan_path}")
    sample_plan = read_json(plan_path)

    manifest = _ensure_manifest(
        dataset_directory=dataset_directory,
        dataset_id=args.dataset_id,
        video_path=video_path,
        sample_plan=sample_plan,
        force=bool(args.force),
    )

    annotation_path_existing = dataset_directory / "annotations" / GROUND_TRUTH_FILENAME
    if args.force_inference and annotation_path_existing.is_file() and not args.allow_candidate_rebuild:
        existing_ground_truth = read_json(annotation_path_existing)
        has_human_work = any(
            frame.get("annotations")
            or frame.get("rejected_candidate_ids")
            or frame.get("review_status") in {"in_progress", "completed"}
            for frame in existing_ground_truth.get("frames", [])
        )
        if has_human_work:
            raise ValueError(
                "Human annotations already exist. Rebuilding predictions can change candidate IDs. "
                "Back up the dataset and add --allow-candidate-rebuild only if this is intentional."
            )

    preparation_artifacts: dict[str, str] = {}
    prediction_documents: list[dict[str, Any]] = []
    if not args.skip_inference:
        for label, model_value in (("C", args.model_c), ("D", args.model_d)):
            model_path = Path(model_value).expanduser().resolve()
            if not model_path.is_file():
                raise FileNotFoundError(f"Model {label} not found: {model_path}")
            prediction_path = _prediction_path(dataset_directory, label)
            if prediction_path.is_file() and not args.force_inference:
                document = read_json(prediction_path)
                print(f"[{label}] Reusing stored predictions: {prediction_path}")
            else:
                document = _run_model_predictions(
                    dataset_directory=dataset_directory,
                    manifest=manifest,
                    model_label=label,
                    model_path=model_path,
                    imgsz=args.imgsz,
                    base_confidence=args.candidate_conf,
                    device=args.device,
                    warmup_iterations=args.warmup_iterations,
                )
            prediction_documents.append(document)

        candidates = merge_prediction_union(
            dataset_id=args.dataset_id,
            frames=manifest["frames"],
            prediction_documents=prediction_documents,
            merge_iou_threshold=args.merge_iou,
            evaluation_zone=manifest.get("evaluation_zone"),
        )
        candidates_path = dataset_directory / CANDIDATES_FILENAME
        write_json(candidates_path, candidates)
        manifest["prediction_sets"] = [
            {
                "model_label": document["model_label"],
                "path": str(
                    _prediction_path(dataset_directory, str(document["model_label"]))
                    .relative_to(dataset_directory)
                ).replace("\\", "/"),
                "base_confidence": document["base_confidence"],
                "imgsz": document["imgsz"],
                "model_info": document.get("model_info", {}),
            }
            for document in prediction_documents
        ]
        manifest["candidate_union"] = {
            "path": CANDIDATES_FILENAME,
            "matching_algorithm": candidates.get("matching_algorithm"),
            "merge_iou_threshold": args.merge_iou,
            "candidate_count": sum(
                int(frame.get("candidate_count", 0))
                for frame in candidates.get("frames", [])
            ),
            "review_candidate_count": sum(
                int(frame.get("review_candidate_count", 0))
                for frame in candidates.get("frames", [])
            ),
            "out_of_scope_candidate_count": sum(
                int(frame.get("out_of_scope_candidate_count", 0))
                for frame in candidates.get("frames", [])
            ),
            "candidate_audit": candidates.get("audit", {}),
            "evaluation_zone": manifest.get("evaluation_zone"),
        }
    else:
        candidates_path = dataset_directory / CANDIDATES_FILENAME
        candidates = read_json(candidates_path) if candidates_path.is_file() else None

    annotation_path = dataset_directory / "annotations" / GROUND_TRUTH_FILENAME
    if annotation_path.is_file():
        existing_ground_truth = read_json(annotation_path)
        has_human_work = any(
            frame.get("annotations")
            or frame.get("rejected_candidate_ids")
            or frame.get("review_status") in {"in_progress", "completed"}
            for frame in existing_ground_truth.get("frames", [])
        )
        existing_zone = normalize_evaluation_zone(
            existing_ground_truth.get("evaluation_zone")
        )
        target_zone = normalize_evaluation_zone(manifest.get("evaluation_zone"))
        if has_human_work and existing_zone != target_zone:
            raise ValueError(
                "Existing human annotations use a different evaluation zone. "
                "Back up the dataset before migration."
            )
        if has_human_work:
            ground_truth = existing_ground_truth
            ground_truth["schema_version"] = "2.2.2"
            ground_truth["evaluation_zone"] = target_zone
        else:
            ground_truth = create_initial_ground_truth(
                dataset_id=args.dataset_id,
                manifest=manifest,
            )
    else:
        ground_truth = create_initial_ground_truth(
            dataset_id=args.dataset_id,
            manifest=manifest,
        )
    annotation_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(annotation_path, ground_truth)
    exports = export_ground_truth(
        dataset_directory=dataset_directory,
        ground_truth=ground_truth,
        candidates=candidates,
    )

    manifest["schema_version"] = "2.2.2"
    manifest["updated_at_utc"] = utc_now_iso()
    manifest["ground_truth"] = {
        "path": str(annotation_path.relative_to(dataset_directory)).replace("\\", "/"),
        "status": "created" if not annotation_path.is_file() else "available",
    }
    manifest["preparation"] = {
        "prepared_at_utc": utc_now_iso(),
        "sample_plan_path": str(plan_path),
        "runtime": collect_runtime_info(),
        "skip_inference": bool(args.skip_inference),
        "candidate_confidence": args.candidate_conf,
        "imgsz": args.imgsz,
        "device": args.device,
        "matching_algorithm": (
            candidates.get("matching_algorithm") if candidates else None
        ),
        "evaluation_zone": manifest.get("evaluation_zone"),
    }
    write_json(dataset_directory / MANIFEST_FILENAME, manifest)
    if prediction_documents and candidates:
        preparation_artifacts = _write_preparation_artifacts(
            dataset_directory=dataset_directory,
            manifest=manifest,
            prediction_documents=prediction_documents,
            candidates=candidates,
        )

    summary = {
        "status": "success",
        "dataset_id": args.dataset_id,
        "dataset_directory": str(dataset_directory),
        "sampled_frame_count": len(manifest["frames"]),
        "sample_contact_sheet": str(dataset_directory / "sample_contact_sheet.jpg"),
        "candidate_count": (
            sum(
                int(frame.get("candidate_count", 0))
                for frame in candidates.get("frames", [])
            )
            if candidates
            else 0
        ),
        "ground_truth_json": str(annotation_path),
        "exports": exports,
        "preparation_artifacts": preparation_artifacts,
        "next_command": (
            f'python annotate_v2_2.py --dataset "{dataset_directory}"'
        ),
        "review_before_annotation": preparation_artifacts.get("preparation_bundle_zip"),
        "annotation_approved": True,
        "note": (
            "The 24 sampled frames are Mixkit-only preliminary model-selection data. "
            "The y>=350 zone is not reused for field videos."
        ),
    }
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract the approved 24 Mixkit frames, run C/D at a low base confidence, "
            "and build a deduplicated candidate union for manual review."
        )
    )
    parser.add_argument("--input", default=str(DEFAULT_VIDEO), help="Source video path")
    parser.add_argument(
        "--sample-plan", default=str(DEFAULT_SAMPLE_PLAN), help="Sample-plan JSON path"
    )
    parser.add_argument(
        "--output-root", default=str(DEFAULT_OUTPUT_ROOT), help="Dataset output root"
    )
    parser.add_argument("--dataset-id", default=DEFAULT_DATASET_ID)
    parser.add_argument("--model-c", default=str(DEFAULT_MODELS["C"]))
    parser.add_argument("--model-d", default=str(DEFAULT_MODELS["D"]))
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--candidate-conf", type=float, default=0.20)
    parser.add_argument("--merge-iou", type=float, default=0.50)
    parser.add_argument("--device", default="0")
    parser.add_argument("--warmup-iterations", type=int, default=3)
    parser.add_argument(
        "--skip-inference",
        action="store_true",
        help="Extract frames and initialize blank ground truth without running YOLO.",
    )
    parser.add_argument(
        "--force-inference",
        action="store_true",
        help="Recompute C/D predictions while preserving existing annotations.",
    )
    parser.add_argument(
        "--allow-candidate-rebuild",
        action="store_true",
        help="Allow --force-inference after human annotation. Back up the dataset first.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete and recreate the dataset directory. Back up annotations first.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not (0.0 < args.candidate_conf <= 1.0):
        raise ValueError("--candidate-conf must be in (0, 1].")
    if not (0.0 <= args.merge_iou <= 1.0):
        raise ValueError("--merge-iou must be in [0, 1].")
    summary = prepare_dataset(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
