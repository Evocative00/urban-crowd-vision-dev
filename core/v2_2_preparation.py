"""Preparation-artifact writers shared by initial V2.2.2 prepare and rebuild."""

from __future__ import annotations

import csv
import zipfile
from pathlib import Path
from typing import Any

import cv2

from .evaluation_zone import horizontal_boundary_y, normalize_evaluation_zone
from .runtime_info import utc_now_iso, write_json
from .unicode_image_io import read_image, write_image
from .v2_2_dataset import (
    CANDIDATES_FILENAME,
    MANIFEST_FILENAME,
    validate_candidate_union,
)


def prediction_path(dataset_directory: Path, label: str) -> Path:
    return dataset_directory / "predictions" / f"{label}_predictions.json"


def prediction_count_map(document: dict[str, Any]) -> dict[str, int]:
    return {
        str(frame.get("frame_id")): len(frame.get("detections", []))
        for frame in document.get("frames", [])
        if isinstance(frame, dict) and frame.get("frame_id")
    }


def candidate_preview(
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


def write_preparation_artifacts(
    *,
    dataset_directory: Path,
    manifest: dict[str, Any],
    prediction_documents: list[dict[str, Any]],
    candidates: dict[str, Any],
    bundle_name: str = "preparation_bundle.zip",
) -> dict[str, str]:
    prediction_counts = {
        str(document["model_label"]): prediction_count_map(document)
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
                candidate_preview(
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
        *[prediction_path(dataset_directory, label) for label in ("C", "D")],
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
