"""Dataset, candidate-union, annotation, and export utilities for V2.2.

The V2.2 workflow deliberately keeps annotation data separate from detector output:

1. ``dataset_manifest.json`` records the source video and sampled frames.
2. ``predictions/*.json`` stores raw model predictions at a low base confidence.
3. ``candidates.json`` stores a deduplicated C/D union used only to accelerate review.
4. ``annotations/ground_truth.json`` stores human-verified labels.

Only verified ``person`` annotations are treated as counting ground truth. Explicit
``hard_negative`` boxes identify photos, advertisements, reflections, mannequins,
or other person-like content that should not be counted. ``ignore`` boxes mark
ambiguous regions that are excluded from detection scoring.
"""

from __future__ import annotations

import csv
import json
import math
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np

from .evaluation_zone import (
    box_anchor,
    box_in_evaluation_zone,
    candidate_zone_membership,
    normalize_evaluation_zone,
)
from .runtime_info import sha256_file, utc_now_iso, write_json
from .unicode_image_io import read_image, write_image


V2_2_SCHEMA_VERSION = "2.2.2"
GROUND_TRUTH_FILENAME = "ground_truth.json"
CANDIDATES_FILENAME = "candidates.json"
MANIFEST_FILENAME = "dataset_manifest.json"

VALID_LABELS = {"person", "hard_negative", "ignore"}
VALID_REVIEW_STATUSES = {"not_started", "in_progress", "completed"}
CATEGORY_IDS = {"person": 1, "hard_negative": 2, "ignore": 3}


def read_json(path: str | Path) -> dict[str, Any]:
    input_path = Path(path)
    with input_path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {input_path}.")
    return value


def normalize_xyxy(
    box: Sequence[float | int],
    *,
    width: int | None = None,
    height: int | None = None,
) -> list[float]:
    """Return an ordered, optionally clipped ``[x1, y1, x2, y2]`` box."""
    if len(box) != 4:
        raise ValueError("A bounding box must contain exactly four values.")
    x1, y1, x2, y2 = (float(value) for value in box)
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        raise ValueError("Bounding box coordinates must be finite.")
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    if width is not None:
        if width < 1:
            raise ValueError("width must be positive.")
        x1 = min(max(x1, 0.0), float(width - 1))
        x2 = min(max(x2, 0.0), float(width - 1))
    if height is not None:
        if height < 1:
            raise ValueError("height must be positive.")
        y1 = min(max(y1, 0.0), float(height - 1))
        y2 = min(max(y2, 0.0), float(height - 1))
    return [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)]


def box_area(box: Sequence[float | int]) -> float:
    x1, y1, x2, y2 = normalize_xyxy(box)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def box_iou(first: Sequence[float | int], second: Sequence[float | int]) -> float:
    ax1, ay1, ax2, ay2 = normalize_xyxy(first)
    bx1, by1, bx2, by2 = normalize_xyxy(second)
    intersection_width = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    intersection_height = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = intersection_width * intersection_height
    union = box_area(first) + box_area(second) - intersection
    return intersection / union if union > 0.0 else 0.0


def box_center(box: Sequence[float | int]) -> tuple[float, float]:
    x1, y1, x2, y2 = normalize_xyxy(box)
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def point_in_box(point: tuple[float, float], box: Sequence[float | int]) -> bool:
    x1, y1, x2, y2 = normalize_xyxy(box)
    x, y = point
    return x1 <= x <= x2 and y1 <= y <= y2


def box_xyxy_to_xywh(box: Sequence[float | int]) -> list[float]:
    x1, y1, x2, y2 = normalize_xyxy(box)
    return [round(x1, 3), round(y1, 3), round(x2 - x1, 3), round(y2 - y1, 3)]


def probe_video(path: str | Path) -> dict[str, Any]:
    video_path = Path(path).expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    duration = frame_count / fps if fps > 0 else None
    return {
        "path": str(video_path),
        "sha256": sha256_file(video_path),
        "fps": round(fps, 6),
        "width": width,
        "height": height,
        "frame_count": frame_count,
        "duration_seconds": round(duration, 6) if duration is not None else None,
        "file_size_bytes": video_path.stat().st_size,
    }


def validate_sample_plan(
    plan: Mapping[str, Any],
    *,
    total_frames: int | None = None,
) -> list[dict[str, Any]]:
    samples_value = plan.get("samples")
    if not isinstance(samples_value, list) or not samples_value:
        raise ValueError("The sample plan must contain a non-empty 'samples' list.")

    normalized: list[dict[str, Any]] = []
    seen: set[int] = set()
    for position, raw in enumerate(samples_value):
        if not isinstance(raw, Mapping):
            raise ValueError(f"Sample at position {position} is not an object.")
        try:
            frame_index = int(raw["frame_index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Sample at position {position} has no valid frame_index.") from exc
        if frame_index < 0:
            raise ValueError("frame_index must be >= 0.")
        if total_frames is not None and frame_index >= total_frames:
            raise ValueError(
                f"Sample frame {frame_index} is outside the video ({total_frames} frames)."
            )
        if frame_index in seen:
            raise ValueError(f"Duplicate sample frame_index: {frame_index}")
        seen.add(frame_index)
        tags_raw = raw.get("tags", [])
        if tags_raw is None:
            tags_raw = []
        if not isinstance(tags_raw, list):
            raise ValueError(f"tags for frame {frame_index} must be a list.")
        normalized.append(
            {
                "frame_index": frame_index,
                "sample_type": str(raw.get("sample_type", "regular")),
                "tags": [str(value) for value in tags_raw],
                "reason": str(raw.get("reason", "")),
                "notes": str(raw.get("notes", "")),
            }
        )
    normalized.sort(key=lambda item: item["frame_index"])
    return normalized


def _safe_frame_id(frame_index: int) -> str:
    return f"frame_{int(frame_index):04d}"


def extract_sample_frames(
    *,
    video_path: str | Path,
    dataset_directory: str | Path,
    plan: Mapping[str, Any],
    jpeg_quality: int = 95,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Extract planned frames sequentially to avoid unreliable random seeking."""
    if not (1 <= int(jpeg_quality) <= 100):
        raise ValueError("jpeg_quality must be in [1, 100].")

    dataset_dir = Path(dataset_directory)
    frames_dir = dataset_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    video_info = probe_video(video_path)
    samples = validate_sample_plan(plan, total_frames=int(video_info["frame_count"]))
    requested = {int(sample["frame_index"]): sample for sample in samples}

    capture = cv2.VideoCapture(str(Path(video_path).expanduser().resolve()))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    extracted: dict[int, dict[str, Any]] = {}
    frame_index = 0
    max_requested = max(requested)
    try:
        while frame_index <= max_requested:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index in requested:
                frame_id = _safe_frame_id(frame_index)
                output_path = frames_dir / f"{frame_id}.jpg"
                success = write_image(
                    output_path,
                    frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
                )
                if not success:
                    raise RuntimeError(f"Could not write sampled frame: {output_path}")
                sample = requested[frame_index]
                extracted[frame_index] = {
                    "frame_id": frame_id,
                    "frame_index": frame_index,
                    "timestamp_sec": round(
                        frame_index / float(video_info["fps"]), 6
                    )
                    if float(video_info["fps"]) > 0
                    else None,
                    "image_path": str(output_path.relative_to(dataset_dir)).replace("\\", "/"),
                    "image_sha256": sha256_file(output_path),
                    "width": int(frame.shape[1]),
                    "height": int(frame.shape[0]),
                    "sample_type": sample["sample_type"],
                    "tags": list(sample["tags"]),
                    "reason": sample["reason"],
                    "notes": sample["notes"],
                }
            frame_index += 1
    finally:
        capture.release()

    missing = sorted(set(requested) - set(extracted))
    if missing:
        raise RuntimeError(f"Could not extract planned frames: {missing}")
    return video_info, [extracted[index] for index in sorted(extracted)]


def create_contact_sheet(
    *,
    dataset_directory: str | Path,
    frames: Sequence[Mapping[str, Any]],
    output_path: str | Path,
    columns: int = 4,
    thumb_width: int = 448,
    thumb_height: int = 252,
) -> Path:
    if columns < 1:
        raise ValueError("columns must be >= 1.")
    dataset_dir = Path(dataset_directory)
    output = Path(output_path)
    rows = int(math.ceil(len(frames) / columns))
    label_height = 44
    canvas = np.full(
        (rows * (thumb_height + label_height), columns * thumb_width, 3),
        245,
        dtype=np.uint8,
    )
    for index, frame_record in enumerate(frames):
        image_path = dataset_dir / str(frame_record["image_path"])
        image = read_image(image_path)
        if image is None:
            continue
        resized = cv2.resize(image, (thumb_width, thumb_height), interpolation=cv2.INTER_AREA)
        row, column = divmod(index, columns)
        x = column * thumb_width
        y = row * (thumb_height + label_height)
        canvas[y : y + thumb_height, x : x + thumb_width] = resized
        frame_index = int(frame_record["frame_index"])
        timestamp = frame_record.get("timestamp_sec")
        sample_type = str(frame_record.get("sample_type", ""))
        text = f"#{frame_index} | {float(timestamp):.2f}s | {sample_type}" if timestamp is not None else f"#{frame_index} | {sample_type}"
        cv2.putText(
            canvas,
            text,
            (x + 8, y + thumb_height + 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    if not write_image(output, canvas):
        raise RuntimeError(f"Could not write contact sheet: {output}")
    return output


def create_manifest(
    *,
    dataset_id: str,
    dataset_directory: str | Path,
    video_info: Mapping[str, Any],
    plan: Mapping[str, Any],
    frames: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    dataset_dir = Path(dataset_directory).resolve()
    evaluation_zone = normalize_evaluation_zone(plan.get("evaluation_zone"))
    return {
        "schema_version": V2_2_SCHEMA_VERSION,
        "dataset_id": str(dataset_id),
        "created_at_utc": utc_now_iso(),
        "updated_at_utc": utc_now_iso(),
        "dataset_directory": str(dataset_dir),
        "purpose": "V2.2 preliminary model and confidence selection; not the final 120/40-frame research ground truth.",
        "video": dict(video_info),
        "sample_plan": deepcopy(dict(plan)),
        "evaluation_zone": evaluation_zone,
        "frames": [deepcopy(dict(record)) for record in frames],
        "prediction_sets": [],
        "candidate_union": None,
        "ground_truth": {
            "path": f"annotations/{GROUND_TRUTH_FILENAME}",
            "status": "not_started",
        },
    }

def prediction_document(
    *,
    dataset_id: str,
    model_label: str,
    model_info: Mapping[str, Any],
    frames: Sequence[Mapping[str, Any]],
    detections_by_frame: Mapping[str, Sequence[Mapping[str, Any]]],
    base_confidence: float,
    imgsz: int,
) -> dict[str, Any]:
    output_frames: list[dict[str, Any]] = []
    for frame in frames:
        frame_id = str(frame["frame_id"])
        detections: list[dict[str, Any]] = []
        for index, raw in enumerate(detections_by_frame.get(frame_id, [])):
            box = normalize_xyxy(
                raw["bbox_xyxy"],
                width=int(frame["width"]),
                height=int(frame["height"]),
            )
            detections.append(
                {
                    "detection_id": str(
                        raw.get("detection_id", f"{model_label}_{frame_id}_{index:04d}")
                    ),
                    "bbox_xyxy": box,
                    "confidence": round(float(raw["confidence"]), 8),
                    "class_id": int(raw.get("class_id", 0)),
                }
            )
        detections.sort(key=lambda item: item["confidence"], reverse=True)
        output_frames.append(
            {
                "frame_id": frame_id,
                "frame_index": int(frame["frame_index"]),
                "detections": detections,
            }
        )
    return {
        "schema_version": V2_2_SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "created_at_utc": utc_now_iso(),
        "model_label": str(model_label),
        "model_info": deepcopy(dict(model_info)),
        "base_confidence": float(base_confidence),
        "imgsz": int(imgsz),
        "frames": output_frames,
    }


def _prediction_frame_map(document: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for frame in document.get("frames", []):
        if not isinstance(frame, Mapping):
            continue
        frame_id = str(frame.get("frame_id", ""))
        if not frame_id:
            continue
        detections = frame.get("detections", [])
        if isinstance(detections, list):
            result[frame_id] = [dict(item) for item in detections if isinstance(item, Mapping)]
    return result


def merge_prediction_union(
    *,
    dataset_id: str,
    frames: Sequence[Mapping[str, Any]],
    prediction_documents: Sequence[Mapping[str, Any]],
    merge_iou_threshold: float = 0.50,
    evaluation_zone: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a C/D review union using cross-model one-to-one IoU matching.

    Each raw detection is used exactly once. A candidate can contain at most one
    source from each model. Unmatched detections remain independent candidates.
    This fixes the V2.2 clustering behaviour that could absorb multiple same-model
    detections—and occasionally different adjacent people—into one candidate.
    """
    if not (0.0 <= merge_iou_threshold <= 1.0):
        raise ValueError("merge_iou_threshold must be in [0, 1].")
    if len(prediction_documents) != 2:
        raise ValueError(
            "V2.2.2 candidate union expects exactly two prediction documents (C and D)."
        )

    normalized_zone = normalize_evaluation_zone(evaluation_zone)
    documents: list[tuple[str, dict[str, list[dict[str, Any]]]]] = []
    seen_labels: set[str] = set()
    for document in prediction_documents:
        label = str(document.get("model_label", "model"))
        if label in seen_labels:
            raise ValueError(f"Duplicate model_label in candidate union: {label}")
        seen_labels.add(label)
        documents.append((label, _prediction_frame_map(document)))

    left_label, left_map = documents[0]
    right_label, right_map = documents[1]
    union_frames: list[dict[str, Any]] = []

    def _item(model_label: str, detection: Mapping[str, Any], width: int, height: int) -> dict[str, Any]:
        return {
            "model_label": model_label,
            "detection_id": str(detection.get("detection_id", "")),
            "bbox_xyxy": normalize_xyxy(
                detection["bbox_xyxy"], width=width, height=height
            ),
            "confidence": round(float(detection["confidence"]), 8),
        }

    def _candidate_from_sources(
        sources: list[dict[str, Any]],
        *,
        match_iou: float | None,
    ) -> dict[str, Any]:
        representative = max(
            sources,
            key=lambda source: (
                float(source["confidence"]),
                str(source["model_label"]),
                str(source["detection_id"]),
            ),
        )
        candidate = {
            "bbox_xyxy": list(representative["bbox_xyxy"]),
            "representative_confidence": round(
                float(representative["confidence"]), 8
            ),
            "representative_model_label": str(representative["model_label"]),
            "model_labels": sorted(str(source["model_label"]) for source in sources),
            "source_count": len(sources),
            "sources": sorted(
                sources,
                key=lambda source: (
                    str(source["model_label"]),
                    str(source["detection_id"]),
                ),
            ),
            "match_iou": round(float(match_iou), 8)
            if match_iou is not None
            else None,
        }
        candidate.update(
            candidate_zone_membership(
                candidate["bbox_xyxy"],
                candidate["sources"],
                normalized_zone,
            )
        )
        return candidate

    for frame in frames:
        frame_id = str(frame["frame_id"])
        width = int(frame["width"])
        height = int(frame["height"])
        left_items = [
            _item(left_label, detection, width, height)
            for detection in left_map.get(frame_id, [])
        ]
        right_items = [
            _item(right_label, detection, width, height)
            for detection in right_map.get(frame_id, [])
        ]

        possible_pairs: list[tuple[float, float, float, int, int]] = []
        for left_index, left in enumerate(left_items):
            for right_index, right in enumerate(right_items):
                overlap = box_iou(left["bbox_xyxy"], right["bbox_xyxy"])
                if overlap >= merge_iou_threshold:
                    possible_pairs.append(
                        (
                            overlap,
                            max(float(left["confidence"]), float(right["confidence"])),
                            min(float(left["confidence"]), float(right["confidence"])),
                            left_index,
                            right_index,
                        )
                    )
        possible_pairs.sort(
            key=lambda item: (item[0], item[1], item[2], -item[3], -item[4]),
            reverse=True,
        )

        used_left: set[int] = set()
        used_right: set[int] = set()
        raw_candidates: list[dict[str, Any]] = []
        for overlap, _max_conf, _min_conf, left_index, right_index in possible_pairs:
            if left_index in used_left or right_index in used_right:
                continue
            used_left.add(left_index)
            used_right.add(right_index)
            raw_candidates.append(
                _candidate_from_sources(
                    [left_items[left_index], right_items[right_index]],
                    match_iou=overlap,
                )
            )

        for index, source in enumerate(left_items):
            if index not in used_left:
                raw_candidates.append(
                    _candidate_from_sources([source], match_iou=None)
                )
        for index, source in enumerate(right_items):
            if index not in used_right:
                raw_candidates.append(
                    _candidate_from_sources([source], match_iou=None)
                )

        raw_candidates.sort(
            key=lambda candidate: (
                float(candidate["evaluation_anchor"]["y"]),
                float(candidate["evaluation_anchor"]["x"]),
                ",".join(candidate["model_labels"]),
                str(candidate["sources"][0]["detection_id"]),
            )
        )
        candidates: list[dict[str, Any]] = []
        for index, candidate in enumerate(raw_candidates):
            candidates.append(
                {
                    "candidate_id": f"cand_{frame_id}_{index:04d}",
                    **candidate,
                }
            )

        review_count = sum(bool(candidate["requires_review"]) for candidate in candidates)
        boundary_count = sum(
            candidate["evaluation_zone_status"] == "boundary"
            for candidate in candidates
        )
        out_count = sum(
            candidate["evaluation_zone_status"] == "out_of_scope"
            for candidate in candidates
        )
        union_frames.append(
            {
                "frame_id": frame_id,
                "frame_index": int(frame["frame_index"]),
                "candidate_count": len(candidates),
                "review_candidate_count": review_count,
                "out_of_scope_candidate_count": out_count,
                "boundary_candidate_count": boundary_count,
                "matched_pair_count": len(used_left),
                "unmatched_by_model": {
                    left_label: len(left_items) - len(used_left),
                    right_label: len(right_items) - len(used_right),
                },
                "candidates": candidates,
            }
        )

    document = {
        "schema_version": V2_2_SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "created_at_utc": utc_now_iso(),
        "purpose": "Review aid only. Candidate boxes are not ground truth until a human labels them.",
        "matching_algorithm": "cross_model_greedy_iou_one_to_one_v1",
        "merge_iou_threshold": float(merge_iou_threshold),
        "model_labels": [left_label, right_label],
        "evaluation_zone": normalized_zone,
        "frames": union_frames,
    }
    audit = validate_candidate_union(
        document,
        prediction_documents=prediction_documents,
    )
    if not audit["valid"]:
        raise RuntimeError(
            "Candidate-union audit failed: " + "; ".join(audit["errors"][:10])
        )
    document["audit"] = audit
    return document


def validate_candidate_union(
    candidates_document: Mapping[str, Any],
    *,
    prediction_documents: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Audit one-to-one source use and evaluation-scope metadata."""
    errors: list[str] = []
    warnings: list[str] = []
    source_occurrences: dict[tuple[str, str], int] = {}
    candidate_count = 0
    review_count = 0
    out_of_scope_count = 0
    boundary_count = 0
    shared_count = 0
    single_count = 0

    expected_sources: set[tuple[str, str]] | None = None
    if prediction_documents is not None:
        expected_sources = set()
        for document in prediction_documents:
            label = str(document.get("model_label", "model"))
            for frame in document.get("frames", []):
                if not isinstance(frame, Mapping):
                    continue
                frame_id = str(frame.get("frame_id", ""))
                for detection in frame.get("detections", []):
                    if not isinstance(detection, Mapping):
                        continue
                    detection_id = str(detection.get("detection_id", ""))
                    expected_sources.add((frame_id, f"{label}:{detection_id}"))

    for frame in candidates_document.get("frames", []):
        if not isinstance(frame, Mapping):
            errors.append("Candidate frame is not an object.")
            continue
        frame_id = str(frame.get("frame_id", ""))
        candidates = frame.get("candidates", [])
        if int(frame.get("candidate_count", len(candidates))) != len(candidates):
            errors.append(f"{frame_id}: candidate_count does not match list length.")
        frame_review = 0
        frame_out = 0
        frame_boundary = 0
        for candidate in candidates:
            candidate_count += 1
            candidate_id = str(candidate.get("candidate_id", ""))
            sources = candidate.get("sources", [])
            if not isinstance(sources, list) or not (1 <= len(sources) <= 2):
                errors.append(
                    f"{frame_id}/{candidate_id}: source count must be one or two."
                )
                continue
            model_labels = [str(source.get("model_label", "")) for source in sources]
            if len(set(model_labels)) != len(model_labels):
                errors.append(
                    f"{frame_id}/{candidate_id}: more than one source from the same model."
                )
            declared_labels = sorted(str(value) for value in candidate.get("model_labels", []))
            if declared_labels != sorted(model_labels):
                errors.append(
                    f"{frame_id}/{candidate_id}: model_labels do not match sources."
                )
            if len(sources) == 2:
                shared_count += 1
                overlap = box_iou(
                    sources[0]["bbox_xyxy"],
                    sources[1]["bbox_xyxy"],
                )
                threshold = float(
                    candidates_document.get("merge_iou_threshold", 0.50)
                )
                if overlap + 1e-9 < threshold:
                    errors.append(
                        f"{frame_id}/{candidate_id}: paired source IoU {overlap:.6f} "
                        f"is below {threshold:.6f}."
                    )
            else:
                single_count += 1

            for source in sources:
                source_key = (
                    frame_id,
                    f"{source.get('model_label', '')}:{source.get('detection_id', '')}",
                )
                source_occurrences[source_key] = source_occurrences.get(source_key, 0) + 1

            status = str(candidate.get("evaluation_zone_status", "in_scope"))
            requires_review = bool(candidate.get("requires_review", True))
            if requires_review:
                review_count += 1
                frame_review += 1
            if status == "out_of_scope":
                out_of_scope_count += 1
                frame_out += 1
                if requires_review:
                    errors.append(
                        f"{frame_id}/{candidate_id}: out-of-scope candidate requires review."
                    )
            elif status == "boundary":
                boundary_count += 1
                frame_boundary += 1
                if not requires_review:
                    errors.append(
                        f"{frame_id}/{candidate_id}: boundary candidate must require review."
                    )
            elif status != "in_scope":
                errors.append(
                    f"{frame_id}/{candidate_id}: unknown evaluation-zone status {status!r}."
                )

        if int(frame.get("review_candidate_count", frame_review)) != frame_review:
            errors.append(f"{frame_id}: review_candidate_count mismatch.")
        if int(frame.get("out_of_scope_candidate_count", frame_out)) != frame_out:
            errors.append(f"{frame_id}: out_of_scope_candidate_count mismatch.")
        if int(frame.get("boundary_candidate_count", frame_boundary)) != frame_boundary:
            errors.append(f"{frame_id}: boundary_candidate_count mismatch.")

    duplicate_sources = sorted(
        key for key, count in source_occurrences.items() if count != 1
    )
    if duplicate_sources:
        errors.append(
            f"{len(duplicate_sources)} raw detections are used other than exactly once; "
            f"examples: {duplicate_sources[:5]}"
        )

    observed_sources = set(source_occurrences)
    if expected_sources is not None:
        missing = sorted(expected_sources - observed_sources)
        unexpected = sorted(observed_sources - expected_sources)
        if missing:
            errors.append(
                f"{len(missing)} raw detections are absent from the union; examples: {missing[:5]}"
            )
        if unexpected:
            errors.append(
                f"{len(unexpected)} union sources are absent from predictions; examples: {unexpected[:5]}"
            )

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "matching_algorithm": candidates_document.get("matching_algorithm"),
        "candidate_count": candidate_count,
        "review_candidate_count": review_count,
        "out_of_scope_candidate_count": out_of_scope_count,
        "boundary_candidate_count": boundary_count,
        "shared_candidate_count": shared_count,
        "single_model_candidate_count": single_count,
        "source_detection_count": len(source_occurrences),
        "duplicate_or_missing_source_occurrence_count": len(duplicate_sources),
    }

def create_initial_ground_truth(
    *,
    dataset_id: str,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    frames: list[dict[str, Any]] = []
    for frame in manifest.get("frames", []):
        frames.append(
            {
                "frame_id": str(frame["frame_id"]),
                "frame_index": int(frame["frame_index"]),
                "timestamp_sec": frame.get("timestamp_sec"),
                "image_path": str(frame["image_path"]),
                "width": int(frame.get("width", 0) or 0),
                "height": int(frame.get("height", 0) or 0),
                "sample_type": str(frame.get("sample_type", "regular")),
                "tags": [str(value) for value in frame.get("tags", [])],
                "reason": str(frame.get("reason", "")),
                "notes": str(frame.get("notes", "")),
                "review_status": "not_started",
                "annotations": [],
                "rejected_candidate_ids": [],
                "updated_at_utc": utc_now_iso(),
            }
        )
    evaluation_zone = normalize_evaluation_zone(manifest.get("evaluation_zone"))
    return {
        "schema_version": V2_2_SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "created_at_utc": utc_now_iso(),
        "updated_at_utc": utc_now_iso(),
        "evaluation_zone": evaluation_zone,
        "annotation_policy": {
            "person": "Every visible real person whose configured anchor lies inside the quantitative evaluation zone.",
            "hard_negative": "Person-like content inside the evaluation zone that must not be counted, such as advertisements, photos, reflections, screens, or mannequins.",
            "ignore": "Ambiguous in-zone region excluded from scoring; use sparingly and record a note.",
            "out_of_scope": "Candidates outside the dataset-specific evaluation zone are qualitative review aids only and do not block completion.",
            "box_format": "xyxy source-image pixels",
            "evaluation_anchor": (
                evaluation_zone.get("anchor", "bottom_center")
                if evaluation_zone
                else "bottom_center"
            ),
        },
        "frames": frames,
    }

def annotation_frame_map(document: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    for frame in document.get("frames", []):
        if isinstance(frame, Mapping) and frame.get("frame_id"):
            mapping[str(frame["frame_id"])] = dict(frame)
    return mapping


def candidate_frame_map(document: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    for frame in document.get("frames", []):
        if isinstance(frame, Mapping) and frame.get("frame_id"):
            mapping[str(frame["frame_id"])] = dict(frame)
    return mapping


def new_annotation_id(frame_id: str) -> str:
    return f"ann_{frame_id}_{uuid.uuid4().hex[:10]}"


def candidate_resolution(
    frame_annotations: Mapping[str, Any],
    frame_candidates: Mapping[str, Any] | None,
) -> dict[str, Any]:
    candidates = [] if frame_candidates is None else frame_candidates.get("candidates", [])
    all_ids = {
        str(candidate.get("candidate_id"))
        for candidate in candidates
        if isinstance(candidate, Mapping) and candidate.get("candidate_id")
    }
    review_ids = {
        str(candidate.get("candidate_id"))
        for candidate in candidates
        if isinstance(candidate, Mapping)
        and candidate.get("candidate_id")
        and bool(candidate.get("requires_review", True))
    }
    out_of_scope_ids = all_ids - review_ids
    boundary_ids = {
        str(candidate.get("candidate_id"))
        for candidate in candidates
        if isinstance(candidate, Mapping)
        and candidate.get("candidate_id")
        and str(candidate.get("evaluation_zone_status", "in_scope")) == "boundary"
    }
    annotated_ids = {
        str(annotation.get("candidate_id"))
        for annotation in frame_annotations.get("annotations", [])
        if isinstance(annotation, Mapping) and annotation.get("candidate_id")
    }
    rejected_ids = {
        str(value) for value in frame_annotations.get("rejected_candidate_ids", [])
    }
    resolved = (annotated_ids | rejected_ids) & review_ids
    pending = review_ids - resolved
    return {
        "candidate_count": len(all_ids),
        "review_candidate_count": len(review_ids),
        "out_of_scope_candidate_count": len(out_of_scope_ids),
        "boundary_candidate_count": len(boundary_ids),
        "annotated_candidate_count": len(annotated_ids & review_ids),
        "rejected_candidate_count": len(rejected_ids & review_ids),
        "resolved_candidate_count": len(resolved),
        "pending_candidate_count": len(pending),
        "pending_candidate_ids": sorted(pending),
        "out_of_scope_candidate_ids": sorted(out_of_scope_ids),
    }

def validate_ground_truth(
    ground_truth: Mapping[str, Any],
    *,
    candidates: Mapping[str, Any] | None = None,
    require_completed: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    candidate_map = candidate_frame_map(candidates or {"frames": []})
    frame_ids: set[str] = set()
    completed = 0
    total_annotations = 0
    out_of_scope_annotations = 0
    evaluation_zone = normalize_evaluation_zone(ground_truth.get("evaluation_zone"))

    for frame_position, frame in enumerate(ground_truth.get("frames", [])):
        if not isinstance(frame, Mapping):
            errors.append(f"Frame at position {frame_position} is not an object.")
            continue
        frame_id = str(frame.get("frame_id", ""))
        if not frame_id:
            errors.append(f"Frame at position {frame_position} has no frame_id.")
            continue
        if frame_id in frame_ids:
            errors.append(f"Duplicate frame_id: {frame_id}")
        frame_ids.add(frame_id)
        status = str(frame.get("review_status", "not_started"))
        if status not in VALID_REVIEW_STATUSES:
            errors.append(f"Invalid review_status for {frame_id}: {status}")
        if status == "completed":
            completed += 1
        elif require_completed:
            errors.append(f"Frame is not completed: {frame_id}")

        annotation_ids: set[str] = set()
        for annotation in frame.get("annotations", []):
            total_annotations += 1
            if not isinstance(annotation, Mapping):
                errors.append(f"Non-object annotation in {frame_id}.")
                continue
            annotation_id = str(annotation.get("annotation_id", ""))
            if not annotation_id:
                errors.append(f"Annotation without ID in {frame_id}.")
            elif annotation_id in annotation_ids:
                errors.append(f"Duplicate annotation ID in {frame_id}: {annotation_id}")
            annotation_ids.add(annotation_id)
            label = str(annotation.get("label", ""))
            if label not in VALID_LABELS:
                errors.append(
                    f"Invalid annotation label in {frame_id}/{annotation_id}: {label}"
                )
            try:
                normalized = normalize_xyxy(annotation["bbox_xyxy"])
                if box_area(normalized) < 4.0:
                    warnings.append(
                        f"Very small annotation in {frame_id}/{annotation_id}."
                    )
                if not box_in_evaluation_zone(normalized, evaluation_zone):
                    out_of_scope_annotations += 1
                    message = (
                        f"Annotation lies outside the quantitative evaluation zone: "
                        f"{frame_id}/{annotation_id} ({label})."
                    )
                    if label in {"person", "hard_negative"}:
                        errors.append(message)
                    else:
                        warnings.append(message)
            except Exception as exc:
                errors.append(
                    f"Invalid bbox in {frame_id}/{annotation_id}: {exc}"
                )

        resolution = candidate_resolution(frame, candidate_map.get(frame_id))
        candidate_frame = candidate_map.get(frame_id)
        if candidate_frame is not None:
            valid_candidate_ids = {
                str(candidate.get("candidate_id"))
                for candidate in candidate_frame.get("candidates", [])
                if isinstance(candidate, Mapping) and candidate.get("candidate_id")
            }
            referenced_candidate_ids = {
                str(annotation.get("candidate_id"))
                for annotation in frame.get("annotations", [])
                if isinstance(annotation, Mapping) and annotation.get("candidate_id")
            }
            referenced_candidate_ids.update(
                str(value) for value in frame.get("rejected_candidate_ids", [])
            )
            unknown_ids = sorted(referenced_candidate_ids - valid_candidate_ids)
            if unknown_ids:
                warnings.append(
                    f"Frame {frame_id} references candidate IDs absent from the current union: {unknown_ids[:5]}"
                )
        if status == "completed" and resolution["pending_candidate_count"] > 0:
            errors.append(
                f"Completed frame {frame_id} still has "
                f"{resolution['pending_candidate_count']} unresolved in-zone candidates."
            )

    frame_count = len(frame_ids)
    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "frame_count": frame_count,
        "completed_frames": completed,
        "completion_percent": round(completed / frame_count * 100.0, 3)
        if frame_count
        else 0.0,
        "annotation_count": total_annotations,
        "out_of_scope_annotation_count": out_of_scope_annotations,
        "evaluation_zone": evaluation_zone,
    }

def _stringify_tags(values: Iterable[Any]) -> str:
    return "|".join(str(value) for value in values)


def export_ground_truth(
    *,
    dataset_directory: str | Path,
    ground_truth: Mapping[str, Any],
    candidates: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    dataset_dir = Path(dataset_directory)
    annotation_dir = dataset_dir / "annotations"
    annotation_dir.mkdir(parents=True, exist_ok=True)
    candidate_map = candidate_frame_map(candidates or {"frames": []})
    evaluation_zone = normalize_evaluation_zone(ground_truth.get("evaluation_zone"))
    anchor_mode = (
        str(evaluation_zone.get("anchor", "bottom_center"))
        if evaluation_zone
        else "bottom_center"
    )

    counts_path = annotation_dir / "ground_truth_counts.csv"
    boxes_path = annotation_dir / "ground_truth_boxes.csv"
    coco_path = annotation_dir / "ground_truth_coco.json"
    quality_path = annotation_dir / "annotation_quality.json"

    count_fields = [
        "frame_id",
        "frame_index",
        "timestamp_sec",
        "review_status",
        "person_count",
        "hard_negative_count",
        "ignore_count",
        "candidate_count",
        "review_candidate_count",
        "out_of_scope_candidate_count",
        "boundary_candidate_count",
        "resolved_candidate_count",
        "pending_candidate_count",
        "sample_type",
        "tags",
        "reason",
        "notes",
        "evaluation_zone_id",
    ]
    box_fields = [
        "annotation_id",
        "frame_id",
        "frame_index",
        "timestamp_sec",
        "label",
        "x1",
        "y1",
        "x2",
        "y2",
        "width",
        "height",
        "area",
        "anchor_mode",
        "anchor_x",
        "anchor_y",
        "evaluation_in_scope",
        "source",
        "candidate_id",
        "model_sources",
        "notes",
    ]

    count_rows: list[dict[str, Any]] = []
    box_rows: list[dict[str, Any]] = []
    coco_images: list[dict[str, Any]] = []
    coco_annotations: list[dict[str, Any]] = []
    annotation_numeric_id = 1
    status_counts = {status: 0 for status in VALID_REVIEW_STATUSES}
    label_counts = {label: 0 for label in VALID_LABELS}
    total_candidates = 0
    total_review_candidates = 0
    total_out_of_scope_candidates = 0
    total_boundary_candidates = 0
    total_pending = 0
    exported_out_of_scope_annotations = 0

    for image_numeric_id, frame in enumerate(ground_truth.get("frames", []), start=1):
        frame_id = str(frame["frame_id"])
        annotations = [
            dict(annotation)
            for annotation in frame.get("annotations", [])
            if isinstance(annotation, Mapping)
        ]
        in_scope_annotations = [
            annotation
            for annotation in annotations
            if box_in_evaluation_zone(annotation["bbox_xyxy"], evaluation_zone)
        ]
        label_count = {
            label: sum(
                str(annotation.get("label")) == label
                for annotation in in_scope_annotations
            )
            for label in VALID_LABELS
        }
        for label, value in label_count.items():
            label_counts[label] += value
        status = str(frame.get("review_status", "not_started"))
        if status in status_counts:
            status_counts[status] += 1
        resolution = candidate_resolution(frame, candidate_map.get(frame_id))
        total_candidates += resolution["candidate_count"]
        total_review_candidates += resolution["review_candidate_count"]
        total_out_of_scope_candidates += resolution["out_of_scope_candidate_count"]
        total_boundary_candidates += resolution["boundary_candidate_count"]
        total_pending += resolution["pending_candidate_count"]

        count_rows.append(
            {
                "frame_id": frame_id,
                "frame_index": int(frame["frame_index"]),
                "timestamp_sec": frame.get("timestamp_sec", ""),
                "review_status": status,
                "person_count": label_count["person"],
                "hard_negative_count": label_count["hard_negative"],
                "ignore_count": label_count["ignore"],
                "candidate_count": resolution["candidate_count"],
                "review_candidate_count": resolution["review_candidate_count"],
                "out_of_scope_candidate_count": resolution[
                    "out_of_scope_candidate_count"
                ],
                "boundary_candidate_count": resolution["boundary_candidate_count"],
                "resolved_candidate_count": resolution["resolved_candidate_count"],
                "pending_candidate_count": resolution["pending_candidate_count"],
                "sample_type": frame.get("sample_type", ""),
                "tags": _stringify_tags(frame.get("tags", [])),
                "reason": frame.get("reason", ""),
                "notes": frame.get("notes", ""),
                "evaluation_zone_id": (
                    evaluation_zone.get("zone_id", "") if evaluation_zone else ""
                ),
            }
        )

        image_width = int(frame.get("width", 0) or 0)
        image_height = int(frame.get("height", 0) or 0)
        if image_width < 1 or image_height < 1:
            image_path = dataset_dir / str(frame["image_path"])
            image = read_image(image_path)
            image_height, image_width = (0, 0) if image is None else image.shape[:2]
        coco_images.append(
            {
                "id": image_numeric_id,
                "file_name": str(frame["image_path"]),
                "width": int(image_width),
                "height": int(image_height),
                "frame_id": frame_id,
                "frame_index": int(frame["frame_index"]),
                "timestamp_sec": frame.get("timestamp_sec"),
                "review_status": status,
                "sample_type": frame.get("sample_type", ""),
                "tags": list(frame.get("tags", [])),
                "evaluation_zone_id": (
                    evaluation_zone.get("zone_id") if evaluation_zone else None
                ),
            }
        )

        for annotation in annotations:
            x1, y1, x2, y2 = normalize_xyxy(annotation["bbox_xyxy"])
            label = str(annotation["label"])
            model_sources = annotation.get("model_sources", [])
            anchor_x, anchor_y = box_anchor([x1, y1, x2, y2], anchor_mode)
            in_scope = box_in_evaluation_zone([x1, y1, x2, y2], evaluation_zone)
            if not in_scope:
                exported_out_of_scope_annotations += 1
            box_rows.append(
                {
                    "annotation_id": annotation["annotation_id"],
                    "frame_id": frame_id,
                    "frame_index": int(frame["frame_index"]),
                    "timestamp_sec": frame.get("timestamp_sec", ""),
                    "label": label,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "width": round(x2 - x1, 3),
                    "height": round(y2 - y1, 3),
                    "area": round(box_area([x1, y1, x2, y2]), 3),
                    "anchor_mode": anchor_mode,
                    "anchor_x": round(anchor_x, 3),
                    "anchor_y": round(anchor_y, 3),
                    "evaluation_in_scope": in_scope,
                    "source": annotation.get("source", "manual"),
                    "candidate_id": annotation.get("candidate_id", ""),
                    "model_sources": _stringify_tags(model_sources),
                    "notes": annotation.get("notes", ""),
                }
            )
            if not in_scope:
                continue
            coco_annotations.append(
                {
                    "id": annotation_numeric_id,
                    "image_id": image_numeric_id,
                    "category_id": CATEGORY_IDS[label],
                    "bbox": box_xyxy_to_xywh([x1, y1, x2, y2]),
                    "area": round(box_area([x1, y1, x2, y2]), 3),
                    "iscrowd": 0,
                    "attributes": {
                        "annotation_id": annotation["annotation_id"],
                        "source": annotation.get("source", "manual"),
                        "candidate_id": annotation.get("candidate_id"),
                        "model_sources": list(model_sources),
                        "notes": annotation.get("notes", ""),
                        "anchor_mode": anchor_mode,
                        "anchor_x": round(anchor_x, 3),
                        "anchor_y": round(anchor_y, 3),
                        "evaluation_in_scope": True,
                    },
                }
            )
            annotation_numeric_id += 1

    with counts_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=count_fields)
        writer.writeheader()
        writer.writerows(count_rows)
    with boxes_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=box_fields)
        writer.writeheader()
        writer.writerows(box_rows)

    coco_document = {
        "info": {
            "description": "V2.2.2 human-verified people-counting ground truth",
            "version": V2_2_SCHEMA_VERSION,
            "created_at_utc": utc_now_iso(),
            "dataset_id": ground_truth.get("dataset_id"),
            "evaluation_zone": evaluation_zone,
        },
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": [
            {"id": CATEGORY_IDS["person"], "name": "person", "supercategory": "person"},
            {
                "id": CATEGORY_IDS["hard_negative"],
                "name": "hard_negative",
                "supercategory": "non_person",
            },
            {"id": CATEGORY_IDS["ignore"], "name": "ignore", "supercategory": "ignore"},
        ],
    }
    write_json(coco_path, coco_document)

    validation = validate_ground_truth(
        ground_truth,
        candidates=candidates,
        require_completed=False,
    )
    frame_count = len(ground_truth.get("frames", []))
    quality = {
        "schema_version": V2_2_SCHEMA_VERSION,
        "dataset_id": ground_truth.get("dataset_id"),
        "generated_at_utc": utc_now_iso(),
        "frame_count": frame_count,
        "evaluation_zone": evaluation_zone,
        "review_status_counts": status_counts,
        "completion_percent": round(
            status_counts["completed"] / frame_count * 100.0, 3
        )
        if frame_count
        else 0.0,
        "annotation_label_counts": label_counts,
        "candidate_count": total_candidates,
        "review_candidate_count": total_review_candidates,
        "out_of_scope_candidate_count": total_out_of_scope_candidates,
        "boundary_candidate_count": total_boundary_candidates,
        "pending_candidate_count": total_pending,
        "candidate_resolution_percent": round(
            (total_review_candidates - total_pending)
            / total_review_candidates
            * 100.0,
            3,
        )
        if total_review_candidates
        else 100.0,
        "exported_out_of_scope_annotation_count": exported_out_of_scope_annotations,
        "validation": validation,
    }
    write_json(quality_path, quality)

    return {
        "counts_csv": str(counts_path),
        "boxes_csv": str(boxes_path),
        "coco_json": str(coco_path),
        "quality_json": str(quality_path),
    }

def save_ground_truth(
    *,
    dataset_directory: str | Path,
    ground_truth: dict[str, Any],
    candidates: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    dataset_dir = Path(dataset_directory)
    ground_truth["updated_at_utc"] = utc_now_iso()
    annotation_path = dataset_dir / "annotations" / GROUND_TRUTH_FILENAME
    write_json(annotation_path, ground_truth)
    exports = export_ground_truth(
        dataset_directory=dataset_dir,
        ground_truth=ground_truth,
        candidates=candidates,
    )
    exports["ground_truth_json"] = str(annotation_path)
    return exports
