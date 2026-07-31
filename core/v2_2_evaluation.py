"""Ground-truth matching and count/detection metrics for the V2.2 workflow."""

from __future__ import annotations

import csv
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np

from .evaluation_zone import (
    box_in_evaluation_zone,
    evaluation_zone_label,
    horizontal_boundary_y,
    normalize_evaluation_zone,
)
from .runtime_info import utc_now_iso, write_json
from .unicode_image_io import read_image, write_image
from .v2_2_dataset import (
    box_center,
    box_iou,
    candidate_frame_map,
    normalize_xyxy,
    point_in_box,
    read_json,
    validate_ground_truth,
)


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _round(value: float | int, digits: int = 6) -> float:
    return round(float(value), digits)


def greedy_iou_match(
    predictions: Sequence[Sequence[float | int]],
    ground_truth: Sequence[Sequence[float | int]],
    *,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """One-to-one greedy matching from the highest IoU pair downward."""
    if not (0.0 <= iou_threshold <= 1.0):
        raise ValueError("iou_threshold must be in [0, 1].")
    pairs: list[tuple[float, int, int]] = []
    for prediction_index, prediction in enumerate(predictions):
        for truth_index, truth in enumerate(ground_truth):
            overlap = box_iou(prediction, truth)
            if overlap >= iou_threshold:
                pairs.append((overlap, prediction_index, truth_index))
    pairs.sort(reverse=True, key=lambda item: item[0])

    used_predictions: set[int] = set()
    used_truth: set[int] = set()
    matches: list[dict[str, Any]] = []
    for overlap, prediction_index, truth_index in pairs:
        if prediction_index in used_predictions or truth_index in used_truth:
            continue
        used_predictions.add(prediction_index)
        used_truth.add(truth_index)
        matches.append(
            {
                "prediction_index": prediction_index,
                "ground_truth_index": truth_index,
                "iou": _round(overlap),
            }
        )
    return {
        "matches": matches,
        "matched_prediction_indices": sorted(used_predictions),
        "matched_ground_truth_indices": sorted(used_truth),
        "unmatched_prediction_indices": sorted(
            set(range(len(predictions))) - used_predictions
        ),
        "unmatched_ground_truth_indices": sorted(
            set(range(len(ground_truth))) - used_truth
        ),
    }


def _prediction_is_ignored(
    box: Sequence[float | int],
    ignore_boxes: Sequence[Sequence[float | int]],
    *,
    iou_threshold: float,
) -> bool:
    center = box_center(box)
    return any(
        point_in_box(center, ignore_box) or box_iou(box, ignore_box) >= iou_threshold
        for ignore_box in ignore_boxes
    )


def _prediction_hits_hard_negative(
    box: Sequence[float | int],
    hard_negative_boxes: Sequence[Sequence[float | int]],
    *,
    iou_threshold: float,
) -> bool:
    center = box_center(box)
    return any(
        point_in_box(center, hard_box) or box_iou(box, hard_box) >= iou_threshold
        for hard_box in hard_negative_boxes
    )


def evaluate_frame(
    *,
    predictions: Sequence[Mapping[str, Any]],
    annotations: Sequence[Mapping[str, Any]],
    confidence_threshold: float,
    iou_threshold: float = 0.50,
    ignore_iou_threshold: float = 0.50,
    hard_negative_iou_threshold: float = 0.30,
    evaluation_zone: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one frame inside the configured dataset-specific zone."""
    normalized_zone = normalize_evaluation_zone(evaluation_zone)
    in_scope_annotations: list[dict[str, Any]] = []
    out_of_scope_annotations: list[dict[str, Any]] = []
    for annotation in annotations:
        normalized = dict(annotation)
        normalized["bbox_xyxy"] = normalize_xyxy(annotation["bbox_xyxy"])
        if box_in_evaluation_zone(normalized["bbox_xyxy"], normalized_zone):
            in_scope_annotations.append(normalized)
        else:
            out_of_scope_annotations.append(normalized)

    gt_person = [
        annotation["bbox_xyxy"]
        for annotation in in_scope_annotations
        if str(annotation.get("label")) == "person"
    ]
    hard_negative = [
        annotation["bbox_xyxy"]
        for annotation in in_scope_annotations
        if str(annotation.get("label")) == "hard_negative"
    ]
    ignore = [
        annotation["bbox_xyxy"]
        for annotation in in_scope_annotations
        if str(annotation.get("label")) == "ignore"
    ]

    thresholded: list[dict[str, Any]] = []
    ignored_predictions: list[dict[str, Any]] = []
    out_of_scope_predictions: list[dict[str, Any]] = []
    for prediction in predictions:
        confidence = float(prediction.get("confidence", 0.0))
        if confidence < confidence_threshold:
            continue
        normalized = dict(prediction)
        normalized["bbox_xyxy"] = normalize_xyxy(prediction["bbox_xyxy"])
        normalized["confidence"] = confidence
        if not box_in_evaluation_zone(normalized["bbox_xyxy"], normalized_zone):
            out_of_scope_predictions.append(normalized)
            continue
        if _prediction_is_ignored(
            normalized["bbox_xyxy"],
            ignore,
            iou_threshold=ignore_iou_threshold,
        ):
            ignored_predictions.append(normalized)
        else:
            thresholded.append(normalized)

    prediction_boxes = [prediction["bbox_xyxy"] for prediction in thresholded]
    match = greedy_iou_match(
        prediction_boxes,
        gt_person,
        iou_threshold=iou_threshold,
    )
    unmatched_prediction_indices = match["unmatched_prediction_indices"]
    hard_negative_prediction_indices = [
        index
        for index in unmatched_prediction_indices
        if _prediction_hits_hard_negative(
            prediction_boxes[index],
            hard_negative,
            iou_threshold=hard_negative_iou_threshold,
        )
    ]

    true_positive = len(match["matches"])
    false_positive = len(unmatched_prediction_indices)
    false_negative = len(match["unmatched_ground_truth_indices"])
    predicted_count = len(thresholded)
    ground_truth_count = len(gt_person)
    count_error = predicted_count - ground_truth_count
    matched_ious = [float(item["iou"]) for item in match["matches"]]

    return {
        "ground_truth_count": ground_truth_count,
        "predicted_count": predicted_count,
        "count_error": count_error,
        "absolute_count_error": abs(count_error),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": _round(_safe_div(true_positive, true_positive + false_positive)),
        "recall": _round(_safe_div(true_positive, true_positive + false_negative)),
        "f1": _round(
            _safe_div(
                2 * true_positive,
                2 * true_positive + false_positive + false_negative,
            )
        ),
        "matched_iou_mean": _round(mean(matched_ious)) if matched_ious else 0.0,
        "hard_negative_hit_count": len(hard_negative_prediction_indices),
        "ignored_prediction_count": len(ignored_predictions),
        "out_of_scope_prediction_count": len(out_of_scope_predictions),
        "out_of_scope_annotation_count": len(out_of_scope_annotations),
        "ground_truth_hard_negative_count": len(hard_negative),
        "ground_truth_ignore_count": len(ignore),
        "match_details": {
            **match,
            "hard_negative_prediction_indices": hard_negative_prediction_indices,
            "ignored_predictions": ignored_predictions,
            "out_of_scope_predictions": out_of_scope_predictions,
            "out_of_scope_annotations": out_of_scope_annotations,
            "scored_predictions": thresholded,
            "ground_truth_person_boxes": gt_person,
            "hard_negative_boxes": hard_negative,
            "ignore_boxes": ignore,
            "evaluation_zone": normalized_zone,
        },
    }

def _prediction_map(document: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    mapping: dict[str, list[dict[str, Any]]] = {}
    for frame in document.get("frames", []):
        if not isinstance(frame, Mapping) or not frame.get("frame_id"):
            continue
        detections = frame.get("detections", [])
        mapping[str(frame["frame_id"])] = [
            dict(detection)
            for detection in detections
            if isinstance(detection, Mapping)
        ]
    return mapping


def aggregate_metrics(frame_results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not frame_results:
        return {
            "frame_count": 0,
            "count": {},
            "detection": {},
        }
    errors = [float(row["count_error"]) for row in frame_results]
    absolute_errors = [abs(value) for value in errors]
    squared_errors = [value * value for value in errors]
    gt_counts = [int(row["ground_truth_count"]) for row in frame_results]
    total_tp = sum(int(row["true_positive"]) for row in frame_results)
    total_fp = sum(int(row["false_positive"]) for row in frame_results)
    total_fn = sum(int(row["false_negative"]) for row in frame_results)
    matched_iou_values: list[float] = []
    for row in frame_results:
        for match in row.get("match_details", {}).get("matches", []):
            matched_iou_values.append(float(match["iou"]))

    precision = _safe_div(total_tp, total_tp + total_fp)
    recall = _safe_div(total_tp, total_tp + total_fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    return {
        "frame_count": len(frame_results),
        "count": {
            "ground_truth_total": sum(gt_counts),
            "predicted_total": sum(int(row["predicted_count"]) for row in frame_results),
            "mae": _round(mean(absolute_errors)),
            "rmse": _round(math.sqrt(mean(squared_errors))),
            "signed_bias": _round(mean(errors)),
            "wape_percent": _round(
                _safe_div(sum(absolute_errors), sum(gt_counts)) * 100.0
            ),
            "max_absolute_error": _round(max(absolute_errors)),
            "within_1_count": sum(value <= 1.0 for value in absolute_errors),
            "within_1_percent": _round(
                sum(value <= 1.0 for value in absolute_errors)
                / len(absolute_errors)
                * 100.0
            ),
            "within_2_count": sum(value <= 2.0 for value in absolute_errors),
            "within_2_percent": _round(
                sum(value <= 2.0 for value in absolute_errors)
                / len(absolute_errors)
                * 100.0
            ),
        },
        "detection": {
            "true_positive": total_tp,
            "false_positive": total_fp,
            "false_negative": total_fn,
            "precision": _round(precision),
            "recall": _round(recall),
            "f1": _round(f1),
            "matched_iou_mean": _round(mean(matched_iou_values))
            if matched_iou_values
            else 0.0,
            "hard_negative_hit_count": sum(
                int(row["hard_negative_hit_count"]) for row in frame_results
            ),
            "ignored_prediction_count": sum(
                int(row["ignored_prediction_count"]) for row in frame_results
            ),
            "out_of_scope_prediction_count": sum(
                int(row.get("out_of_scope_prediction_count", 0))
                for row in frame_results
            ),
            "out_of_scope_annotation_count": sum(
                int(row.get("out_of_scope_annotation_count", 0))
                for row in frame_results
            ),
        },
    }


def evaluate_configuration(
    *,
    ground_truth: Mapping[str, Any],
    prediction_document: Mapping[str, Any],
    confidence_threshold: float,
    iou_threshold: float = 0.50,
    ignore_iou_threshold: float = 0.50,
    hard_negative_iou_threshold: float = 0.30,
) -> dict[str, Any]:
    prediction_map = _prediction_map(prediction_document)
    evaluation_zone = normalize_evaluation_zone(ground_truth.get("evaluation_zone"))
    frame_rows: list[dict[str, Any]] = []
    details: dict[str, dict[str, Any]] = {}
    for frame in ground_truth.get("frames", []):
        frame_id = str(frame["frame_id"])
        result = evaluate_frame(
            predictions=prediction_map.get(frame_id, []),
            annotations=frame.get("annotations", []),
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            ignore_iou_threshold=ignore_iou_threshold,
            hard_negative_iou_threshold=hard_negative_iou_threshold,
            evaluation_zone=evaluation_zone,
        )
        row = {
            "frame_id": frame_id,
            "frame_index": int(frame["frame_index"]),
            "timestamp_sec": frame.get("timestamp_sec", ""),
            "sample_type": frame.get("sample_type", ""),
            "tags": "|".join(str(value) for value in frame.get("tags", [])),
            "review_status": frame.get("review_status", ""),
            **{key: value for key, value in result.items() if key != "match_details"},
        }
        frame_rows.append(row)
        details[frame_id] = result["match_details"]

    aggregate = aggregate_metrics(
        [
            {**row, "match_details": details[row["frame_id"]]}
            for row in frame_rows
        ]
    )
    return {
        "model_label": str(prediction_document.get("model_label", "model")),
        "model_info": prediction_document.get("model_info", {}),
        "base_confidence": prediction_document.get("base_confidence"),
        "confidence_threshold": float(confidence_threshold),
        "iou_threshold": float(iou_threshold),
        "ignore_iou_threshold": float(ignore_iou_threshold),
        "hard_negative_iou_threshold": float(hard_negative_iou_threshold),
        "evaluation_zone": evaluation_zone,
        "aggregate": aggregate,
        "per_frame": frame_rows,
        "details": details,
    }

def _summary_row(result: Mapping[str, Any]) -> dict[str, Any]:
    count = result["aggregate"]["count"]
    detection = result["aggregate"]["detection"]
    model_info = result.get("model_info", {})
    return {
        "model_label": result.get("model_label"),
        "model_name": model_info.get("model_argument")
        or model_info.get("resolved_model_reference")
        or model_info.get("model_name"),
        "imgsz": model_info.get("inference_image_size")
        or result.get("imgsz"),
        "confidence_threshold": result.get("confidence_threshold"),
        "frame_count": result["aggregate"].get("frame_count"),
        "ground_truth_total": count.get("ground_truth_total"),
        "predicted_total": count.get("predicted_total"),
        "mae": count.get("mae"),
        "rmse": count.get("rmse"),
        "signed_bias": count.get("signed_bias"),
        "wape_percent": count.get("wape_percent"),
        "max_absolute_error": count.get("max_absolute_error"),
        "within_1_percent": count.get("within_1_percent"),
        "within_2_percent": count.get("within_2_percent"),
        "true_positive": detection.get("true_positive"),
        "false_positive": detection.get("false_positive"),
        "false_negative": detection.get("false_negative"),
        "precision": detection.get("precision"),
        "recall": detection.get("recall"),
        "f1": detection.get("f1"),
        "matched_iou_mean": detection.get("matched_iou_mean"),
        "hard_negative_hit_count": detection.get("hard_negative_hit_count"),
        "ignored_prediction_count": detection.get("ignored_prediction_count"),
        "out_of_scope_prediction_count": detection.get(
            "out_of_scope_prediction_count"
        ),
        "out_of_scope_annotation_count": detection.get(
            "out_of_scope_annotation_count"
        ),
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _sanitize_label(value: Any) -> str:
    return "".join(character if character.isalnum() else "_" for character in str(value)).strip("_")


def _draw_overlay(
    *,
    image: np.ndarray,
    frame_result: Mapping[str, Any],
    title: str,
) -> np.ndarray:
    output = image.copy()
    details = frame_result["match_details"]
    zone = normalize_evaluation_zone(details.get("evaluation_zone"))

    boundary_y = horizontal_boundary_y(zone)
    if boundary_y is not None:
        line_y = int(round(boundary_y))
        if line_y > 0:
            top = min(line_y, output.shape[0])
            output[:top] = (
                output[:top].astype(np.float32) * 0.52
            ).astype(np.uint8)
        if 0 <= line_y < output.shape[0]:
            cv2.line(
                output,
                (0, line_y),
                (output.shape[1] - 1, line_y),
                (0, 140, 255),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                output,
                "ABOVE LINE: QUALITATIVE ONLY",
                (15, max(25, line_y - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.64,
                (0, 140, 255),
                2,
                cv2.LINE_AA,
            )

    for prediction in details.get("out_of_scope_predictions", []):
        x1, y1, x2, y2 = (
            int(round(value)) for value in prediction["bbox_xyxy"]
        )
        cv2.rectangle(output, (x1, y1), (x2, y2), (125, 125, 125), 1)
    predictions = details["scored_predictions"]
    matched_predictions = set(details["matched_prediction_indices"])
    hard_indices = set(details["hard_negative_prediction_indices"])

    for box in details["ignore_boxes"]:
        x1, y1, x2, y2 = (int(round(value)) for value in box)
        cv2.rectangle(output, (x1, y1), (x2, y2), (255, 255, 0), 2)
        cv2.putText(output, "GT IGNORE", (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)
    for box in details["hard_negative_boxes"]:
        x1, y1, x2, y2 = (int(round(value)) for value in box)
        cv2.rectangle(output, (x1, y1), (x2, y2), (255, 0, 255), 2)
        cv2.putText(output, "GT HARD NEG", (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2, cv2.LINE_AA)
    matched_gt = set(details["matched_ground_truth_indices"])
    for index, box in enumerate(details["ground_truth_person_boxes"]):
        x1, y1, x2, y2 = (int(round(value)) for value in box)
        color = (0, 180, 0) if index in matched_gt else (0, 165, 255)
        label = "GT" if index in matched_gt else "FN"
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        cv2.putText(output, label, (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    for index, prediction in enumerate(predictions):
        box = prediction["bbox_xyxy"]
        x1, y1, x2, y2 = (int(round(value)) for value in box)
        if index in matched_predictions:
            color = (255, 120, 0)
            label = "TP"
        elif index in hard_indices:
            color = (255, 0, 255)
            label = "FP-HARD"
        else:
            color = (0, 0, 255)
            label = "FP"
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            output,
            f"{label} {float(prediction.get('confidence', 0.0)):.2f}",
            (x1, min(output.shape[0] - 8, y2 + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            2,
            cv2.LINE_AA,
        )
    cv2.rectangle(output, (8, 8), (min(output.shape[1] - 8, 1250), 78), (0, 0, 0), -1)
    cv2.putText(output, title, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        output,
        evaluation_zone_label(zone),
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (180, 220, 255),
        1,
        cv2.LINE_AA,
    )
    return output

def write_failure_overlays(
    *,
    dataset_directory: str | Path,
    output_directory: str | Path,
    ground_truth: Mapping[str, Any],
    result: Mapping[str, Any],
    maximum_frames: int = 5,
) -> list[Path]:
    dataset_dir = Path(dataset_directory)
    output_dir = Path(output_directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_map = {
        str(frame["frame_id"]): frame for frame in ground_truth.get("frames", [])
    }
    ranked = sorted(
        result.get("per_frame", []),
        key=lambda row: (
            int(row.get("absolute_count_error", 0)),
            int(row.get("false_positive", 0)) + int(row.get("false_negative", 0)),
        ),
        reverse=True,
    )[: max(0, int(maximum_frames))]
    saved: list[Path] = []
    for row in ranked:
        frame_id = str(row["frame_id"])
        frame = frame_map.get(frame_id)
        if frame is None:
            continue
        image = read_image(dataset_dir / str(frame["image_path"]))
        if image is None:
            continue
        frame_result = {
            **row,
            "match_details": result["details"][frame_id],
        }
        title = (
            f"{result['model_label']} conf={result['confidence_threshold']:.2f} | "
            f"frame={row['frame_index']} GT={row['ground_truth_count']} P={row['predicted_count']} "
            f"TP={row['true_positive']} FP={row['false_positive']} FN={row['false_negative']}"
        )
        overlay = _draw_overlay(image=image, frame_result=frame_result, title=title)
        output_path = output_dir / f"{frame_id}.jpg"
        if write_image(output_path, overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 94]):
            saved.append(output_path)
    return saved


def _group_metrics(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    details = result["details"]
    for row in result["per_frame"]:
        enriched = {**row, "match_details": details[row["frame_id"]]}
        sample_type = str(row.get("sample_type", ""))
        if sample_type:
            buckets[("sample_type", sample_type)].append(enriched)
        for tag in str(row.get("tags", "")).split("|"):
            tag = tag.strip()
            if tag:
                buckets[("tag", tag)].append(enriched)
    rows: list[dict[str, Any]] = []
    for (group_type, group_value), frame_rows in sorted(buckets.items()):
        aggregate = aggregate_metrics(frame_rows)
        count = aggregate["count"]
        detection = aggregate["detection"]
        rows.append(
            {
                "model_label": result["model_label"],
                "confidence_threshold": result["confidence_threshold"],
                "group_type": group_type,
                "group_value": group_value,
                "frame_count": aggregate["frame_count"],
                "mae": count.get("mae"),
                "signed_bias": count.get("signed_bias"),
                "precision": detection.get("precision"),
                "recall": detection.get("recall"),
                "f1": detection.get("f1"),
                "false_positive": detection.get("false_positive"),
                "false_negative": detection.get("false_negative"),
                "hard_negative_hit_count": detection.get("hard_negative_hit_count"),
            }
        )
    return rows


def markdown_report(
    *,
    dataset_id: str,
    summary_rows: Sequence[Mapping[str, Any]],
    validation: Mapping[str, Any],
    sample_type_rows: Sequence[Mapping[str, Any]] = (),
    evaluation_zone: Mapping[str, Any] | None = None,
) -> str:
    ranked = sorted(
        summary_rows,
        key=lambda row: (
            float(row.get("mae", math.inf)),
            -float(row.get("f1", 0.0)),
            -float(row.get("recall", 0.0)),
            float(row.get("false_positive", math.inf)),
        ),
    )
    lines = [
        f"# V2.2.2 정량평가 보고서 — {dataset_id}",
        "",
        "> 이 평가는 24개 분산 표본으로 수행하는 Mixkit 전용 모델 사전선정 단계다. 최종 120/40프레임 연구 정답을 대체하지 않는다.",
        "",
        f"- 정답 프레임: {validation.get('completed_frames', 0)}/{validation.get('frame_count', 0)} 완료",
        f"- 정답 유효성: {'통과' if validation.get('valid') else '실패'}",
        f"- 정량평가 구역: `{evaluation_zone_label(evaluation_zone)}`",
        "- 구역 밖 상단 원거리 군중은 정성적 실패사례로만 보존하며 정량 지표에서 제외한다.",
        "",
        "| 순위* | 모델 | conf | MAE | RMSE | Bias | WAPE(%) | Precision | Recall | F1 | FP | FN | Hard-neg hit | 구역밖 예측 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(ranked, start=1):
        lines.append(
            f"| {rank} | {row.get('model_label')} | {float(row.get('confidence_threshold', 0)):.2f} | "
            f"{row.get('mae')} | {row.get('rmse')} | {row.get('signed_bias')} | {row.get('wape_percent')} | "
            f"{row.get('precision')} | {row.get('recall')} | {row.get('f1')} | "
            f"{row.get('false_positive')} | {row.get('false_negative')} | "
            f"{row.get('hard_negative_hit_count')} | {row.get('out_of_scope_prediction_count')} |"
        )

    if sample_type_rows:
        lines.extend(
            [
                "",
                "## 정규 20프레임과 이벤트 4프레임 분리 결과",
                "",
                "| 모델 | conf | 표본구분 | 프레임 | MAE | Bias | Precision | Recall | F1 | FP | FN |",
                "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in sorted(
            sample_type_rows,
            key=lambda value: (
                str(value.get("model_label")),
                float(value.get("confidence_threshold", 0.0)),
                str(value.get("group_value")),
            ),
        ):
            lines.append(
                f"| {row.get('model_label')} | {float(row.get('confidence_threshold', 0)):.2f} | "
                f"{row.get('group_value')} | {row.get('frame_count')} | {row.get('mae')} | "
                f"{row.get('signed_bias')} | {row.get('precision')} | {row.get('recall')} | "
                f"{row.get('f1')} | {row.get('false_positive')} | {row.get('false_negative')} |"
            )

    lines.extend(
        [
            "",
            "* 순위는 `MAE 오름차순 → F1 내림차순 → Recall 내림차순 → FP 오름차순`의 검토 편의용 정렬이다. 자동 최종선정이 아니다.",
            "",
            "## 해석 원칙",
            "",
            "1. MAE가 낮아도 광고·사진 오탐이 많거나 특정 밀도 조건에서 Recall이 낮으면 최종 설정으로 선택하지 않는다.",
            "2. Signed Bias가 음수이면 체계적 과소계수, 양수이면 체계적 과대계수 경향을 뜻한다.",
            "3. 하드 네거티브 적중 수는 광고·사진·반사 등을 사람으로 탐지한 횟수다.",
            "4. 최종 모델·confidence는 실패 오버레이와 정규/이벤트 분리 지표를 함께 육안검토한 뒤 확정한다.",
            "5. `y>=350` 경계는 이 Mixkit 영상에만 적용하며 성수 골목과 교내 검증장소에는 재사용하지 않는다.",
            "",
        ]
    )
    return "\n".join(lines)

def run_evaluation(
    *,
    dataset_directory: str | Path,
    prediction_paths: Sequence[str | Path],
    confidence_thresholds: Sequence[float],
    output_directory: str | Path,
    iou_threshold: float = 0.50,
    ignore_iou_threshold: float = 0.50,
    hard_negative_iou_threshold: float = 0.30,
    failure_frames_per_configuration: int = 5,
    include_review_images_in_bundle: bool = True,
) -> dict[str, Any]:
    dataset_dir = Path(dataset_directory).resolve()
    output_dir = Path(output_directory).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)

    ground_truth = read_json(dataset_dir / "annotations" / "ground_truth.json")
    evaluation_zone = normalize_evaluation_zone(ground_truth.get("evaluation_zone"))
    candidates_path = dataset_dir / "candidates.json"
    candidates = read_json(candidates_path) if candidates_path.is_file() else None
    validation = validate_ground_truth(
        ground_truth,
        candidates=candidates,
        require_completed=True,
    )
    if not validation["valid"]:
        message = "\n".join(validation["errors"][:20])
        raise ValueError(f"Ground truth is not ready for evaluation:\n{message}")

    thresholds = sorted({round(float(value), 6) for value in confidence_thresholds})
    if not thresholds or any(value <= 0.0 or value > 1.0 for value in thresholds):
        raise ValueError("confidence thresholds must be in (0, 1].")

    prediction_documents = [read_json(path) for path in prediction_paths]
    ground_truth_dataset_id = str(ground_truth.get("dataset_id", ""))
    expected_frame_ids = {
        str(frame.get("frame_id")) for frame in ground_truth.get("frames", [])
    }
    seen_model_labels: set[str] = set()
    for document in prediction_documents:
        document_dataset_id = str(document.get("dataset_id", ""))
        if document_dataset_id != ground_truth_dataset_id:
            raise ValueError(
                f"Prediction dataset_id {document_dataset_id!r} does not match ground truth "
                f"{ground_truth_dataset_id!r}."
            )
        model_label = str(document.get("model_label", ""))
        if not model_label:
            raise ValueError("A prediction document has no model_label.")
        if model_label in seen_model_labels:
            raise ValueError(f"Duplicate prediction model_label: {model_label}")
        seen_model_labels.add(model_label)
        prediction_frame_ids = {
            str(frame.get("frame_id"))
            for frame in document.get("frames", [])
            if isinstance(frame, Mapping)
        }
        missing_frames = sorted(expected_frame_ids - prediction_frame_ids)
        if missing_frames:
            raise ValueError(
                f"Prediction model {model_label} is missing frames: {missing_frames[:10]}"
            )
        base_confidence = float(document.get("base_confidence", 1.0))
        if min(thresholds) < base_confidence - 1e-9:
            raise ValueError(
                f"Requested threshold {min(thresholds)} is lower than the stored base "
                f"confidence {base_confidence} for model {document.get('model_label')}."
            )

    all_results: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    per_frame_rows: list[dict[str, Any]] = []
    grouped_rows: list[dict[str, Any]] = []
    overlay_paths: list[Path] = []

    for document in prediction_documents:
        for threshold in thresholds:
            result = evaluate_configuration(
                ground_truth=ground_truth,
                prediction_document=document,
                confidence_threshold=threshold,
                iou_threshold=iou_threshold,
                ignore_iou_threshold=ignore_iou_threshold,
                hard_negative_iou_threshold=hard_negative_iou_threshold,
            )
            all_results.append(result)
            summary = _summary_row(result)
            summary_rows.append(summary)
            for row in result["per_frame"]:
                per_frame_rows.append(
                    {
                        "model_label": result["model_label"],
                        "confidence_threshold": threshold,
                        **row,
                    }
                )
            grouped_rows.extend(_group_metrics(result))
            overlay_directory = (
                output_dir
                / "failure_overlays"
                / f"{_sanitize_label(result['model_label'])}_c{int(round(threshold * 100)):02d}"
            )
            overlay_paths.extend(
                write_failure_overlays(
                    dataset_directory=dataset_dir,
                    output_directory=overlay_directory,
                    ground_truth=ground_truth,
                    result=result,
                    maximum_frames=failure_frames_per_configuration,
                )
            )

    sample_type_rows = [
        row for row in grouped_rows if str(row.get("group_type")) == "sample_type"
    ]

    summary_csv = output_dir / "evaluation_summary.csv"
    per_frame_csv = output_dir / "per_frame_metrics.csv"
    grouped_csv = output_dir / "condition_metrics.csv"
    sample_type_csv = output_dir / "sample_type_metrics.csv"
    details_json = output_dir / "evaluation_details.json"
    report_path = output_dir / "evaluation_report.md"
    metadata_path = output_dir / "evaluation_metadata.json"
    bundle_path = output_dir / "evaluation_bundle.zip"

    _write_csv(summary_csv, summary_rows)
    _write_csv(per_frame_csv, per_frame_rows)
    _write_csv(grouped_csv, grouped_rows)
    _write_csv(sample_type_csv, sample_type_rows)
    write_json(
        details_json,
        {
            "schema_version": "2.2.2",
            "dataset_id": ground_truth.get("dataset_id"),
            "created_at_utc": utc_now_iso(),
            "results": all_results,
        },
    )
    report_path.write_text(
        markdown_report(
            dataset_id=str(ground_truth.get("dataset_id", dataset_dir.name)),
            summary_rows=summary_rows,
            validation=validation,
            sample_type_rows=sample_type_rows,
            evaluation_zone=evaluation_zone,
        ),
        encoding="utf-8",
    )
    metadata = {
        "schema_version": "2.2.2",
        "dataset_id": ground_truth.get("dataset_id"),
        "created_at_utc": utc_now_iso(),
        "dataset_directory": str(dataset_dir),
        "prediction_paths": [str(Path(path).resolve()) for path in prediction_paths],
        "confidence_thresholds": thresholds,
        "iou_threshold": iou_threshold,
        "ignore_iou_threshold": ignore_iou_threshold,
        "hard_negative_iou_threshold": hard_negative_iou_threshold,
        "evaluation_zone": evaluation_zone,
        "evaluation_zone_label": evaluation_zone_label(evaluation_zone),
        "ground_truth_validation": validation,
        "configuration_count": len(summary_rows),
        "failure_overlay_count": len(overlay_paths),
        "privacy_note": "Review images can contain identifiable people. Keep private datasets internal and create external-share copies with face blurring.",
    }
    write_json(metadata_path, metadata)

    bundle_members = [
        summary_csv,
        per_frame_csv,
        grouped_csv,
        sample_type_csv,
        details_json,
        report_path,
        metadata_path,
        dataset_dir / "annotations" / "ground_truth_counts.csv",
        dataset_dir / "annotations" / "ground_truth_boxes.csv",
        dataset_dir / "annotations" / "annotation_quality.json",
        dataset_dir / "dataset_manifest.json",
    ]
    if include_review_images_in_bundle:
        bundle_members.extend(overlay_paths)
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for member in bundle_members:
            if member.is_file():
                if member.is_relative_to(output_dir):
                    arcname = member.relative_to(output_dir)
                elif member.is_relative_to(dataset_dir):
                    arcname = Path("ground_truth") / member.relative_to(dataset_dir)
                else:
                    arcname = Path(member.name)
                archive.write(member, arcname=str(arcname).replace("\\", "/"))

    return {
        "status": "success",
        "output_directory": str(output_dir),
        "evaluation_summary_csv": str(summary_csv),
        "per_frame_metrics_csv": str(per_frame_csv),
        "condition_metrics_csv": str(grouped_csv),
        "sample_type_metrics_csv": str(sample_type_csv),
        "evaluation_details_json": str(details_json),
        "evaluation_report_md": str(report_path),
        "evaluation_metadata_json": str(metadata_path),
        "evaluation_bundle_zip": str(bundle_path),
        "configuration_count": len(summary_rows),
        "failure_overlay_count": len(overlay_paths),
        "summary_rows": summary_rows,
    }
