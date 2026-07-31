from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.runtime_info import write_json
from core.v2_2_annotation import AnnotationSession
from core.v2_2_dataset import (
    candidate_resolution,
    create_initial_ground_truth,
    merge_prediction_union,
    prediction_document,
    validate_candidate_union,
)
from core.v2_2_evaluation import evaluate_frame


ZONE = {
    "zone_id": "test_y350",
    "enabled": True,
    "type": "anchor_y_min",
    "anchor": "bottom_center",
    "min_y": 350.0,
    "inclusive": True,
    "coordinate_space": "source_image_pixels",
    "scope": "test_only",
    "outside_policy": "qualitative_only",
}


def _documents() -> tuple[list[dict], dict, dict]:
    frames = [
        {
            "frame_id": "frame_0000",
            "frame_index": 0,
            "width": 800,
            "height": 600,
        }
    ]
    doc_c = prediction_document(
        dataset_id="d",
        model_label="C",
        model_info={"model_argument": "n.pt"},
        frames=frames,
        detections_by_frame={
            "frame_0000": [
                {
                    "detection_id": "c1",
                    "bbox_xyxy": [100, 100, 200, 420],
                    "confidence": 0.90,
                },
                {
                    "detection_id": "c2",
                    "bbox_xyxy": [120, 120, 220, 430],
                    "confidence": 0.80,
                },
                {
                    "detection_id": "c3",
                    "bbox_xyxy": [500, 50, 550, 300],
                    "confidence": 0.70,
                },
            ]
        },
        base_confidence=0.2,
        imgsz=1280,
    )
    doc_d = prediction_document(
        dataset_id="d",
        model_label="D",
        model_info={"model_argument": "s.pt"},
        frames=frames,
        detections_by_frame={
            "frame_0000": [
                {
                    "detection_id": "d1",
                    "bbox_xyxy": [105, 105, 205, 425],
                    "confidence": 0.95,
                }
            ]
        },
        base_confidence=0.2,
        imgsz=1280,
    )
    return frames, doc_c, doc_d


def test_one_to_one_union_preserves_same_model_detections() -> None:
    frames, doc_c, doc_d = _documents()
    union = merge_prediction_union(
        dataset_id="d",
        frames=frames,
        prediction_documents=[doc_c, doc_d],
        merge_iou_threshold=0.5,
        evaluation_zone=ZONE,
    )
    candidates = union["frames"][0]["candidates"]
    assert len(candidates) == 3
    assert sum(len(candidate["sources"]) == 2 for candidate in candidates) == 1
    assert sum(candidate["model_labels"] == ["C"] for candidate in candidates) == 2
    assert all(
        len(candidate["model_labels"]) == len(set(candidate["model_labels"]))
        for candidate in candidates
    )
    assert union["audit"]["valid"] is True
    assert union["audit"]["source_detection_count"] == 4


def test_mixkit_zone_marks_upper_candidate_qualitative_only() -> None:
    frames, doc_c, doc_d = _documents()
    union = merge_prediction_union(
        dataset_id="d",
        frames=frames,
        prediction_documents=[doc_c, doc_d],
        merge_iou_threshold=0.5,
        evaluation_zone=ZONE,
    )
    frame = union["frames"][0]
    assert frame["review_candidate_count"] == 2
    assert frame["out_of_scope_candidate_count"] == 1
    upper = [
        candidate
        for candidate in frame["candidates"]
        if candidate["evaluation_anchor"]["y"] < 350
    ]
    assert len(upper) == 1
    assert upper[0]["requires_review"] is False
    resolution = candidate_resolution(
        {"annotations": [], "rejected_candidate_ids": []},
        frame,
    )
    assert resolution["candidate_count"] == 3
    assert resolution["pending_candidate_count"] == 2
    assert resolution["out_of_scope_candidate_count"] == 1


def _annotation_dataset(tmp_path: Path) -> Path:
    dataset = tmp_path / "dataset"
    (dataset / "frames").mkdir(parents=True)
    (dataset / "annotations").mkdir(parents=True)
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    assert cv2.imwrite(str(dataset / "frames" / "frame_0000.jpg"), image)
    manifest = {
        "schema_version": "2.2.2",
        "dataset_id": "test",
        "evaluation_zone": ZONE,
        "frames": [
            {
                "frame_id": "frame_0000",
                "frame_index": 0,
                "timestamp_sec": 0.0,
                "image_path": "frames/frame_0000.jpg",
                "width": 800,
                "height": 600,
                "sample_type": "regular_1s",
                "tags": ["regular"],
                "reason": "",
                "notes": "",
            }
        ],
    }
    candidates = {
        "schema_version": "2.2.2",
        "dataset_id": "test",
        "matching_algorithm": "cross_model_greedy_iou_one_to_one_v1",
        "evaluation_zone": ZONE,
        "frames": [
            {
                "frame_id": "frame_0000",
                "frame_index": 0,
                "candidate_count": 2,
                "review_candidate_count": 1,
                "out_of_scope_candidate_count": 1,
                "boundary_candidate_count": 0,
                "candidates": [
                    {
                        "candidate_id": "in",
                        "bbox_xyxy": [10, 100, 50, 400],
                        "representative_confidence": 0.8,
                        "model_labels": ["C"],
                        "requires_review": True,
                        "evaluation_zone_status": "in_scope",
                        "sources": [
                            {
                                "model_label": "C",
                                "detection_id": "c1",
                                "confidence": 0.8,
                                "bbox_xyxy": [10, 100, 50, 400],
                            }
                        ],
                    },
                    {
                        "candidate_id": "out",
                        "bbox_xyxy": [100, 50, 140, 300],
                        "representative_confidence": 0.7,
                        "model_labels": ["D"],
                        "requires_review": False,
                        "evaluation_zone_status": "out_of_scope",
                        "sources": [
                            {
                                "model_label": "D",
                                "detection_id": "d1",
                                "confidence": 0.7,
                                "bbox_xyxy": [100, 50, 140, 300],
                            }
                        ],
                    },
                ],
            }
        ],
    }
    ground_truth = create_initial_ground_truth(dataset_id="test", manifest=manifest)
    write_json(dataset / "dataset_manifest.json", manifest)
    write_json(dataset / "candidates.json", candidates)
    write_json(dataset / "annotations" / "ground_truth.json", ground_truth)
    return dataset


def test_annotation_completion_ignores_qualitative_only_candidate(tmp_path: Path) -> None:
    session = AnnotationSession(_annotation_dataset(tmp_path))
    assert session.resolution("frame_0000")["pending_candidate_count"] == 1
    session.label_candidate(
        frame_id="frame_0000",
        candidate_id="in",
        label="person",
    )
    session.mark_completed("frame_0000")
    assert session.frame("frame_0000")["review_status"] == "completed"
    with pytest.raises(ValueError, match="outside"):
        session.label_candidate(
            frame_id="frame_0000",
            candidate_id="out",
            label="person",
        )


def test_manual_annotation_outside_zone_is_blocked(tmp_path: Path) -> None:
    session = AnnotationSession(_annotation_dataset(tmp_path))
    with pytest.raises(ValueError, match="outside"):
        session.add_manual_annotation(
            frame_id="frame_0000",
            bbox_xyxy=[200, 20, 240, 300],
            label="person",
        )
    annotation_id = session.add_manual_annotation(
        frame_id="frame_0000",
        bbox_xyxy=[200, 20, 240, 360],
        label="person",
    )
    assert session.annotation_by_id("frame_0000", annotation_id)["label"] == "person"


def test_evaluation_filters_upper_predictions_and_annotations() -> None:
    annotations = [
        {"label": "person", "bbox_xyxy": [0, 0, 20, 400]},
        {"label": "person", "bbox_xyxy": [30, 0, 50, 300]},
    ]
    predictions = [
        {"bbox_xyxy": [0, 0, 20, 400], "confidence": 0.9},
        {"bbox_xyxy": [30, 0, 50, 300], "confidence": 0.9},
    ]
    result = evaluate_frame(
        predictions=predictions,
        annotations=annotations,
        confidence_threshold=0.25,
        evaluation_zone=ZONE,
    )
    assert result["ground_truth_count"] == 1
    assert result["predicted_count"] == 1
    assert result["true_positive"] == 1
    assert result["out_of_scope_prediction_count"] == 1
    assert result["out_of_scope_annotation_count"] == 1


def test_candidate_audit_rejects_duplicate_source_use() -> None:
    document = {
        "matching_algorithm": "cross_model_greedy_iou_one_to_one_v1",
        "merge_iou_threshold": 0.5,
        "frames": [
            {
                "frame_id": "frame_0000",
                "candidate_count": 2,
                "review_candidate_count": 2,
                "out_of_scope_candidate_count": 0,
                "boundary_candidate_count": 0,
                "candidates": [
                    {
                        "candidate_id": "a",
                        "model_labels": ["C"],
                        "requires_review": True,
                        "evaluation_zone_status": "in_scope",
                        "sources": [
                            {
                                "model_label": "C",
                                "detection_id": "c1",
                                "bbox_xyxy": [0, 0, 10, 400],
                            }
                        ],
                    },
                    {
                        "candidate_id": "b",
                        "model_labels": ["C"],
                        "requires_review": True,
                        "evaluation_zone_status": "in_scope",
                        "sources": [
                            {
                                "model_label": "C",
                                "detection_id": "c1",
                                "bbox_xyxy": [20, 0, 30, 400],
                            }
                        ],
                    },
                ],
            }
        ],
    }
    audit = validate_candidate_union(document)
    assert audit["valid"] is False
    assert audit["duplicate_or_missing_source_occurrence_count"] == 1


def test_project_mixkit_plan_declares_dataset_specific_zone() -> None:
    project_root = Path(__file__).resolve().parents[1]
    plan = json.loads(
        (project_root / "config" / "v2_2_crossing_sample_plan.json").read_text(
            encoding="utf-8"
        )
    )
    zone = plan["evaluation_zone"]
    assert zone["scope"] == "mixkit_preliminary_model_selection_only"
    assert zone["anchor"] == "bottom_center"
    assert zone["min_y"] == 350.0
