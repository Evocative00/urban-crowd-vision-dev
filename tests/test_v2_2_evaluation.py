from __future__ import annotations

import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

from core.runtime_info import write_json
from core.v2_2_evaluation import (
    aggregate_metrics,
    evaluate_frame,
    greedy_iou_match,
    run_evaluation,
)
from core.v2_2_dataset import export_ground_truth


def test_greedy_iou_match_is_one_to_one() -> None:
    result = greedy_iou_match(
        predictions=[[0, 0, 10, 10], [1, 1, 9, 9], [20, 20, 30, 30]],
        ground_truth=[[0, 0, 10, 10], [20, 20, 30, 30]],
        iou_threshold=0.5,
    )
    assert len(result["matches"]) == 2
    assert result["unmatched_prediction_indices"] == [1]
    assert result["unmatched_ground_truth_indices"] == []


def test_evaluate_frame_handles_ignore_and_hard_negative() -> None:
    annotations = [
        {"label": "person", "bbox_xyxy": [0, 0, 20, 40]},
        {"label": "person", "bbox_xyxy": [30, 0, 50, 40]},
        {"label": "hard_negative", "bbox_xyxy": [60, 0, 80, 40]},
        {"label": "ignore", "bbox_xyxy": [90, 0, 110, 40]},
    ]
    predictions = [
        {"bbox_xyxy": [0, 0, 20, 40], "confidence": 0.9},
        {"bbox_xyxy": [30, 0, 50, 40], "confidence": 0.8},
        {"bbox_xyxy": [60, 0, 80, 40], "confidence": 0.7},
        {"bbox_xyxy": [90, 0, 110, 40], "confidence": 0.6},
        {"bbox_xyxy": [120, 0, 140, 40], "confidence": 0.5},
    ]
    result = evaluate_frame(
        predictions=predictions,
        annotations=annotations,
        confidence_threshold=0.25,
    )
    assert result["ground_truth_count"] == 2
    assert result["predicted_count"] == 4  # ignored prediction is excluded
    assert result["true_positive"] == 2
    assert result["false_positive"] == 2
    assert result["false_negative"] == 0
    assert result["hard_negative_hit_count"] == 1
    assert result["ignored_prediction_count"] == 1
    assert result["count_error"] == 2


def test_aggregate_count_metrics() -> None:
    rows = [
        {
            "ground_truth_count": 10,
            "predicted_count": 8,
            "count_error": -2,
            "true_positive": 8,
            "false_positive": 0,
            "false_negative": 2,
            "hard_negative_hit_count": 0,
            "ignored_prediction_count": 0,
            "match_details": {"matches": [{"iou": 0.8}] * 8},
        },
        {
            "ground_truth_count": 5,
            "predicted_count": 7,
            "count_error": 2,
            "true_positive": 5,
            "false_positive": 2,
            "false_negative": 0,
            "hard_negative_hit_count": 1,
            "ignored_prediction_count": 0,
            "match_details": {"matches": [{"iou": 0.7}] * 5},
        },
    ]
    aggregate = aggregate_metrics(rows)
    assert aggregate["count"]["mae"] == 2.0
    assert aggregate["count"]["rmse"] == 2.0
    assert aggregate["count"]["signed_bias"] == 0.0
    assert aggregate["detection"]["true_positive"] == 13
    assert aggregate["detection"]["false_positive"] == 2
    assert aggregate["detection"]["false_negative"] == 2


def _completed_dataset(tmp_path: Path) -> tuple[Path, list[Path]]:
    dataset = tmp_path / "dataset"
    (dataset / "frames").mkdir(parents=True)
    (dataset / "annotations").mkdir(parents=True)
    (dataset / "predictions").mkdir(parents=True)
    frames = []
    ground_frames = []
    candidate_frames = []
    for index in (0, 1):
        frame_id = f"frame_{index:04d}"
        image_path = dataset / "frames" / f"{frame_id}.jpg"
        assert cv2.imwrite(str(image_path), np.zeros((80, 120, 3), dtype=np.uint8))
        frames.append(
            {
                "frame_id": frame_id,
                "frame_index": index,
                "timestamp_sec": index / 30,
                "image_path": f"frames/{frame_id}.jpg",
                "sample_type": "regular",
                "tags": ["test"],
            }
        )
        ground_frames.append(
            {
                **frames[-1],
                "reason": "",
                "notes": "",
                "review_status": "completed",
                "rejected_candidate_ids": [],
                "annotations": [
                    {
                        "annotation_id": f"a{index}",
                        "label": "person",
                        "bbox_xyxy": [10, 10, 30, 60],
                        "source": "manual",
                        "candidate_id": None,
                        "model_sources": [],
                        "notes": "",
                    }
                ],
            }
        )
        candidate_frames.append(
            {"frame_id": frame_id, "frame_index": index, "candidate_count": 0, "candidates": []}
        )
    manifest = {"schema_version": "2.2.0", "dataset_id": "eval", "frames": frames}
    ground_truth = {"schema_version": "2.2.0", "dataset_id": "eval", "frames": ground_frames}
    candidates = {"schema_version": "2.2.0", "dataset_id": "eval", "frames": candidate_frames}
    write_json(dataset / "dataset_manifest.json", manifest)
    write_json(dataset / "candidates.json", candidates)
    write_json(dataset / "annotations" / "ground_truth.json", ground_truth)
    export_ground_truth(dataset_directory=dataset, ground_truth=ground_truth, candidates=candidates)

    prediction_paths=[]
    for label, offset in (("C", 0), ("D", 2)):
        document = {
            "schema_version": "2.2.0",
            "dataset_id": "eval",
            "model_label": label,
            "model_info": {"model_argument": f"{label}.pt", "inference_image_size": 1280},
            "base_confidence": 0.2,
            "frames": [
                {
                    "frame_id": frame["frame_id"],
                    "frame_index": frame["frame_index"],
                    "detections": [
                        {
                            "detection_id": f"{label}_{frame['frame_id']}",
                            "bbox_xyxy": [10 + offset, 10, 30 + offset, 60],
                            "confidence": 0.8,
                        }
                    ],
                }
                for frame in frames
            ],
        }
        path=dataset/'predictions'/f'{label}_predictions.json'
        write_json(path,document)
        prediction_paths.append(path)
    return dataset,prediction_paths


def test_run_evaluation_writes_bundle(tmp_path: Path) -> None:
    dataset, predictions = _completed_dataset(tmp_path)
    output = tmp_path / "evaluation"
    result = run_evaluation(
        dataset_directory=dataset,
        prediction_paths=predictions,
        confidence_thresholds=[0.25, 0.35],
        output_directory=output,
        failure_frames_per_configuration=1,
        include_review_images_in_bundle=True,
    )
    assert result["configuration_count"] == 4
    assert Path(result["evaluation_summary_csv"]).is_file()
    bundle = Path(result["evaluation_bundle_zip"])
    assert bundle.is_file()
    with zipfile.ZipFile(bundle) as archive:
        assert "evaluation_summary.csv" in archive.namelist()
        assert "evaluation_report.md" in archive.namelist()
