"""Low-confidence re-inference and threshold-sweep utilities for V2.2.3.

V2.2.3 is intentionally evaluation-only.  It reads the completed 24-frame
Mixkit dataset, writes new C/D predictions into an experiment directory, and
never modifies the human annotations, candidates, or the earlier base-0.20
prediction files stored inside the dataset.
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .detector import UltralyticsPersonDetector
from .gpu_monitor import NvmlGpuMonitor, resolve_cuda_device_index
from .performance import summarize_durations_ms
from .runtime_info import collect_runtime_info, sha256_file, utc_now_iso, write_json
from .unicode_image_io import read_image
from .v2_2_dataset import (
    MANIFEST_FILENAME,
    prediction_document,
    read_json,
    validate_ground_truth,
)

V2_2_3_SCHEMA_VERSION = "2.2.3"
DEFAULT_THRESHOLDS: tuple[float, ...] = (0.10, 0.12, 0.15, 0.18, 0.20, 0.22, 0.25)
DEFAULT_BASE_CONFIDENCE = 0.10
DEFAULT_IMAGE_SIZE = 1280
DEFAULT_PRECISION_FLOOR = 0.90

DetectorFactory = Callable[..., Any]


def _round_threshold(value: float) -> float:
    numeric = round(float(value), 6)
    if not (0.0 < numeric <= 1.0):
        raise ValueError("confidence thresholds must be in (0, 1].")
    return numeric


def normalize_thresholds(
    values: Sequence[float], *, base_confidence: float
) -> list[float]:
    """Return a sorted, unique threshold list that can be derived from predictions."""
    base = _round_threshold(base_confidence)
    thresholds = sorted({_round_threshold(value) for value in values})
    if not thresholds:
        raise ValueError("At least one confidence threshold is required.")
    if thresholds[0] < base - 1e-9:
        raise ValueError(
            f"The minimum requested threshold {thresholds[0]:.3f} is lower than "
            f"the prediction base confidence {base:.3f}."
        )
    return thresholds


def _candidate_path(dataset_directory: Path) -> Path:
    return dataset_directory / "candidates.json"


def _ground_truth_path(dataset_directory: Path) -> Path:
    return dataset_directory / "annotations" / "ground_truth.json"


def validate_completed_dataset(dataset_directory: str | Path) -> dict[str, Any]:
    """Fail closed unless the sampled dataset and all human labels are complete."""
    dataset_dir = Path(dataset_directory).expanduser().resolve()
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    manifest_path = dataset_dir / MANIFEST_FILENAME
    ground_truth_path = _ground_truth_path(dataset_dir)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")
    if not ground_truth_path.is_file():
        raise FileNotFoundError(f"Ground truth not found: {ground_truth_path}")

    manifest = read_json(manifest_path)
    ground_truth = read_json(ground_truth_path)
    candidates_path = _candidate_path(dataset_dir)
    candidates = read_json(candidates_path) if candidates_path.is_file() else None

    validation = validate_ground_truth(
        ground_truth,
        candidates=candidates,
        require_completed=True,
    )
    if not validation["valid"]:
        details = "\n".join(str(value) for value in validation["errors"][:25])
        raise ValueError(f"Ground truth is not ready for V2.2.3:\n{details}")

    manifest_dataset_id = str(manifest.get("dataset_id", ""))
    ground_truth_dataset_id = str(ground_truth.get("dataset_id", ""))
    if not manifest_dataset_id or manifest_dataset_id != ground_truth_dataset_id:
        raise ValueError(
            "dataset_id mismatch between dataset_manifest.json and ground_truth.json."
        )

    manifest_frames = [
        frame for frame in manifest.get("frames", []) if isinstance(frame, Mapping)
    ]
    ground_truth_frames = [
        frame for frame in ground_truth.get("frames", []) if isinstance(frame, Mapping)
    ]
    manifest_ids = [str(frame.get("frame_id", "")) for frame in manifest_frames]
    ground_truth_ids = [str(frame.get("frame_id", "")) for frame in ground_truth_frames]
    if manifest_ids != ground_truth_ids:
        raise ValueError(
            "Frame order/IDs differ between the manifest and completed ground truth."
        )
    if len(manifest_frames) != 24:
        raise ValueError(
            f"The approved Mixkit V2.2.3 sweep expects 24 sampled frames; found {len(manifest_frames)}."
        )

    missing_images: list[str] = []
    for frame in manifest_frames:
        image_path = dataset_dir / str(frame.get("image_path", ""))
        if not image_path.is_file():
            missing_images.append(str(image_path))
    if missing_images:
        raise FileNotFoundError(
            "Sampled frame images are missing:\n" + "\n".join(missing_images[:10])
        )

    person_count = 0
    hard_negative_count = 0
    ignore_count = 0
    for frame in ground_truth_frames:
        for annotation in frame.get("annotations", []):
            if not isinstance(annotation, Mapping):
                continue
            label = str(annotation.get("label", ""))
            if label == "person":
                person_count += 1
            elif label == "hard_negative":
                hard_negative_count += 1
            elif label == "ignore":
                ignore_count += 1

    return {
        "status": "ready",
        "schema_version": V2_2_3_SCHEMA_VERSION,
        "dataset_directory": str(dataset_dir),
        "dataset_id": manifest_dataset_id,
        "frame_count": len(manifest_frames),
        "completed_frames": int(validation["completed_frames"]),
        "annotation_count": int(validation["annotation_count"]),
        "person_annotation_count": person_count,
        "hard_negative_annotation_count": hard_negative_count,
        "ignore_annotation_count": ignore_count,
        "evaluation_zone": validation.get("evaluation_zone"),
        "manifest_sha256": sha256_file(manifest_path),
        "ground_truth_sha256": sha256_file(ground_truth_path),
        "candidate_sha256": sha256_file(candidates_path) if candidates_path.is_file() else None,
        "validation": validation,
        "manifest": manifest,
    }


def _synchronize_cuda(device: str | None) -> None:
    index = resolve_cuda_device_index(device)
    if index is None:
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize(index)
    except Exception:
        return


def _clear_cuda_cache(device: str | None) -> None:
    index = resolve_cuda_device_index(device)
    if index is None:
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize(index)
            torch.cuda.empty_cache()
    except Exception:
        return


def run_low_confidence_prediction(
    *,
    dataset_directory: str | Path,
    manifest: Mapping[str, Any],
    model_label: str,
    model_path: str | Path,
    output_path: str | Path,
    base_confidence: float = DEFAULT_BASE_CONFIDENCE,
    imgsz: int = DEFAULT_IMAGE_SIZE,
    device: str = "0",
    warmup_iterations: int = 3,
    detector_factory: DetectorFactory = UltralyticsPersonDetector,
    gpu_sample_interval_seconds: float = 0.10,
) -> dict[str, Any]:
    """Run one model on the sampled frames and save an immutable prediction JSON."""
    dataset_dir = Path(dataset_directory).expanduser().resolve()
    model_file = Path(model_path).expanduser().resolve()
    destination = Path(output_path).expanduser().resolve()
    if not model_file.is_file():
        raise FileNotFoundError(f"Model {model_label} not found: {model_file}")
    if destination.exists():
        raise FileExistsError(f"Prediction output already exists: {destination}")
    if imgsz < 32:
        raise ValueError("imgsz must be >= 32.")
    if warmup_iterations < 0:
        raise ValueError("warmup_iterations must be >= 0.")
    base = _round_threshold(base_confidence)

    frames = [frame for frame in manifest.get("frames", []) if isinstance(frame, Mapping)]
    if not frames:
        raise ValueError("Dataset manifest has no sampled frames.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    monitor = NvmlGpuMonitor(
        resolve_cuda_device_index(device),
        interval_seconds=gpu_sample_interval_seconds,
        process_id=os.getpid(),
    ).start()
    inference_durations_ms: list[float] = []
    detections_by_frame: dict[str, list[dict[str, Any]]] = {}
    detector: Any = None
    started = time.perf_counter()
    try:
        detector = detector_factory(
            model_file,
            conf=base,
            imgsz=imgsz,
            device=device,
        )
        first_image = read_image(dataset_dir / str(frames[0]["image_path"]))
        if first_image is None:
            raise RuntimeError(f"Could not read {frames[0]['image_path']}")
        warmup = detector.warmup(first_image, iterations=warmup_iterations)

        for position, frame_record in enumerate(frames, start=1):
            frame_id = str(frame_record["frame_id"])
            image_path = dataset_dir / str(frame_record["image_path"])
            image = read_image(image_path)
            if image is None:
                raise RuntimeError(f"Could not read sampled frame: {image_path}")

            _synchronize_cuda(device)
            frame_started = time.perf_counter()
            detections = detector.predict(image)
            _synchronize_cuda(device)
            elapsed_ms = (time.perf_counter() - frame_started) * 1000.0
            inference_durations_ms.append(elapsed_ms)

            detections_by_frame[frame_id] = [
                {
                    "detection_id": f"{model_label}_b010_{frame_id}_{index:04d}",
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
                f"{frame_id}: {len(detections)} detections | {elapsed_ms:.1f} ms"
            )

        model_info = dict(detector.model_info)
        model_info.update(
            {
                "warmup": warmup,
                "inference_timing_ms": summarize_durations_ms(inference_durations_ms),
                "v2_2_3_role": "low_confidence_threshold_sweep_prediction",
            }
        )
        document = prediction_document(
            dataset_id=str(manifest["dataset_id"]),
            model_label=model_label,
            model_info=model_info,
            frames=frames,
            detections_by_frame=detections_by_frame,
            base_confidence=base,
            imgsz=imgsz,
        )
        document["schema_version"] = V2_2_3_SCHEMA_VERSION
        document["experiment"] = {
            "purpose": "V2.2.3 low-confidence expansion evaluation",
            "source_dataset_is_read_only": True,
            "base_confidence": base,
            "thresholds_must_be_greater_than_or_equal_to_base": True,
        }
        write_json(destination, document)
    finally:
        total_seconds = time.perf_counter() - started
        gpu_summary = monitor.stop()
        detector = None
        _clear_cuda_cache(device)

    detection_total = sum(
        len(frame.get("detections", [])) for frame in document.get("frames", [])
    )
    return {
        "model_label": model_label,
        "prediction_path": str(destination),
        "prediction_sha256": sha256_file(destination),
        "model_path": str(model_file),
        "model_sha256": sha256_file(model_file),
        "base_confidence": base,
        "imgsz": int(imgsz),
        "device": str(device),
        "frame_count": len(frames),
        "detection_total": detection_total,
        "wall_clock_seconds": round(total_seconds, 6),
        "inference_timing_ms": summarize_durations_ms(inference_durations_ms),
        "gpu_monitor": gpu_summary,
    }


def _numeric(row: Mapping[str, Any], key: str, default: float = math.inf) -> float:
    try:
        value = float(row.get(key, default))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def rank_configurations(
    summary_rows: Sequence[Mapping[str, Any]],
    *,
    precision_floor: float = DEFAULT_PRECISION_FLOOR,
) -> dict[str, Any]:
    """Rank configurations under the approved precision constraint.

    Count error is primary.  With a fixed ground-truth total, MAE and WAPE have
    the same ordering, but both are retained for transparent reporting.
    Detection recall/F1 and false positives are tie-breakers.
    """
    if not (0.0 <= precision_floor <= 1.0):
        raise ValueError("precision_floor must be in [0, 1].")
    if not summary_rows:
        raise ValueError("No evaluation summary rows were supplied.")

    normalized: list[dict[str, Any]] = []
    for source in summary_rows:
        row = dict(source)
        precision = _numeric(row, "precision", default=-math.inf)
        row["precision_floor"] = float(precision_floor)
        row["eligible"] = bool(precision >= precision_floor)
        normalized.append(row)

    def ranking_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            0 if bool(row.get("eligible")) else 1,
            _numeric(row, "mae"),
            _numeric(row, "wape_percent"),
            -_numeric(row, "recall", default=-math.inf),
            -_numeric(row, "f1", default=-math.inf),
            _numeric(row, "false_positive"),
            -_numeric(row, "precision", default=-math.inf),
            str(row.get("model_label", "")),
            _numeric(row, "confidence_threshold"),
        )

    ranked = sorted(normalized, key=ranking_key)
    eligible = [row for row in ranked if bool(row.get("eligible"))]
    for position, row in enumerate(ranked, start=1):
        row["overall_rank"] = position
    for position, row in enumerate(eligible, start=1):
        row["eligible_rank"] = position
    selected = dict(eligible[0] if eligible else ranked[0])

    tested_thresholds = sorted(
        {_numeric(row, "confidence_threshold") for row in normalized}
    )
    selected_threshold = _numeric(selected, "confidence_threshold")
    minimum_threshold = min(tested_thresholds)
    lower_boundary_selected = abs(selected_threshold - minimum_threshold) <= 1e-9

    return {
        "schema_version": V2_2_3_SCHEMA_VERSION,
        "selection_policy": {
            "precision_floor": float(precision_floor),
            "primary": ["mae_ascending", "wape_percent_ascending"],
            "secondary": [
                "recall_descending",
                "f1_descending",
                "false_positive_ascending",
            ],
            "scope": "Mixkit 24-frame preliminary model selection only",
            "automatic_selection_is_provisional": True,
        },
        "eligible_configuration_count": len(eligible),
        "configuration_count": len(ranked),
        "selected_configuration": selected,
        "runner_up_configuration": dict(eligible[1]) if len(eligible) > 1 else None,
        "tested_thresholds": tested_thresholds,
        "lower_test_boundary_selected": lower_boundary_selected,
        "boundary_note": (
            "The provisional winner is at the lowest tested confidence. This does not "
            "prove a global optimum; do not extend the Mixkit sweep again automatically. "
            "Use the result as a baseline and revalidate on the field camera geometry."
            if lower_boundary_selected
            else None
        ),
        "ranked_configurations": ranked,
    }


def write_ranking_csv(path: str | Path, ranking: Mapping[str, Any]) -> Path:
    output_path = Path(path)
    rows = [dict(row) for row in ranking.get("ranked_configurations", [])]
    if not rows:
        raise ValueError("Ranking has no rows.")
    preferred = [
        "overall_rank",
        "eligible_rank",
        "eligible",
        "precision_floor",
        "model_label",
        "model_name",
        "imgsz",
        "confidence_threshold",
        "mae",
        "rmse",
        "wape_percent",
        "signed_bias",
        "precision",
        "recall",
        "f1",
        "true_positive",
        "false_positive",
        "false_negative",
        "hard_negative_hit_count",
        "max_absolute_error",
    ]
    remaining = sorted({key for row in rows for key in row} - set(preferred))
    fieldnames = [key for key in preferred if any(key in row for row in rows)] + remaining
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def selection_report_markdown(ranking: Mapping[str, Any]) -> str:
    selected = ranking.get("selected_configuration") or {}
    runner_up = ranking.get("runner_up_configuration") or {}
    policy = ranking.get("selection_policy") or {}
    lines = [
        "# V2.2.3 저신뢰도 확장평가 자동 요약",
        "",
        "## 적용 범위",
        "",
        "- Mixkit 교차로의 승인된 24프레임과 `y>=350` 정량구역에만 적용한다.",
        "- 이 결과는 성수 골목이나 교내 촬영영상의 최종 설정이 아니다.",
        "- 기존 수작업 정답, 후보, base-0.20 예측은 수정하지 않았다.",
        "",
        "## 잠정 선택 규칙",
        "",
        f"- Precision 제약: `{float(policy.get('precision_floor', 0.0)):.2f}` 이상",
        "- 1순위: MAE와 WAPE가 낮은 조건",
        "- 2순위: Recall과 F1이 높은 조건",
        "- 보조: FP가 적은 조건",
        "",
        "## 잠정 1위",
        "",
    ]
    if selected:
        lines.extend(
            [
                f"- 모델: **{selected.get('model_label')}**",
                f"- 입력 크기: **{selected.get('imgsz')}**",
                f"- Confidence: **{float(selected.get('confidence_threshold', 0.0)):.2f}**",
                f"- MAE: **{selected.get('mae')}**",
                f"- WAPE: **{selected.get('wape_percent')}%**",
                f"- Precision: **{selected.get('precision')}**",
                f"- Recall: **{selected.get('recall')}**",
                f"- F1: **{selected.get('f1')}**",
                f"- FP / FN: **{selected.get('false_positive')} / {selected.get('false_negative')}**",
            ]
        )
    if runner_up:
        lines.extend(
            [
                "",
                "## 차순위",
                "",
                (
                    f"- {runner_up.get('model_label')} / imgsz {runner_up.get('imgsz')} / "
                    f"conf {float(runner_up.get('confidence_threshold', 0.0)):.2f} / "
                    f"MAE {runner_up.get('mae')} / Precision {runner_up.get('precision')} / "
                    f"Recall {runner_up.get('recall')}"
                ),
            ]
        )
    lines.extend(
        [
            "",
            "## 경계값 주의",
            "",
            (
                "- 잠정 1위가 최저 시험값 0.10에 위치한다. 이는 0.10이 전역 최적값임을 "
                "뜻하지 않는다. Mixkit에 더 과적합하도록 임계값 탐색을 반복하지 않고, "
                "실제 현장 시험영상에서 다시 검증한다."
                if ranking.get("lower_test_boundary_selected")
                else "- 잠정 1위가 시험범위 내부에 위치한다."
            ),
            "",
            "## 최종 판정 원칙",
            "",
            "이 문서의 1위는 자동 잠정순위다. 실패 오버레이, 고밀도 프레임, 광고 트럭 "
            "하드 네거티브를 함께 검토한 뒤 Mixkit 기준선을 확정한다.",
            "",
        ]
    )
    return "\n".join(lines)


def write_prediction_summary_csv(
    path: str | Path, prediction_summaries: Sequence[Mapping[str, Any]]
) -> Path:
    output_path = Path(path)
    rows: list[dict[str, Any]] = []
    for summary in prediction_summaries:
        timing = summary.get("inference_timing_ms") or {}
        gpu = summary.get("gpu_monitor") or {}
        device_memory = gpu.get("device_memory_used_mb") or {}
        process_memory = gpu.get("process_memory_used_mb") or {}
        rows.append(
            {
                "model_label": summary.get("model_label"),
                "base_confidence": summary.get("base_confidence"),
                "imgsz": summary.get("imgsz"),
                "device": summary.get("device"),
                "frame_count": summary.get("frame_count"),
                "detection_total": summary.get("detection_total"),
                "wall_clock_seconds": summary.get("wall_clock_seconds"),
                "mean_inference_ms": timing.get("mean_ms"),
                "p50_inference_ms": timing.get("p50_ms"),
                "p95_inference_ms": timing.get("p95_ms"),
                "inference_fps": timing.get("frames_per_second_from_mean"),
                "gpu_temperature_max_c": (gpu.get("temperature_c") or {}).get("max"),
                "gpu_utilization_max_percent": (gpu.get("gpu_utilization_percent") or {}).get("max"),
                "device_memory_peak_mb": device_memory.get("max"),
                "process_memory_peak_mb": process_memory.get("max"),
                "prediction_sha256": summary.get("prediction_sha256"),
                "model_sha256": summary.get("model_sha256"),
            }
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def build_upload_bundle(
    *,
    experiment_directory: str | Path,
    bundle_path: str | Path,
    exclude_names: Sequence[str] = ("evaluation_bundle.zip",),
    exclude_path_parts: Sequence[str] = (),
) -> Path:
    experiment_dir = Path(experiment_directory).resolve()
    destination = Path(bundle_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    excluded = set(exclude_names)
    excluded_parts = set(exclude_path_parts)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for member in sorted(experiment_dir.rglob("*")):
            if not member.is_file() or member.resolve() == destination:
                continue
            if member.name in excluded:
                continue
            relative = member.relative_to(experiment_dir)
            if excluded_parts.intersection(relative.parts):
                continue
            archive.write(
                member,
                arcname=str(relative).replace("\\", "/"),
            )
    return destination
