"""V2.3 field-trial video quality control and person-scale preflight."""

from __future__ import annotations

import csv
import math
import re
import shutil
import statistics
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from .detector import PersonDetector, UltralyticsPersonDetector
from .runtime_info import collect_runtime_info, sha256_file, utc_now_iso, write_json
from .unicode_image_io import write_image


@dataclass(slots=True)
class VideoProbe:
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float | None
    fourcc: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 6),
            "frame_count": self.frame_count,
            "duration_sec": round(self.duration_sec, 6) if self.duration_sec else None,
            "fourcc": self.fourcc,
            "orientation": "landscape" if self.width >= self.height else "portrait",
        }


def _open_video(path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    return capture


def _fourcc_text(value: float) -> str:
    code = int(value)
    chars = [chr((code >> (8 * index)) & 0xFF) for index in range(4)]
    return "".join(chars).strip("\x00 ") or "unknown"


def probe_video_opencv(path: str | Path) -> VideoProbe:
    video_path = Path(path).expanduser().resolve()
    capture = _open_video(video_path)
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc = _fourcc_text(capture.get(cv2.CAP_PROP_FOURCC))
    finally:
        capture.release()
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid video dimensions: {width}x{height}")
    if not (fps > 0.0):
        fps = 30.0
    duration = frame_count / fps if frame_count > 0 else None
    return VideoProbe(width, height, fps, frame_count, duration, fourcc)


def _resolve_ffmpeg() -> str | None:
    system = shutil.which("ffmpeg")
    if system:
        return system
    try:
        import imageio_ffmpeg

        candidate = str(imageio_ffmpeg.get_ffmpeg_exe())
        return candidate if Path(candidate).is_file() else None
    except Exception:
        return None


def inspect_ffmpeg_stream(path: str | Path) -> dict[str, Any]:
    ffmpeg = _resolve_ffmpeg()
    if not ffmpeg:
        return {"status": "unavailable", "ffmpeg_path": None}
    command = [ffmpeg, "-hide_banner", "-i", str(Path(path).resolve())]
    try:
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
    except Exception as exc:
        return {"status": "error", "ffmpeg_path": ffmpeg, "error": str(exc)}
    text = (completed.stderr or "") + "\n" + (completed.stdout or "")
    video_line = next((line.strip() for line in text.splitlines() if "Video:" in line), None)
    codec = None
    pixel_format = None
    if video_line:
        match = re.search(r"Video:\s*([^,]+),\s*([^,(\s]+)", video_line)
        if match:
            codec = match.group(1).strip()
            pixel_format = match.group(2).strip()
    lower = text.lower()
    transfer = None
    for token in ("smpte2084", "arib-std-b67", "hlg", "bt709", "bt2020"):
        if token in lower:
            transfer = token
            break
    return {
        "status": "parsed" if video_line else "unparsed",
        "ffmpeg_path": ffmpeg,
        "return_code": completed.returncode,
        "video_stream_line": video_line,
        "codec": codec,
        "pixel_format": pixel_format,
        "detected_color_token": transfer,
        "hdr_detected": any(token in lower for token in ("smpte2084", "arib-std-b67", "hlg", "bt2020")),
    }


def uniform_frame_indices(frame_count: int, sample_count: int) -> list[int]:
    if frame_count <= 0:
        raise ValueError("frame_count must be positive.")
    if sample_count <= 0:
        raise ValueError("sample_count must be positive.")
    count = min(frame_count, sample_count)
    values = np.linspace(0, frame_count - 1, count, dtype=int).tolist()
    return sorted(set(int(value) for value in values))


def read_frame(path: str | Path, frame_index: int) -> np.ndarray:
    video_path = Path(path)
    capture = _open_video(video_path)
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame = capture.read()
        if not ok or frame is None:
            raise RuntimeError(f"Could not read frame {frame_index} from {video_path}")
        return frame
    finally:
        capture.release()


def extract_sample_frames(
    video_path: str | Path,
    *,
    output_dir: str | Path,
    frame_indices: Iterable[int],
) -> list[dict[str, Any]]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    probe = probe_video_opencv(video_path)
    rows: list[dict[str, Any]] = []
    for frame_index in frame_indices:
        frame = read_frame(video_path, int(frame_index))
        path = output / f"frame_{int(frame_index):06d}.jpg"
        if not write_image(path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
            raise RuntimeError(f"Could not write sampled frame: {path}")
        rows.append(
            {
                "frame_index": int(frame_index),
                "timestamp_sec": round(int(frame_index) / probe.fps, 6),
                "path": str(path),
                "width": int(frame.shape[1]),
                "height": int(frame.shape[0]),
            }
        )
    return rows


def _resize_for_metric(frame: np.ndarray, max_dimension: int = 1280) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = min(1.0, float(max_dimension) / max(width, height))
    if scale >= 0.999:
        return frame
    return cv2.resize(
        frame,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def image_quality_metrics(frame: np.ndarray) -> dict[str, float]:
    resized = _resize_for_metric(frame)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return {
        "sharpness_laplacian_variance": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 6),
        "luminance_mean": round(float(np.mean(gray)), 6),
        "luminance_p05": round(float(np.percentile(gray, 5)), 6),
        "luminance_p95": round(float(np.percentile(gray, 95)), 6),
        "dark_fraction_lt16": round(float(np.mean(gray < 16)), 8),
        "bright_fraction_gt239": round(float(np.mean(gray > 239)), 8),
    }


def summarize_image_quality(sample_frames: Iterable[np.ndarray]) -> dict[str, Any]:
    metrics = [image_quality_metrics(frame) for frame in sample_frames]
    if not metrics:
        return {"sample_count": 0}
    keys = list(metrics[0])
    summary: dict[str, Any] = {"sample_count": len(metrics), "per_sample": metrics}
    for key in keys:
        values = [float(row[key]) for row in metrics]
        summary[key] = {
            "minimum": round(min(values), 6),
            "median": round(float(statistics.median(values)), 6),
            "maximum": round(max(values), 6),
        }
    return summary


def _estimate_affine_motion(frame_a: np.ndarray, frame_b: np.ndarray) -> dict[str, Any] | None:
    a = _resize_for_metric(frame_a, 1280)
    b = _resize_for_metric(frame_b, 1280)
    gray_a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=2500, fastThreshold=7)
    key_a, desc_a = orb.detectAndCompute(gray_a, None)
    key_b, desc_b = orb.detectAndCompute(gray_b, None)
    if desc_a is None or desc_b is None or len(key_a) < 20 or len(key_b) < 20:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    pairs = matcher.knnMatch(desc_a, desc_b, k=2)
    good = [first for first, second in pairs if first.distance < 0.75 * second.distance]
    if len(good) < 20:
        return None
    source = np.float32([key_a[item.queryIdx].pt for item in good])
    destination = np.float32([key_b[item.trainIdx].pt for item in good])
    matrix, inliers = cv2.estimateAffinePartial2D(
        source,
        destination,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=2000,
        confidence=0.99,
    )
    if matrix is None:
        return None
    tx = float(matrix[0, 2])
    ty = float(matrix[1, 2])
    translation = math.hypot(tx, ty)
    rotation = math.degrees(math.atan2(float(matrix[1, 0]), float(matrix[0, 0])))
    diagonal = math.hypot(a.shape[1], a.shape[0])
    inlier_count = int(inliers.sum()) if inliers is not None else 0
    return {
        "translation_px_at_1280max": round(translation, 6),
        "translation_ratio_of_diagonal": round(translation / diagonal, 9),
        "rotation_deg": round(rotation, 6),
        "good_matches": len(good),
        "inlier_matches": inlier_count,
        "inlier_ratio": round(inlier_count / max(1, len(good)), 6),
    }


def estimate_camera_motion(
    video_path: str | Path,
    *,
    fps: float,
    frame_count: int,
    interval_seconds: float = 0.5,
    max_pairs: int = 120,
) -> dict[str, Any]:
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive.")
    step = max(1, int(round(fps * interval_seconds)))
    indices = list(range(0, frame_count, step))[: max_pairs + 1]
    if len(indices) < 2:
        return {"status": "insufficient_frames", "successful_pairs": 0}
    motions: list[dict[str, Any]] = []
    previous = read_frame(video_path, indices[0])
    for frame_index in indices[1:]:
        current = read_frame(video_path, frame_index)
        result = _estimate_affine_motion(previous, current)
        if result is not None:
            result["to_frame_index"] = int(frame_index)
            motions.append(result)
        previous = current
    if not motions:
        return {
            "status": "insufficient_feature_matches",
            "attempted_pairs": len(indices) - 1,
            "successful_pairs": 0,
        }
    translations = np.asarray([item["translation_ratio_of_diagonal"] for item in motions])
    rotations = np.asarray([abs(item["rotation_deg"]) for item in motions])
    return {
        "status": "measured",
        "attempted_pairs": len(indices) - 1,
        "successful_pairs": len(motions),
        "interval_seconds": interval_seconds,
        "translation_ratio": {
            "median": round(float(np.median(translations)), 9),
            "p95": round(float(np.percentile(translations, 95)), 9),
            "maximum": round(float(np.max(translations)), 9),
        },
        "absolute_rotation_deg": {
            "median": round(float(np.median(rotations)), 6),
            "p95": round(float(np.percentile(rotations, 95)), 6),
            "maximum": round(float(np.max(rotations)), 6),
        },
        "pairs": motions,
        "caveat": (
            "Feature-based motion can be influenced by large moving crowds. Visual confirmation "
            "of the fixed camera is still required."
        ),
    }


def create_contact_sheet(
    frame_paths: Iterable[str | Path],
    *,
    output_path: str | Path,
    columns: int = 3,
    cell_width: int = 640,
) -> Path:
    paths = [Path(path) for path in frame_paths]
    if not paths:
        raise ValueError("At least one frame is required for a contact sheet.")
    images: list[np.ndarray] = []
    labels: list[str] = []
    for path in paths:
        payload = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        image = cv2.imdecode(payload, cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not decode sample image: {path}")
        images.append(image)
        labels.append(path.stem)
    cell_height = int(round(cell_width * images[0].shape[0] / images[0].shape[1]))
    rows = math.ceil(len(images) / columns)
    canvas = np.full((rows * (cell_height + 46), columns * cell_width, 3), 245, np.uint8)
    for index, (image, label) in enumerate(zip(images, labels, strict=True)):
        row, column = divmod(index, columns)
        resized = cv2.resize(image, (cell_width, cell_height), interpolation=cv2.INTER_AREA)
        y = row * (cell_height + 46)
        x = column * cell_width
        canvas[y : y + cell_height, x : x + cell_width] = resized
        cv2.rectangle(canvas, (x, y + cell_height), (x + cell_width, y + cell_height + 46), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            label,
            (x + 14, y + cell_height + 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    output = Path(output_path)
    if not write_image(output, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90]):
        raise RuntimeError(f"Could not save contact sheet: {output}")
    return output


def _status(level: str, message: str, **values: Any) -> dict[str, Any]:
    return {"status": level, "message": message, **values}


def evaluate_recording_standard(
    *,
    probe: VideoProbe,
    ffmpeg_info: dict[str, Any],
    image_quality: dict[str, Any],
    motion: dict[str, Any],
) -> dict[str, Any]:
    longest, shortest = max(probe.width, probe.height), min(probe.width, probe.height)
    if longest >= 3840 and shortest >= 2160:
        resolution = _status("pass", "4K-or-better resolution detected.")
    elif longest >= 1920 and shortest >= 1080:
        resolution = _status("warning", "Full HD detected; accepted for test use but below the 4K field standard.")
    else:
        resolution = _status("fail", "Resolution is below Full HD.")

    if 29.0 <= probe.fps <= 31.0:
        fps_status = _status("pass", "Frame rate is consistent with the 30 fps standard.")
    elif 23.0 <= probe.fps <= 61.0:
        fps_status = _status("warning", "Frame rate differs from the 30 fps field standard.")
    else:
        fps_status = _status("fail", "Frame rate is unsuitable for this workflow.")

    codec_text = " ".join(
        str(value or "")
        for value in (probe.fourcc, ffmpeg_info.get("codec"), ffmpeg_info.get("video_stream_line"))
    ).lower()
    if any(token in codec_text for token in ("h264", "avc1", "avc")):
        codec = _status("pass", "H.264/AVC detected.")
    elif any(token in codec_text for token in ("hevc", "h265", "hvc1", "hev1")):
        codec = _status("warning", "HEVC/H.265 detected; analyzable but not the approved H.264 capture standard.")
    else:
        codec = _status("warning", "Codec could not be confirmed as H.264.")

    hdr = (
        _status("warning", "HDR/wide-gamut metadata detected; SDR is preferred for stable processing.")
        if ffmpeg_info.get("hdr_detected")
        else _status("pass", "No HDR transfer metadata was detected.")
    )

    duration = probe.duration_sec or 0.0
    if 30.0 <= duration <= 60.0:
        duration_status = _status("pass", "Trial duration is within the 30-60 second target.")
    elif 10.0 <= duration <= 120.0:
        duration_status = _status("warning", "Trial duration is outside the preferred 30-60 second range.")
    else:
        duration_status = _status("fail", "Trial duration is too short or excessively long for the preflight gate.")

    median_sharpness = float(
        (image_quality.get("sharpness_laplacian_variance") or {}).get("median", 0.0)
    )
    sharpness = (
        _status("pass", "Sample sharpness is acceptable for preflight.", median=median_sharpness)
        if median_sharpness >= 50.0
        else _status("warning", "Low sharpness metric; visually inspect focus and motion blur.", median=median_sharpness)
    )

    dark = float((image_quality.get("dark_fraction_lt16") or {}).get("median", 0.0))
    bright = float((image_quality.get("bright_fraction_gt239") or {}).get("median", 0.0))
    exposure = (
        _status("warning", "Large dark or clipped-bright regions detected.", dark_fraction=dark, bright_fraction=bright)
        if max(dark, bright) > 0.20
        else _status("pass", "Exposure clipping is not dominant.", dark_fraction=dark, bright_fraction=bright)
    )

    if motion.get("status") != "measured":
        stability = _status("warning", "Automatic camera-motion estimation was inconclusive; visual review is required.")
    else:
        translation = float((motion.get("translation_ratio") or {}).get("p95", 1.0))
        rotation = float((motion.get("absolute_rotation_deg") or {}).get("p95", 999.0))
        if translation <= 0.0015 and rotation <= 0.15:
            stability = _status("pass", "Feature-based camera stability is consistent with a fixed view.", translation_ratio_p95=translation, rotation_deg_p95=rotation)
        elif translation <= 0.004 and rotation <= 0.40:
            stability = _status("warning", "Minor movement detected; inspect the contact sheet and mounting.", translation_ratio_p95=translation, rotation_deg_p95=rotation)
        else:
            stability = _status("warning", "Substantial apparent motion detected; the trial may not be suitable as a fixed-camera recording.", translation_ratio_p95=translation, rotation_deg_p95=rotation)

    checks = {
        "resolution": resolution,
        "fps": fps_status,
        "codec": codec,
        "sdr_hdr": hdr,
        "duration": duration_status,
        "sharpness": sharpness,
        "exposure": exposure,
        "camera_stability_automatic": stability,
    }
    states = [item["status"] for item in checks.values()]
    overall = "fail" if "fail" in states else "pass_with_warnings" if "warning" in states else "pass"
    return {
        "overall_status": overall,
        "checks": checks,
        "manual_review_required": [
            "Confirm the camera did not move or change zoom during recording.",
            "Confirm the full analysis area and ground boundaries are visible.",
            "Confirm faces will be blurred before external sharing.",
        ],
    }


def run_detection_diagnostics(
    *,
    sample_records: list[dict[str, Any]],
    detector: PersonDetector,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    all_heights: list[float] = []
    all_widths: list[float] = []
    confidences: list[float] = []
    for record in sample_records:
        payload = np.frombuffer(Path(record["path"]).read_bytes(), dtype=np.uint8)
        frame = cv2.imdecode(payload, cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"Could not decode sample frame: {record['path']}")
        started = time.perf_counter()
        detections = detector.predict(frame)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        heights = [max(0, item.y2 - item.y1) for item in detections]
        widths = [max(0, item.x2 - item.x1) for item in detections]
        all_heights.extend(heights)
        all_widths.extend(widths)
        confidences.extend(float(item.confidence) for item in detections)
        rows.append(
            {
                "frame_index": int(record["frame_index"]),
                "timestamp_sec": float(record["timestamp_sec"]),
                "detection_count": len(detections),
                "minimum_box_height_px": min(heights) if heights else None,
                "median_box_height_px": round(float(np.median(heights)), 3) if heights else None,
                "inference_ms": round(elapsed_ms, 3),
            }
        )

    if not all_heights:
        size_summary = {
            "status": "no_detections",
            "rating": "insufficient",
            "caveat": "No person detections were available for size diagnostics.",
        }
    else:
        height_array = np.asarray(all_heights, dtype=float)
        p10 = float(np.percentile(height_array, 10))
        rating = "favorable" if p10 >= 100.0 else "caution" if p10 >= 60.0 else "poor"
        size_summary = {
            "status": "measured",
            "rating": rating,
            "source_box_height_px": {
                "minimum": round(float(np.min(height_array)), 3),
                "p10": round(p10, 3),
                "median": round(float(np.median(height_array)), 3),
                "p90": round(float(np.percentile(height_array, 90)), 3),
                "maximum": round(float(np.max(height_array)), 3),
            },
            "height_bands": {
                "le_20": int(np.sum(height_array <= 20)),
                "21_40": int(np.sum((height_array > 20) & (height_array <= 40))),
                "41_60": int(np.sum((height_array > 40) & (height_array <= 60))),
                "61_100": int(np.sum((height_array > 60) & (height_array <= 100))),
                "gt_100": int(np.sum(height_array > 100)),
            },
            "caveat": (
                "Detected-box sizes are optimistic because undetected tiny people are absent. "
                "Use the manual far-person scale tool before accepting a camera position."
            ),
        }
    return {
        "model": getattr(detector, "model_info", {}),
        "sample_count": len(sample_records),
        "total_detections": len(all_heights),
        "per_frame": rows,
        "size_summary": size_summary,
        "confidence": {
            "minimum": round(min(confidences), 6) if confidences else None,
            "median": round(float(np.median(confidences)), 6) if confidences else None,
            "maximum": round(max(confidences), 6) if confidences else None,
        },
    }


def _write_detection_csv(path: Path, diagnostics: dict[str, Any]) -> None:
    rows = diagnostics.get("per_frame") or []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        fieldnames = [
            "frame_index",
            "timestamp_sec",
            "detection_count",
            "minimum_box_height_px",
            "median_box_height_px",
            "inference_ms",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_qc_markdown(report: dict[str, Any]) -> str:
    probe = report["video_probe"]
    standard = report["recording_standard"]
    lines = [
        "# V2.3 현장 시험영상 품질검사 보고서",
        "",
        f"- 전체 판정: **{standard['overall_status']}**",
        f"- 영상: `{report['input']['path']}`",
        f"- 해상도: {probe['width']}×{probe['height']}",
        f"- FPS: {probe['fps']}",
        f"- 길이: {probe.get('duration_sec')}초",
        f"- OpenCV FOURCC: `{probe['fourcc']}`",
        "",
        "## 촬영 표준 검사",
        "",
        "| 항목 | 판정 | 설명 |",
        "|---|---|---|",
    ]
    for name, item in standard["checks"].items():
        lines.append(f"| {name} | {item['status']} | {item['message']} |")
    detection = report.get("detection_diagnostics")
    if detection:
        size = detection.get("size_summary") or {}
        lines.extend(
            [
                "",
                "## 사람 크기 사전진단",
                "",
                f"- 표본 탐지 수: {detection.get('total_detections')}",
                f"- 잠정 판정: **{size.get('rating')}**",
                f"- 주의: {size.get('caveat')}",
            ]
        )
    lines.extend(
        [
            "",
            "## 해석 제한",
            "",
            "- 자동 흔들림 검사는 이동 군중의 영향을 받을 수 있으므로 Contact Sheet를 반드시 육안 확인한다.",
            "- Mixkit에서 동결한 YOLO11s·1280·0.15는 현장 사전진단용 기준선일 뿐이며, 장소별 정답으로 재검증해야 한다.",
            "- 공간보정과 지도 축척이 검증되기 전에는 사람/㎡를 산출하지 않는다.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_video_qc(
    *,
    video_path: str | Path,
    output_dir: str | Path,
    sample_count: int = 12,
    motion_interval_seconds: float = 0.5,
    detector: PersonDetector | None = None,
    model_path: str | Path = "models/yolo11s.pt",
    imgsz: int = 1280,
    confidence: float = 0.15,
    device: str = "auto",
) -> dict[str, Any]:
    video = Path(video_path).expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Trial video not found: {video}")
    output = Path(output_dir)
    sample_dir = output / "sample_frames"
    output.mkdir(parents=True, exist_ok=True)

    probe = probe_video_opencv(video)
    indices = uniform_frame_indices(probe.frame_count, sample_count)
    records = extract_sample_frames(video, output_dir=sample_dir, frame_indices=indices)
    frame_arrays = []
    for record in records:
        payload = np.frombuffer(Path(record["path"]).read_bytes(), dtype=np.uint8)
        decoded = cv2.imdecode(payload, cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError(f"Could not decode {record['path']}")
        frame_arrays.append(decoded)
    quality = summarize_image_quality(frame_arrays)
    motion = estimate_camera_motion(
        video,
        fps=probe.fps,
        frame_count=probe.frame_count,
        interval_seconds=motion_interval_seconds,
    )
    ffmpeg_info = inspect_ffmpeg_stream(video)
    standard = evaluate_recording_standard(
        probe=probe,
        ffmpeg_info=ffmpeg_info,
        image_quality=quality,
        motion=motion,
    )
    contact_sheet = create_contact_sheet(
        [record["path"] for record in records],
        output_path=output / "contact_sheet.jpg",
    )

    active_detector = detector
    if active_detector is None and model_path:
        active_detector = UltralyticsPersonDetector(
            model_path,
            conf=confidence,
            imgsz=imgsz,
            device=device,
        )
    detection_diagnostics = (
        run_detection_diagnostics(sample_records=records, detector=active_detector)
        if active_detector is not None
        else None
    )
    if detection_diagnostics:
        _write_detection_csv(output / "sample_detection_summary.csv", detection_diagnostics)

    report = {
        "schema_version": "2.3-video-qc-1.0",
        "status": "success",
        "created_at_utc": utc_now_iso(),
        "input": {
            "path": str(video),
            "size_bytes": video.stat().st_size,
            "sha256": sha256_file(video),
        },
        "video_probe": probe.as_dict(),
        "ffmpeg_stream": ffmpeg_info,
        "sample_frames": records,
        "image_quality": quality,
        "camera_motion": motion,
        "recording_standard": standard,
        "detection_diagnostics": detection_diagnostics,
        "runtime": collect_runtime_info(),
        "artifacts": {
            "contact_sheet": str(contact_sheet),
            "sample_frame_directory": str(sample_dir),
            "detection_summary_csv": (
                str(output / "sample_detection_summary.csv") if detection_diagnostics else None
            ),
        },
    }
    write_json(output / "video_qc.json", report)
    (output / "video_qc_report.md").write_text(build_qc_markdown(report), encoding="utf-8")
    return report
