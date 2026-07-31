"""Person-detector abstraction and Ultralytics YOLO implementation."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from .performance import summarize_durations_ms


@dataclass(frozen=True, slots=True)
class Detection:
    """One person detection in source-frame pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    class_id: int = 0

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Ground-contact proxy used for ROI assignment and future projection."""
        return ((self.x1 + self.x2) / 2.0, float(self.y2))

    def clipped(self, width: int, height: int) -> "Detection":
        """Clamp the box to valid frame coordinates and normalize corner order."""
        if width < 1 or height < 1:
            raise ValueError("width and height must be positive.")
        x1 = min(max(int(self.x1), 0), width - 1)
        y1 = min(max(int(self.y1), 0), height - 1)
        x2 = min(max(int(self.x2), 0), width - 1)
        y2 = min(max(int(self.y2), 0), height - 1)
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        return Detection(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            confidence=float(self.confidence),
            class_id=int(self.class_id),
        )


class PersonDetector(Protocol):
    """Minimal detector contract used by the processor and regression tests."""

    @property
    def model_info(self) -> dict[str, Any]:
        ...

    def predict(self, frame: np.ndarray) -> list[Detection]:
        ...


def _sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        while chunk := file_obj.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_names(names: Any) -> Mapping[int, str]:
    if isinstance(names, Mapping):
        return {int(key): str(value) for key, value in names.items()}
    if isinstance(names, Sequence) and not isinstance(names, (str, bytes)):
        return {index: str(value) for index, value in enumerate(names)}
    return {}


def _resolve_person_class_id(names: Any) -> int:
    for class_id, class_name in _normalize_names(names).items():
        if class_name.strip().lower() == "person":
            return class_id
    raise ValueError("The selected model does not expose a class named 'person'.")


def _resolve_model_reference(model_path: str | Path) -> tuple[str, Path | None]:
    """Prefer local project model files before allowing a model-name lookup."""
    raw = Path(model_path).expanduser()
    project_root = Path(__file__).resolve().parents[1]
    candidates = [raw]
    if not raw.is_absolute():
        candidates.extend(
            [
                Path.cwd() / raw,
                project_root / raw,
                project_root / "models" / raw.name,
            ]
        )

    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file():
            return str(resolved), resolved
    return str(model_path), None


def _is_cuda_request(device: str) -> bool:
    normalized = device.strip().lower()
    if normalized.startswith("cuda"):
        return True
    if normalized and all(part.strip().isdigit() for part in normalized.split(",")):
        return True
    return False


class UltralyticsPersonDetector:
    """Ultralytics YOLO detector configured to emit only the person class."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        conf: float = 0.35,
        imgsz: int = 640,
        device: str | None = "auto",
    ) -> None:
        if not (0.0 < conf <= 1.0):
            raise ValueError("conf must be in (0, 1].")
        if imgsz < 32:
            raise ValueError("imgsz must be >= 32.")

        try:
            import torch
            import ultralytics
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - runtime dependent
            raise RuntimeError(
                "Ultralytics is not installed. Install a compatible PyTorch build and "
                "then install the project requirements."
            ) from exc

        requested_device = "auto" if device is None else str(device).strip()
        if requested_device.lower() in {"", "auto"}:
            resolved_device = "0" if torch.cuda.is_available() else "cpu"
        else:
            resolved_device = requested_device

        if _is_cuda_request(resolved_device) and not torch.cuda.is_available():
            raise RuntimeError(
                f"GPU device '{resolved_device}' was requested, but CUDA is unavailable. "
                "Use --device cpu or install a CUDA-enabled PyTorch build."
            )
        if resolved_device.lower() == "mps":
            mps_available = bool(
                getattr(torch.backends, "mps", None)
                and torch.backends.mps.is_available()
            )
            if not mps_available:
                raise RuntimeError(
                    "MPS was requested, but torch.backends.mps.is_available() is False."
                )

        model_reference, model_file = _resolve_model_reference(model_path)
        self._model_argument = str(model_path)
        self._model_reference = model_reference
        self._model_file = model_file
        self._conf = float(conf)
        self._imgsz = int(imgsz)
        self._device = resolved_device
        self._torch = torch
        self._ultralytics_version = getattr(ultralytics, "__version__", "unknown")

        # A non-existent bare model name may trigger an Ultralytics download. The CLI
        # defaults to a bundled local checkpoint to avoid that ambiguity.
        model_load_started = time.perf_counter()
        self._model = YOLO(self._model_reference)
        self._model_load_seconds = time.perf_counter() - model_load_started
        self._person_class_id = _resolve_person_class_id(getattr(self._model, "names", {}))
        self._model_info = self._build_model_info()

    def _cuda_device_index(self) -> int | None:
        if not _is_cuda_request(self._device):
            return None
        try:
            normalized = self._device.lower()
            if normalized.startswith("cuda:"):
                return int(normalized.split(":", maxsplit=1)[1])
            return int(normalized.split(",", maxsplit=1)[0])
        except Exception:
            return 0

    def _synchronize(self) -> None:
        index = self._cuda_device_index()
        if index is None:
            return
        try:
            self._torch.cuda.synchronize(index)
        except Exception:
            return

    def _build_model_info(self) -> dict[str, Any]:
        cuda_available = bool(self._torch.cuda.is_available())
        gpu_name = None
        index = self._cuda_device_index()
        if cuda_available and index is not None:
            try:
                gpu_name = self._torch.cuda.get_device_name(index)
            except Exception:
                gpu_name = None

        return {
            "backend": "ultralytics_yolo",
            "model_argument": self._model_argument,
            "resolved_model_reference": self._model_reference,
            "model_file": str(self._model_file) if self._model_file else None,
            "model_sha256": _sha256(self._model_file) if self._model_file else None,
            "model_load_seconds": round(self._model_load_seconds, 6),
            "person_class_id": self._person_class_id,
            "confidence_threshold": self._conf,
            "inference_image_size": self._imgsz,
            "resolved_device": self._device,
            "cuda_device_index": index,
            "cuda_available": cuda_available,
            "gpu_name": gpu_name,
            "torch_version": getattr(self._torch, "__version__", "unknown"),
            "ultralytics_version": self._ultralytics_version,
        }

    @property
    def model_info(self) -> dict[str, Any]:
        return dict(self._model_info)

    def warmup(self, frame: np.ndarray, *, iterations: int = 3) -> dict[str, Any]:
        """Run uncounted predictions before benchmark timing begins."""
        if iterations < 0:
            raise ValueError("warmup iterations must be >= 0.")
        if iterations == 0:
            return {
                "status": "disabled",
                "requested_iterations": 0,
                "completed_iterations": 0,
                "timing_ms": summarize_durations_ms([]),
            }

        durations_ms: list[float] = []
        for _ in range(iterations):
            self._synchronize()
            started = time.perf_counter()
            self.predict(frame)
            self._synchronize()
            durations_ms.append((time.perf_counter() - started) * 1000.0)
        return {
            "status": "success",
            "requested_iterations": iterations,
            "completed_iterations": len(durations_ms),
            "timing_ms": summarize_durations_ms(durations_ms),
        }

    def predict(self, frame: np.ndarray) -> list[Detection]:
        result = self._model.predict(
            source=frame,
            imgsz=self._imgsz,
            conf=self._conf,
            classes=[self._person_class_id],
            verbose=False,
            device=self._device,
        )[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        xyxy = result.boxes.xyxy.detach().cpu().numpy()
        confidences = result.boxes.conf.detach().cpu().numpy()
        if result.boxes.cls is not None:
            class_ids = result.boxes.cls.detach().cpu().numpy().astype(int)
        else:
            class_ids = np.full(len(xyxy), self._person_class_id, dtype=int)

        height, width = frame.shape[:2]
        detections: list[Detection] = []
        for coords, score, class_id in zip(xyxy, confidences, class_ids, strict=True):
            x1, y1, x2, y2 = (int(round(float(value))) for value in coords.tolist())
            detections.append(
                Detection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    confidence=float(score),
                    class_id=int(class_id),
                ).clipped(width, height)
            )
        return detections
