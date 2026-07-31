"""Core modules for the ROI-based people counting system."""

from .detector import Detection, PersonDetector, UltralyticsPersonDetector
from .experiment_utils import build_experiment_id, create_unique_directory
from .roi_manager import ROIConfig, ROIManager, ROIRegion, load_roi_config, save_roi_config
from .video_processor import count_people_in_video

__all__ = [
    "Detection",
    "PersonDetector",
    "UltralyticsPersonDetector",
    "ROIConfig",
    "ROIManager",
    "ROIRegion",
    "load_roi_config",
    "save_roi_config",
    "build_experiment_id",
    "create_unique_directory",
    "count_people_in_video",
]
