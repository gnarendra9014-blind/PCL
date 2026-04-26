"""
Centralized configuration for Road Safety AI.

All tunable parameters, model paths, and environment settings
are defined here to keep the codebase clean and consistent.
"""
import os
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, Optional


# ──────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = PROJECT_ROOT / "uploads"
RESULT_DIR = PROJECT_ROOT / "results"
MODEL_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
LOG_DIR = PROJECT_ROOT / "logs"

for _d in [UPLOAD_DIR, RESULT_DIR, MODEL_DIR, DATA_DIR, LOG_DIR]:
    _d.mkdir(exist_ok=True)


# ──────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s | %(name)-20s | %(levelname)-7s | %(message)s"
LOG_DATE_FMT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str) -> logging.Logger:
    """Return a consistently configured logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
        # Console handler
        ch = logging.StreamHandler()
        ch.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FMT))
        logger.addHandler(ch)
        # File handler
        fh = logging.FileHandler(LOG_DIR / "app.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FMT))
        logger.addHandler(fh)
    return logger


# ──────────────────────────────────────────────────────────────────
# Detection config
# ──────────────────────────────────────────────────────────────────
@dataclass
class DetectionConfig:
    model_path: str = os.getenv("YOLO_MODEL_PATH", "runs/detect/runs/train/road_safety_model/weights/best.pt")
    conf_threshold: float = float(os.getenv("CONF_THRESHOLD", "0.50"))
    iou_threshold: float = float(os.getenv("IOU_THRESHOLD", "0.45"))
    min_bbox_area: int = int(os.getenv("MIN_BBOX_AREA", "300"))
    road_roi_top: float = float(os.getenv("ROAD_ROI_TOP", "0.10"))     # ignore top 10% only (sky)
    max_bbox_ratio: float = float(os.getenv("MAX_BBOX_RATIO", "0.25")) # reject if bbox > 25% of image
    img_size: int = int(os.getenv("IMG_SIZE", "640"))
    device: str = os.getenv("DEVICE", "")  # "" = auto (GPU if available)
    half_precision: bool = os.getenv("HALF_PRECISION", "false").lower() == "true"
    max_detections: int = int(os.getenv("MAX_DETECTIONS", "100"))

    # 3 classes: pothole, crack, damage
    class_names: Dict[int, str] = field(default_factory=lambda: {
        0: "pothole",
        1: "crack",
        2: "damage",
    })

    # Risk thresholds per class
    risk_thresholds: Dict[str, Dict[str, float]] = field(default_factory=lambda: {
        "pothole": {"high": 0.8, "medium": 0.5},
        "crack":   {"high": 0.75, "medium": 0.45},
        "damage":  {"high": 0.7, "medium": 0.4},
    })


# ──────────────────────────────────────────────────────────────────
# Lane detection config
# ──────────────────────────────────────────────────────────────────
@dataclass
class LaneConfig:
    smoothing_window: int = 1
    roi_top_ratio: float = 0.55
    ema_alpha: float = 0.4
    canny_low: int = 50
    canny_high: int = 150
    hough_threshold: int = 50
    min_line_length: int = 60
    max_line_gap: int = 120
    slope_threshold: float = 0.3
    parallel_angle_tolerance: float = 15.0


# ──────────────────────────────────────────────────────────────────
# Training config
# ──────────────────────────────────────────────────────────────────
@dataclass
class TrainingConfig:
    # Model
    base_model: str = "yolov8n.pt"
    img_size: int = 640
    batch_size: int = 16
    epochs: int = 100
    patience: int = 20  # early stopping

    # Learning rate
    lr0: float = 0.01
    lrf: float = 0.01     # final LR fraction
    warmup_epochs: float = 3.0
    warmup_momentum: float = 0.8
    weight_decay: float = 0.0005

    # Optimizer
    optimizer: str = "SGD"  # SGD, Adam, AdamW
    momentum: float = 0.937
    cos_lr: bool = True  # cosine LR scheduler

    # Augmentation
    augment: bool = True
    hsv_h: float = 0.015   # hue shift
    hsv_s: float = 0.7     # saturation shift
    hsv_v: float = 0.4     # value/brightness shift
    degrees: float = 10.0  # rotation ±degrees
    translate: float = 0.1
    scale: float = 0.5
    shear: float = 2.0
    flipud: float = 0.0    # vertical flip prob
    fliplr: float = 0.5    # horizontal flip prob
    mosaic: float = 1.0    # mosaic augmentation prob
    mixup: float = 0.1     # mixup augmentation prob
    copy_paste: float = 0.1

    # Output
    project: str = "runs/train"
    name: str = "road_safety_model"
    exist_ok: bool = True
    save_period: int = 10  # save checkpoint every N epochs
    plots: bool = True
    val: bool = True


# ──────────────────────────────────────────────────────────────────
# API config
# ──────────────────────────────────────────────────────────────────
@dataclass
class APIConfig:
    host: str = os.getenv("API_HOST", "0.0.0.0")
    port: int = int(os.getenv("API_PORT", "8000"))
    workers: int = int(os.getenv("API_WORKERS", "1"))
    max_upload_size_mb: int = 100
    allowed_image_types: tuple = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")
    allowed_video_types: tuple = (".mp4", ".avi", ".mov", ".mkv")


# ──────────────────────────────────────────────────────────────────
# Singleton instances
# ──────────────────────────────────────────────────────────────────
detection_config = DetectionConfig()
lane_config = LaneConfig()
training_config = TrainingConfig()
api_config = APIConfig()
