"""
YOLOv8 Road Damage Detector
───────────────────────────
3 classes: pothole · crack · damage
Features: NMS optimization, confidence scoring, risk levels,
          batch processing, GPU/CPU support.
"""
import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple
import time

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import detection_config, get_logger

logger = get_logger("detection.detector")


# Class definitions
CLASS_NAMES = detection_config.class_names

# Risk levels based on confidence and class
RISK_THRESHOLDS = detection_config.risk_thresholds

# Risk colour map (BGR)
RISK_COLORS = {
    "high":   (0, 0, 255),     # red
    "medium": (0, 165, 255),   # orange
    "low":    (0, 255, 0),     # green
}


@dataclass
class Detection:
    """A single detection result with class info, bbox, confidence and risk."""
    class_id: int
    class_name: str
    confidence: float
    bbox: List[float]       # [x1, y1, x2, y2]
    risk_level: str         # "high", "medium", "low"
    area: float = 0.0       # bbox area in pixels


def calculate_risk(class_name: str, confidence: float) -> str:
    """Calculate risk level based on class and confidence score.

    Args:
        class_name: The detected damage class (pothole, crack, damage).
        confidence: Detection confidence score [0, 1].

    Returns:
        Risk level string: "high", "medium", or "low".
    """
    thresholds = RISK_THRESHOLDS.get(class_name, {"high": 0.8, "medium": 0.5})
    if confidence >= thresholds["high"]:
        return "high"
    elif confidence >= thresholds["medium"]:
        return "medium"
    return "low"


def compute_bbox_area(bbox: List[float]) -> float:
    """Compute the area (in pixels) of a bounding box [x1, y1, x2, y2]."""
    return max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])


class DamageDetector:
    """YOLOv8-based road damage detector with NMS, confidence scoring,
    risk levels, batch processing, and GPU/CPU support."""

    def __init__(
        self,
        model_path: str = None,
        conf_threshold: float = None,
        iou_threshold: float = None,
        device: str = None,
    ):
        self.conf_threshold = conf_threshold or detection_config.conf_threshold
        self.iou_threshold = iou_threshold or detection_config.iou_threshold
        self.device = device if device is not None else detection_config.device
        self.model = None
        self._inference_times: List[float] = []

        model_path = model_path or detection_config.model_path

        if ULTRALYTICS_AVAILABLE:
            try:
                self.model = YOLO(model_path)
                if self.device:
                    self.model.to(self.device)
                logger.info(
                    "DamageDetector initialised — model=%s  conf=%.2f  iou=%.2f  device=%s",
                    model_path, self.conf_threshold, self.iou_threshold,
                    self.device or "auto",
                )
            except Exception as e:
                logger.warning("Could not load model '%s': %s", model_path, e)
        else:
            logger.warning("ultralytics not installed — detector will return empty results")

    # ──────────────────────────────────────────────────────────────
    # Single-image detection
    # ──────────────────────────────────────────────────────────────
    def detect(self, image: np.ndarray) -> List[Detection]:
        """Run detection on a BGR image.

        Applies YOLOv8 inference with built-in NMS (iou_threshold) and
        returns structured Detection objects with risk levels.

        Filters applied to reduce false positives:
          1. Road ROI — only keep detections whose center is in the lower
             portion of the frame (road surface area).
          2. Min bbox area — discard tiny detections (signs, text, etc.).
          3. Max bbox ratio — discard oversized boxes (cars, buildings).
        """
        if self.model is None or image is None:
            return []

        img_h, img_w = image.shape[:2]
        img_area = img_h * img_w
        roi_y_min = int(img_h * detection_config.road_roi_top)
        min_area = detection_config.min_bbox_area
        max_area = img_area * detection_config.max_bbox_ratio

        t0 = time.perf_counter()
        results = self.model(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,   # NMS optimization
            verbose=False,
            device=self.device if self.device else None,
        )
        elapsed = time.perf_counter() - t0
        self._inference_times.append(elapsed)

        detections: List[Detection] = []
        filtered_count = 0
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_id = int(box.cls[0].item())
                conf   = float(box.conf[0].item())
                xyxy   = box.xyxy[0].tolist()
                cls_name = CLASS_NAMES.get(cls_id, "damage")
                area = compute_bbox_area(xyxy)

                # ── Filter 1: bbox center must be in road ROI (lower part) ──
                center_y = (xyxy[1] + xyxy[3]) / 2
                if center_y < roi_y_min:
                    filtered_count += 1
                    continue

                # ── Filter 2: ignore tiny detections (signs, text, etc.) ──
                if area < min_area:
                    filtered_count += 1
                    continue

                # ── Filter 3: reject oversized boxes (cars, buildings) ──
                if area > max_area:
                    filtered_count += 1
                    continue

                risk = calculate_risk(cls_name, conf)
                detections.append(Detection(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=round(conf, 4),
                    bbox=xyxy,
                    risk_level=risk,
                    area=round(area, 1),
                ))

        logger.debug(
            "Detected %d objects in %.3fs (%.1f FPS) — filtered %d false positives",
            len(detections), elapsed, 1.0 / max(elapsed, 1e-9), filtered_count,
        )
        return detections

    # ──────────────────────────────────────────────────────────────
    # Batch detection
    # ──────────────────────────────────────────────────────────────
    def detect_batch(self, images: List[np.ndarray]) -> List[List[Detection]]:
        """Run detection on a list of images (batch processing).

        Returns a list of detection lists, one per input image.
        """
        if not images:
            return []
        return [self.detect(img) for img in images]

    # ──────────────────────────────────────────────────────────────
    # Annotation
    # ──────────────────────────────────────────────────────────────
    def annotate(self, image: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """Draw bounding boxes, labels, confidence scores, and risk levels on image."""
        out = image.copy()
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            color = RISK_COLORS.get(det.risk_level, (255, 255, 255))
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            label = f"{det.class_name} {det.confidence:.2f} [{det.risk_level}]"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
            cv2.putText(out, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        # Summary HUD
        if detections:
            high_ct = sum(1 for d in detections if d.risk_level == "high")
            med_ct = sum(1 for d in detections if d.risk_level == "medium")
            low_ct = sum(1 for d in detections if d.risk_level == "low")
            summary = f"Detections: {len(detections)} | H:{high_ct} M:{med_ct} L:{low_ct}"
            cv2.putText(out, summary, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return out

    # ──────────────────────────────────────────────────────────────
    # Performance stats
    # ──────────────────────────────────────────────────────────────
    @property
    def avg_inference_ms(self) -> float:
        """Average inference time in milliseconds."""
        if not self._inference_times:
            return 0.0
        return (sum(self._inference_times) / len(self._inference_times)) * 1000

    @property
    def avg_fps(self) -> float:
        """Average frames per second."""
        avg_s = self.avg_inference_ms / 1000.0
        return 1.0 / max(avg_s, 1e-9) if avg_s > 0 else 0.0

    def get_stats(self) -> dict:
        """Return performance statistics dictionary."""
        return {
            "total_inferences": len(self._inference_times),
            "avg_inference_ms": round(self.avg_inference_ms, 2),
            "avg_fps": round(self.avg_fps, 1),
            "model_loaded": self.model is not None,
            "device": self.device or "auto",
        }
