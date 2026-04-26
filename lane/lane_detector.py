"""
Advanced Lane Detector
──────────────────────
Traditional CV pipeline: Canny + Hough Transform
Features: ROI masking, temporal smoothing (EMA, no buffering),
          parallel lane enforcement, confidence scoring.
"""
import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple
import time

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import lane_config, get_logger

logger = get_logger("lane.lane_detector")


@dataclass
class LaneResult:
    """Structured result from lane detection."""
    left_line:  Optional[Tuple[int, int, int, int]]   # (x1, y1, x2, y2)
    right_line: Optional[Tuple[int, int, int, int]]
    confidence: float       # 0.0 – 1.0 based on line count & quality
    parallel:   bool        # True if both lanes are roughly parallel
    curvature:  float = 0.0  # estimated curvature (0 = straight)
    lane_width: float = 0.0  # estimated lane width in pixels


class LaneDetector:
    """Advanced lane detector using Canny + Hough with ROI masking,
    temporal smoothing, and parallel lane enforcement."""

    def __init__(
        self,
        smoothing_window: int = None,
        roi_top_ratio: float = None,
    ):
        self._smoothing_window = smoothing_window or lane_config.smoothing_window
        self._roi_top_ratio = roi_top_ratio or lane_config.roi_top_ratio

        # Temporal smoothing state (single-step EMA, no queue buffering)
        self._prev_left:  Optional[np.ndarray] = None
        self._prev_right: Optional[np.ndarray] = None
        self._alpha = lane_config.ema_alpha   # EMA weight for current frame

        # Performance tracking
        self._inference_times: List[float] = []
        self._detection_count = 0
        self._successful_detections = 0

        logger.info(
            "LaneDetector initialised — roi_top=%.2f  alpha=%.2f",
            self._roi_top_ratio, self._alpha,
        )

    # ------------------------------------------------------------------
    # ROI Masking
    # ------------------------------------------------------------------
    def _roi_mask(self, edges: np.ndarray) -> np.ndarray:
        """Apply a trapezoidal ROI mask to focus on the road region."""
        h, w = edges.shape
        top_y = int(h * self._roi_top_ratio)
        polygon = np.array([[
            (int(w * 0.05), h),
            (int(w * 0.45), top_y),
            (int(w * 0.55), top_y),
            (int(w * 0.95), h),
        ]], dtype=np.int32)
        mask = np.zeros_like(edges)
        cv2.fillPoly(mask, polygon, 255)
        return cv2.bitwise_and(edges, mask)

    # ------------------------------------------------------------------
    # Pre-processing with adaptive parameters
    # ------------------------------------------------------------------
    @staticmethod
    def _preprocess(frame: np.ndarray) -> np.ndarray:
        """Convert to grayscale, apply CLAHE for contrast, then blur + Canny."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # CLAHE for better contrast in varying lighting conditions
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        blur = cv2.GaussianBlur(enhanced, (5, 5), 0)
        edges = cv2.Canny(blur, lane_config.canny_low, lane_config.canny_high)
        return edges

    # ------------------------------------------------------------------
    # Line fitting
    # ------------------------------------------------------------------
    @staticmethod
    def _fit_line(lines: np.ndarray, h: int) -> Optional[np.ndarray]:
        """Fit a single averaged line from multiple Hough segments."""
        if lines is None or len(lines) == 0:
            return None
        xs, ys = [], []
        for x1, y1, x2, y2 in lines[:, 0]:
            xs += [x1, x2]
            ys += [y1, y2]
        if len(xs) < 2:
            return None
        poly = np.polyfit(ys, xs, 1)   # x = m*y + b  (avoids vertical-slope issues)
        y1_fit = h
        y2_fit = int(h * 0.6)
        x1_fit = int(np.polyval(poly, y1_fit))
        x2_fit = int(np.polyval(poly, y2_fit))
        return np.array([x1_fit, y1_fit, x2_fit, y2_fit])

    # ------------------------------------------------------------------
    # Temporal smoothing (no queue buffering — single EMA step)
    # ------------------------------------------------------------------
    def _smooth(self, current: Optional[np.ndarray], prev: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if current is None:
            return prev        # fall back to previous frame
        if prev is None:
            return current
        return (self._alpha * current + (1 - self._alpha) * prev).astype(int)

    # ------------------------------------------------------------------
    # Parallel lane enforcement
    # ------------------------------------------------------------------
    @staticmethod
    def _are_parallel(left: np.ndarray, right: np.ndarray, angle_tol: float = None) -> bool:
        """Return True if left and right lanes have similar angles (± angle_tol degrees)."""
        if angle_tol is None:
            angle_tol = lane_config.parallel_angle_tolerance

        def angle(line):
            x1, y1, x2, y2 = line
            return np.degrees(np.arctan2(y2 - y1, x2 - x1))
        return abs(angle(left) - angle(right)) < angle_tol

    # ------------------------------------------------------------------
    # Lane width estimation
    # ------------------------------------------------------------------
    @staticmethod
    def _estimate_lane_width(left: np.ndarray, right: np.ndarray) -> float:
        """Estimate lane width at the bottom of the image."""
        return abs(right[0] - left[0])

    # ------------------------------------------------------------------
    # Curvature estimation
    # ------------------------------------------------------------------
    @staticmethod
    def _estimate_curvature(left: Optional[np.ndarray], right: Optional[np.ndarray]) -> float:
        """Estimate road curvature from detected lane lines.
        Returns 0 for straight, positive for right curve, negative for left.
        """
        if left is None or right is None:
            return 0.0
        # Simple curvature: midpoint offset from image center would need image width
        # Here we use angle difference as a proxy
        def slope(line):
            x1, y1, x2, y2 = line
            dx = x2 - x1
            if abs(dx) < 1:
                return 0.0
            return (y2 - y1) / dx
        return round(slope(left) + slope(right), 3)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def detect_lanes(self, frame: np.ndarray) -> LaneResult:
        """Detect lanes in a BGR frame and return a structured LaneResult."""
        t0 = time.perf_counter()
        h, w = frame.shape[:2]

        # Pre-processing with CLAHE enhancement
        edges = self._preprocess(frame)

        # ROI masking
        masked = self._roi_mask(edges)

        # Hough transform
        raw_lines = cv2.HoughLinesP(
            masked, 1, np.pi / 180,
            threshold=lane_config.hough_threshold,
            minLineLength=lane_config.min_line_length,
            maxLineGap=lane_config.max_line_gap,
        )

        # Separate left / right lines by slope
        left_segs, right_segs = [], []
        if raw_lines is not None:
            for line in raw_lines:
                x1, y1, x2, y2 = line[0]
                if x2 == x1:
                    continue
                slope = (y2 - y1) / (x2 - x1)
                if slope < -lane_config.slope_threshold:        # negative slope → left lane
                    left_segs.append(line)
                elif slope > lane_config.slope_threshold:       # positive slope → right lane
                    right_segs.append(line)

        left_segs_arr  = np.array(left_segs)  if left_segs  else None
        right_segs_arr = np.array(right_segs) if right_segs else None

        left_raw  = self._fit_line(left_segs_arr,  h)
        right_raw = self._fit_line(right_segs_arr, h)

        # Temporal smoothing
        left_smooth  = self._smooth(left_raw,  self._prev_left)
        right_smooth = self._smooth(right_raw, self._prev_right)
        self._prev_left  = left_smooth
        self._prev_right = right_smooth

        # Parallel enforcement
        parallel = False
        if left_smooth is not None and right_smooth is not None:
            parallel = self._are_parallel(left_smooth, right_smooth)

        # Confidence: fraction of sides detected, boosted if parallel
        n_detected = sum([left_smooth is not None, right_smooth is not None])
        confidence = n_detected / 2.0
        if parallel and confidence == 1.0:
            confidence = min(1.0, confidence + 0.1)  # slight boost for parallel

        # Lane width
        lane_width = 0.0
        if left_smooth is not None and right_smooth is not None:
            lane_width = self._estimate_lane_width(left_smooth, right_smooth)

        # Curvature
        curvature = self._estimate_curvature(left_smooth, right_smooth)

        # Performance tracking
        elapsed = time.perf_counter() - t0
        self._inference_times.append(elapsed)
        self._detection_count += 1
        if n_detected > 0:
            self._successful_detections += 1

        logger.debug(
            "Lane detection: conf=%.2f  parallel=%s  width=%.0f  time=%.3fs",
            confidence, parallel, lane_width, elapsed,
        )

        return LaneResult(
            left_line  = tuple(left_smooth.tolist())  if left_smooth  is not None else None,
            right_line = tuple(right_smooth.tolist()) if right_smooth is not None else None,
            confidence = confidence,
            parallel   = parallel,
            curvature  = curvature,
            lane_width = lane_width,
        )

    def draw_lanes(self, frame: np.ndarray, result: LaneResult) -> np.ndarray:
        """Draw detected lanes and ROI overlay on the frame."""
        out = frame.copy()
        color_ok   = (0, 230, 0)
        color_warn = (0, 165, 255)
        color = color_ok if result.parallel else color_warn

        if result.left_line:
            x1, y1, x2, y2 = result.left_line
            cv2.line(out, (x1, y1), (x2, y2), color, 4)
        if result.right_line:
            x1, y1, x2, y2 = result.right_line
            cv2.line(out, (x1, y1), (x2, y2), color, 4)

        # Filled lane polygon
        if result.left_line and result.right_line:
            lx1, ly1, lx2, ly2 = result.left_line
            rx1, ry1, rx2, ry2 = result.right_line
            pts = np.array([[lx1, ly1], [lx2, ly2], [rx2, ry2], [rx1, ry1]], np.int32)
            overlay = out.copy()
            cv2.fillPoly(overlay, [pts], (0, 200, 0))
            cv2.addWeighted(overlay, 0.25, out, 0.75, 0, out)

        # HUD text
        conf_txt = f"Lane confidence: {result.confidence:.0%}"
        par_txt  = "Parallel: YES" if result.parallel else "Parallel: NO"
        cv2.putText(out, conf_txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(out, par_txt,  (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        if result.lane_width > 0:
            cv2.putText(out, f"Width: {result.lane_width:.0f}px", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return out

    # ------------------------------------------------------------------
    # Performance stats
    # ------------------------------------------------------------------
    @property
    def accuracy(self) -> float:
        """Detection accuracy: ratio of successful detections to total."""
        if self._detection_count == 0:
            return 0.0
        return self._successful_detections / self._detection_count

    def get_stats(self) -> dict:
        """Return performance statistics dictionary."""
        avg_ms = 0.0
        if self._inference_times:
            avg_ms = (sum(self._inference_times) / len(self._inference_times)) * 1000
        return {
            "total_frames": self._detection_count,
            "successful_detections": self._successful_detections,
            "accuracy": round(self.accuracy, 4),
            "avg_inference_ms": round(avg_ms, 2),
        }

    def reset_stats(self):
        """Reset performance counters."""
        self._inference_times.clear()
        self._detection_count = 0
        self._successful_detections = 0
        self._prev_left = None
        self._prev_right = None
