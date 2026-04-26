"""
Performance Metrics & Evaluation Module
────────────────────────────────────────
Computes mAP, precision, recall, F1, and lane detection accuracy
from evaluation data. Used by train.py and the API's /metrics endpoint.
"""
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import get_logger

logger = get_logger("utils.metrics")


@dataclass
class EvalMetrics:
    """Container for evaluation metrics."""
    precision: float
    recall: float
    f1_score: float
    mAP50: float
    mAP50_95: float
    per_class_ap: Dict[str, float]
    total_predictions: int
    total_ground_truths: int


def compute_iou(box1: List[float], box2: List[float]) -> float:
    """Compute Intersection over Union between two [x1, y1, x2, y2] boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    union = area1 + area2 - inter

    return inter / max(union, 1e-6)


def compute_precision_recall(
    predictions: List[Dict],
    ground_truths: List[Dict],
    iou_threshold: float = 0.5,
) -> Tuple[float, float]:
    """Compute precision and recall at a given IoU threshold.

    Args:
        predictions: List of {"bbox": [...], "class": str, "confidence": float}
        ground_truths: List of {"bbox": [...], "class": str}
        iou_threshold: IoU threshold for a match.

    Returns:
        (precision, recall) tuple.
    """
    if not predictions:
        return (0.0, 0.0) if ground_truths else (1.0, 1.0)
    if not ground_truths:
        return (0.0, 1.0)

    # Sort predictions by confidence (descending)
    preds = sorted(predictions, key=lambda x: x["confidence"], reverse=True)
    matched_gt = set()
    tp = 0

    for pred in preds:
        best_iou = 0.0
        best_gt_idx = -1
        for i, gt in enumerate(ground_truths):
            if i in matched_gt:
                continue
            if pred["class"] != gt["class"]:
                continue
            iou = compute_iou(pred["bbox"], gt["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = i

        if best_iou >= iou_threshold and best_gt_idx >= 0:
            tp += 1
            matched_gt.add(best_gt_idx)

    precision = tp / len(preds) if preds else 0.0
    recall = tp / len(ground_truths) if ground_truths else 0.0
    return precision, recall


def compute_f1(precision: float, recall: float) -> float:
    """Compute F1 score from precision and recall."""
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def compute_ap(precisions: List[float], recalls: List[float]) -> float:
    """Compute Average Precision using the 11-point interpolation method."""
    if not precisions or not recalls:
        return 0.0

    ap = 0.0
    for t in np.arange(0, 1.1, 0.1):
        p_interp = 0.0
        for p, r in zip(precisions, recalls):
            if r >= t:
                p_interp = max(p_interp, p)
        ap += p_interp
    return ap / 11.0


def compute_map(
    all_predictions: List[List[Dict]],
    all_ground_truths: List[List[Dict]],
    iou_thresholds: Optional[List[float]] = None,
    class_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Compute mAP across multiple IoU thresholds.

    Args:
        all_predictions: List of prediction lists (one per image).
        all_ground_truths: List of ground truth lists (one per image).
        iou_thresholds: List of IoU thresholds (default: [0.5]).
        class_names: List of class names to evaluate.

    Returns:
        Dictionary with mAP values.
    """
    if iou_thresholds is None:
        iou_thresholds = [0.5]

    if class_names is None:
        class_names = ["pothole", "crack", "damage"]

    results = {}

    for iou_t in iou_thresholds:
        class_aps = {}
        for cls in class_names:
            precisions = []
            recalls = []

            for preds, gts in zip(all_predictions, all_ground_truths):
                cls_preds = [p for p in preds if p["class"] == cls]
                cls_gts = [g for g in gts if g["class"] == cls]
                p, r = compute_precision_recall(cls_preds, cls_gts, iou_t)
                precisions.append(p)
                recalls.append(r)

            ap = compute_ap(precisions, recalls)
            class_aps[cls] = round(ap, 4)

        map_val = np.mean(list(class_aps.values())) if class_aps else 0.0
        results[f"mAP@{iou_t}"] = round(float(map_val), 4)
        results[f"per_class_AP@{iou_t}"] = class_aps

    # mAP@0.5:0.95
    if len(iou_thresholds) > 1:
        map_values = [results[f"mAP@{t}"] for t in iou_thresholds]
        results["mAP@0.5:0.95"] = round(float(np.mean(map_values)), 4)

    return results


def evaluate_lane_detection(
    predictions: List[Dict],
    ground_truths: List[Dict],
    tolerance_pixels: int = 20,
) -> Dict[str, float]:
    """Evaluate lane detection accuracy.

    Args:
        predictions: List of {"left_line": tuple, "right_line": tuple}
        ground_truths: List of {"left_line": tuple, "right_line": tuple}
        tolerance_pixels: Pixel tolerance for line matching.

    Returns:
        Dictionary with accuracy metrics.
    """
    correct = 0
    total = 0

    for pred, gt in zip(predictions, ground_truths):
        for side in ["left_line", "right_line"]:
            gt_line = gt.get(side)
            pred_line = pred.get(side)

            if gt_line is None:
                if pred_line is None:
                    correct += 1
                total += 1
                continue

            if pred_line is None:
                total += 1
                continue

            # Check if predicted endpoints are within tolerance
            diffs = [abs(p - g) for p, g in zip(pred_line, gt_line)]
            if all(d <= tolerance_pixels for d in diffs):
                correct += 1
            total += 1

    accuracy = correct / max(total, 1)
    return {
        "accuracy": round(accuracy, 4),
        "correct": correct,
        "total": total,
    }


def format_metrics_report(metrics: Dict) -> str:
    """Format metrics into a human-readable report string."""
    lines = ["=" * 50, "  PERFORMANCE METRICS REPORT", "=" * 50]

    for key, value in metrics.items():
        if isinstance(value, dict):
            lines.append(f"\n  {key}:")
            for k, v in value.items():
                lines.append(f"    {k}: {v}")
        else:
            lines.append(f"  {key}: {value}")

    lines.append("=" * 50)
    return "\n".join(lines)
