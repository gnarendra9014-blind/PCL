"""
Unit tests — detection module
"""
import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from detection.detector import DamageDetector, calculate_risk, compute_bbox_area, Detection


# ══════════════════════════════════════════════════════════════════
# Risk calculation
# ══════════════════════════════════════════════════════════════════
class TestRiskCalculation:
    def test_risk_high_pothole(self):
        assert calculate_risk("pothole", 0.9) == "high"

    def test_risk_high_crack(self):
        assert calculate_risk("crack", 0.8) == "high"

    def test_risk_high_damage(self):
        assert calculate_risk("damage", 0.75) == "high"

    def test_risk_medium_pothole(self):
        assert calculate_risk("pothole", 0.6) == "medium"

    def test_risk_medium_damage(self):
        assert calculate_risk("damage", 0.5) == "medium"

    def test_risk_low_pothole(self):
        assert calculate_risk("pothole", 0.3) == "low"

    def test_risk_low_crack(self):
        assert calculate_risk("crack", 0.2) == "low"

    def test_risk_unknown_class_defaults_to_standard(self):
        # Unknown class should still return a valid risk level
        result = calculate_risk("unknown_class", 0.9)
        assert result in ("high", "medium", "low")

    def test_risk_boundary_values(self):
        assert calculate_risk("pothole", 0.8) == "high"   # At high threshold
        assert calculate_risk("pothole", 0.5) == "medium" # At medium threshold
        assert calculate_risk("pothole", 0.0) == "low"    # Zero confidence


# ══════════════════════════════════════════════════════════════════
# BBox area
# ══════════════════════════════════════════════════════════════════
class TestBBoxArea:
    def test_square_area(self):
        area = compute_bbox_area([0, 0, 10, 10])
        assert area == 100.0

    def test_rectangle_area(self):
        area = compute_bbox_area([10, 10, 30, 20])
        assert area == 200.0

    def test_zero_area(self):
        area = compute_bbox_area([5, 5, 5, 5])
        assert area == 0.0

    def test_negative_coords_clamped(self):
        area = compute_bbox_area([10, 10, 5, 5])  # inverted → zero
        assert area == 0.0


# ══════════════════════════════════════════════════════════════════
# DamageDetector
# ══════════════════════════════════════════════════════════════════
class TestDamageDetector:
    def test_init_default_args(self, damage_detector):
        assert damage_detector.conf_threshold == 0.25
        assert damage_detector.iou_threshold == 0.45

    def test_init_custom_args(self):
        d = DamageDetector(conf_threshold=0.5, iou_threshold=0.6)
        assert d.conf_threshold == 0.5
        assert d.iou_threshold == 0.6

    def test_detect_with_none_image(self, damage_detector):
        results = damage_detector.detect(None)
        assert results == []

    def test_detect_with_blank_image(self, damage_detector, blank_image):
        results = damage_detector.detect(blank_image)
        assert isinstance(results, list)

    def test_detect_with_road_image(self, damage_detector, road_like_image):
        results = damage_detector.detect(road_like_image)
        assert isinstance(results, list)
        # Each detection must be a Detection object
        for det in results:
            assert isinstance(det, Detection)
            assert det.class_name in ("pothole", "crack", "damage")
            assert 0.0 <= det.confidence <= 1.0
            assert det.risk_level in ("high", "medium", "low")
            assert len(det.bbox) == 4

    def test_annotate_empty_detections(self, damage_detector, blank_image):
        annotated = damage_detector.annotate(blank_image, [])
        assert np.array_equal(blank_image, annotated)

    def test_annotate_with_mock_detection(self, damage_detector, road_like_image):
        mock_det = Detection(
            class_id=0,
            class_name="pothole",
            confidence=0.9,
            bbox=[10, 10, 60, 60],
            risk_level="high",
            area=2500.0,
        )
        annotated = damage_detector.annotate(road_like_image, [mock_det])
        assert annotated.shape == road_like_image.shape
        # Annotated image should differ (has bounding box drawn)
        assert not np.array_equal(annotated, road_like_image)

    def test_detect_batch_empty(self, damage_detector):
        results = damage_detector.detect_batch([])
        assert results == []

    def test_detect_batch_multiple(self, damage_detector, blank_image, road_like_image):
        results = damage_detector.detect_batch([blank_image, road_like_image])
        assert len(results) == 2
        assert all(isinstance(r, list) for r in results)

    def test_get_stats_structure(self, damage_detector):
        stats = damage_detector.get_stats()
        assert "total_inferences" in stats
        assert "avg_inference_ms" in stats
        assert "avg_fps" in stats
        assert "model_loaded" in stats

    def test_avg_inference_ms_after_detection(self, damage_detector, blank_image):
        damage_detector.detect(blank_image)
        # After at least one inference, stats should be populated
        stats = damage_detector.get_stats()
        assert stats["total_inferences"] >= 1
