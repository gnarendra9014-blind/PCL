"""
Unit tests — lane detection module
"""
import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from lane.lane_detector import LaneDetector, LaneResult


# ══════════════════════════════════════════════════════════════════
# ROI Masking
# ══════════════════════════════════════════════════════════════════
class TestROIMasking:
    def test_output_shape_preserved(self, lane_detector):
        edges = np.ones((100, 100), dtype=np.uint8) * 255
        masked = lane_detector._roi_mask(edges)
        assert masked.shape == edges.shape

    def test_top_region_is_zeroed(self):
        detector = LaneDetector(roi_top_ratio=0.5)
        edges = np.ones((100, 100), dtype=np.uint8) * 255
        masked = detector._roi_mask(edges)
        # The top rows above the roi_top_ratio should be masked (zero)
        assert np.all(masked[:45, :] == 0)

    def test_bottom_region_has_content(self):
        detector = LaneDetector(roi_top_ratio=0.5)
        edges = np.ones((200, 200), dtype=np.uint8) * 255
        masked = detector._roi_mask(edges)
        # Bottom region should have non-zero pixels
        assert masked[190:, 50:150].sum() > 0


# ══════════════════════════════════════════════════════════════════
# Parallel enforcement
# ══════════════════════════════════════════════════════════════════
class TestParallelEnforcement:
    def test_parallel_vertical_lines(self):
        l1 = np.array([10, 100, 10, 0])
        l2 = np.array([50, 100, 50, 0])
        assert LaneDetector._are_parallel(l1, l2, angle_tol=10) is True

    def test_non_parallel_lines(self):
        l1 = np.array([0, 100, 100, 0])   # 45°
        l2 = np.array([0, 100, 0, 0])     # 90° (vertical)
        assert LaneDetector._are_parallel(l1, l2, angle_tol=10) is False

    def test_nearly_parallel_within_tolerance(self):
        l1 = np.array([10, 100, 15, 0])
        l2 = np.array([50, 100, 55, 0])
        result = LaneDetector._are_parallel(l1, l2, angle_tol=20)
        assert isinstance(result, bool)


# ══════════════════════════════════════════════════════════════════
# Line fitting
# ══════════════════════════════════════════════════════════════════
class TestLineFitting:
    def test_none_input(self):
        assert LaneDetector._fit_line(None, 100) is None

    def test_empty_array(self):
        assert LaneDetector._fit_line(np.array([]), 100) is None

    def test_valid_segments_returns_array(self):
        lines = np.array([[[10, 100, 20, 60]], [[15, 100, 25, 60]]])
        result = LaneDetector._fit_line(lines, 100)
        assert result is not None
        assert len(result) == 4

    def test_result_y_bounds(self):
        lines = np.array([[[10, 100, 20, 60]], [[15, 100, 25, 60]]])
        result = LaneDetector._fit_line(lines, 100)
        # y1 should be h (100) and y2 should be around h * 0.6 (60)
        assert result[1] == 100
        assert result[3] == 60


# ══════════════════════════════════════════════════════════════════
# Temporal smoothing
# ══════════════════════════════════════════════════════════════════
class TestTemporalSmoothing:
    def test_smooth_none_current_returns_prev(self, lane_detector):
        prev = np.array([1, 2, 3, 4])
        result = lane_detector._smooth(None, prev)
        assert np.array_equal(result, prev)

    def test_smooth_none_prev_returns_current(self, lane_detector):
        cur = np.array([5, 6, 7, 8])
        result = lane_detector._smooth(cur, None)
        assert np.array_equal(result, cur)

    def test_smooth_ema_blend(self):
        detector = LaneDetector()
        detector._alpha = 0.5
        cur  = np.array([4, 4, 4, 4])
        prev = np.array([2, 2, 2, 2])
        result = detector._smooth(cur, prev)
        expected = np.array([3, 3, 3, 3])
        assert np.array_equal(result, expected)

    def test_smooth_alpha_one_gives_current(self):
        detector = LaneDetector()
        detector._alpha = 1.0
        cur  = np.array([10, 10, 10, 10])
        prev = np.array([0, 0, 0, 0])
        result = detector._smooth(cur, prev)
        assert np.array_equal(result, cur)

    def test_smooth_alpha_zero_gives_prev(self):
        detector = LaneDetector()
        detector._alpha = 0.0
        cur  = np.array([10, 10, 10, 10])
        prev = np.array([5, 5, 5, 5])
        result = detector._smooth(cur, prev)
        assert np.array_equal(result, prev)


# ══════════════════════════════════════════════════════════════════
# Full pipeline
# ══════════════════════════════════════════════════════════════════
class TestLaneDetectionPipeline:
    def test_detect_returns_lane_result(self, lane_detector, blank_image):
        result = lane_detector.detect_lanes(blank_image)
        assert isinstance(result, LaneResult)

    def test_result_confidence_range(self, lane_detector, blank_image):
        result = lane_detector.detect_lanes(blank_image)
        assert 0.0 <= result.confidence <= 1.0

    def test_result_parallel_is_bool(self, lane_detector, blank_image):
        result = lane_detector.detect_lanes(blank_image)
        assert isinstance(result.parallel, bool)

    def test_detect_on_road_image(self, lane_detector, road_like_image):
        result = lane_detector.detect_lanes(road_like_image)
        assert isinstance(result, LaneResult)
        # Road image with white lane lines should detect at least one lane
        detected = (result.left_line is not None) or (result.right_line is not None)
        assert detected, "Expected at least one lane detected on road-like image"

    def test_draw_lanes_same_shape(self, lane_detector, road_like_image):
        result = lane_detector.detect_lanes(road_like_image)
        out = lane_detector.draw_lanes(road_like_image, result)
        assert out.shape == road_like_image.shape

    def test_draw_lanes_does_not_modify_original(self, lane_detector, road_like_image):
        original = road_like_image.copy()
        result = lane_detector.detect_lanes(road_like_image)
        lane_detector.draw_lanes(road_like_image, result)
        assert np.array_equal(road_like_image, original)

    def test_temporal_smoothing_stateful(self, road_like_image):
        """Two consecutive frames should smooth results."""
        detector = LaneDetector()
        r1 = detector.detect_lanes(road_like_image)
        r2 = detector.detect_lanes(road_like_image)
        # After two frames the previous state is set; both should succeed
        assert isinstance(r1, LaneResult)
        assert isinstance(r2, LaneResult)

    def test_get_stats_structure(self, lane_detector):
        stats = lane_detector.get_stats()
        assert "total_frames" in stats
        assert "accuracy" in stats
        assert "avg_inference_ms" in stats

    def test_reset_stats(self, lane_detector, blank_image):
        lane_detector.detect_lanes(blank_image)
        lane_detector.reset_stats()
        stats = lane_detector.get_stats()
        assert stats["total_frames"] == 0
        assert stats["accuracy"] == 0.0
