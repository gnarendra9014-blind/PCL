"""
Unit tests — utility functions
"""
import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.image_utils import (
    resize_image, normalize_image, convert_to_grayscale,
    letterbox, apply_clahe, validate_image, image_to_bytes,
)
from utils.metrics import (
    compute_iou, compute_precision_recall, compute_f1,
    compute_ap, evaluate_lane_detection,
)


class TestResizeImage:
    def test_resize_to_target(self, blank_image):
        resized = resize_image(blank_image, (200, 200))
        assert resized.shape[:2] == (200, 200)

    def test_resize_default(self, blank_image):
        resized = resize_image(blank_image)
        assert resized.shape[:2] == (640, 640)

    def test_resize_preserves_channels(self, blank_image):
        resized = resize_image(blank_image, (64, 64))
        assert resized.shape[2] == 3


class TestNormalizeImage:
    def test_range_is_0_1(self, road_like_image):
        normed = normalize_image(road_like_image)
        assert normed.min() >= 0.0
        assert normed.max() <= 1.0

    def test_dtype_is_float32(self, blank_image):
        normed = normalize_image(blank_image)
        assert normed.dtype == np.float32


class TestConvertGrayscale:
    def test_output_is_2d(self, blank_image):
        gray = convert_to_grayscale(blank_image)
        assert len(gray.shape) == 2

    def test_output_shape(self, road_like_image):
        gray = convert_to_grayscale(road_like_image)
        h, w = road_like_image.shape[:2]
        assert gray.shape == (h, w)


class TestLetterbox:
    def test_output_shape(self, road_like_image):
        out, ratio, padding = letterbox(road_like_image, (640, 640))
        assert out.shape[:2] == (640, 640)

    def test_ratio_is_float(self, road_like_image):
        _, ratio, _ = letterbox(road_like_image, (640, 640))
        assert isinstance(ratio, float)

    def test_padding_is_tuple(self, road_like_image):
        _, _, padding = letterbox(road_like_image, (640, 640))
        assert len(padding) == 2


class TestCLAHE:
    def test_output_same_shape(self, road_like_image):
        enhanced = apply_clahe(road_like_image)
        assert enhanced.shape == road_like_image.shape

    def test_grayscale_input(self, blank_image):
        import cv2
        gray = cv2.cvtColor(blank_image, cv2.COLOR_BGR2GRAY)
        enhanced = apply_clahe(gray)
        assert enhanced.shape == gray.shape


class TestValidateImage:
    def test_valid_jpeg_bytes(self, image_bytes):
        img = validate_image(image_bytes)
        assert img is not None
        assert len(img.shape) == 3

    def test_invalid_bytes(self):
        img = validate_image(b"not an image")
        assert img is None

    def test_empty_bytes(self):
        img = validate_image(b"")
        assert img is None


class TestImageToBytes:
    def test_jpeg_output(self, road_like_image):
        data = image_to_bytes(road_like_image, ".jpg")
        assert len(data) > 0

    def test_png_output(self, road_like_image):
        data = image_to_bytes(road_like_image, ".png")
        assert len(data) > 0

    def test_roundtrip(self, road_like_image):
        bytes_data = image_to_bytes(road_like_image, ".jpg")
        recovered = validate_image(bytes_data)
        assert recovered is not None
        assert recovered.shape == road_like_image.shape


# ── Metrics tests ─────────────────────────────────────────────────
class TestIoU:
    def test_perfect_overlap(self):
        box = [0, 0, 10, 10]
        assert abs(compute_iou(box, box) - 1.0) < 1e-4

    def test_no_overlap(self):
        b1 = [0, 0, 5, 5]
        b2 = [10, 10, 20, 20]
        assert compute_iou(b1, b2) == 0.0

    def test_partial_overlap(self):
        b1 = [0, 0, 10, 10]
        b2 = [5, 5, 15, 15]
        iou = compute_iou(b1, b2)
        assert 0.0 < iou < 1.0

    def test_symmetric(self):
        b1 = [0, 0, 10, 10]
        b2 = [5, 5, 15, 15]
        assert abs(compute_iou(b1, b2) - compute_iou(b2, b1)) < 1e-6


class TestPrecisionRecall:
    def _make_pred(self, bbox, cls, conf):
        return {"bbox": bbox, "class": cls, "confidence": conf}

    def _make_gt(self, bbox, cls):
        return {"bbox": bbox, "class": cls}

    def test_perfect_prediction(self):
        box = [0, 0, 10, 10]
        p, r = compute_precision_recall(
            [self._make_pred(box, "pothole", 0.9)],
            [self._make_gt(box, "pothole")],
            iou_threshold=0.5,
        )
        assert p == 1.0
        assert r == 1.0

    def test_no_predictions(self):
        gt = [self._make_gt([0, 0, 10, 10], "pothole")]
        p, r = compute_precision_recall([], gt)
        assert p == 0.0
        assert r == 0.0

    def test_no_ground_truths(self):
        pred = [self._make_pred([0, 0, 10, 10], "pothole", 0.9)]
        p, r = compute_precision_recall(pred, [])
        assert p == 0.0

    def test_class_mismatch_is_fp(self):
        box = [0, 0, 10, 10]
        p, r = compute_precision_recall(
            [self._make_pred(box, "crack", 0.9)],
            [self._make_gt(box, "pothole")],
        )
        assert p == 0.0


class TestF1Score:
    def test_perfect(self):
        assert compute_f1(1.0, 1.0) == 1.0

    def test_zero_precision(self):
        assert compute_f1(0.0, 0.5) == 0.0

    def test_zero_recall(self):
        assert compute_f1(0.5, 0.0) == 0.0

    def test_balanced(self):
        # p=r=0.8 → f1=0.8
        assert abs(compute_f1(0.8, 0.8) - 0.8) < 1e-6


class TestLaneEval:
    def test_perfect_detection(self):
        line = (10, 480, 200, 300)
        preds = [{"left_line": line, "right_line": None}]
        gts   = [{"left_line": line, "right_line": None}]
        result = evaluate_lane_detection(preds, gts)
        assert result["accuracy"] == 1.0

    def test_no_detection_when_gt_exists(self):
        gts  = [{"left_line": (10, 480, 200, 300), "right_line": None}]
        preds = [{"left_line": None, "right_line": None}]
        result = evaluate_lane_detection(preds, gts)
        assert result["accuracy"] < 1.0
