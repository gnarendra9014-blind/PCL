"""
Shared pytest fixtures for the Road Safety AI test suite.
"""
import os
import sys
import pytest
import numpy as np
import cv2

# Ensure project root is on the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


@pytest.fixture(scope="session")
def blank_image():
    """100×100 black BGR image."""
    return np.zeros((100, 100, 3), dtype=np.uint8)


@pytest.fixture(scope="session")
def road_like_image():
    """640×480 synthetic road-like image with a grey road and white lane lines."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Grey road surface
    img[240:, :] = (80, 80, 80)
    # White lane lines
    cv2.line(img, (200, 480), (280, 260), (255, 255, 255), 5)
    cv2.line(img, (440, 480), (360, 260), (255, 255, 255), 5)
    return img


@pytest.fixture(scope="session")
def image_bytes(road_like_image):
    """road_like_image encoded as JPEG bytes."""
    _, buf = cv2.imencode(".jpg", road_like_image)
    return buf.tobytes()


@pytest.fixture(scope="session")
def blank_image_bytes(blank_image):
    """blank_image encoded as JPEG bytes."""
    _, buf = cv2.imencode(".jpg", blank_image)
    return buf.tobytes()


@pytest.fixture(scope="session")
def small_video_path(tmp_path_factory):
    """Create a tiny 10-frame synthetic video and return its path."""
    tmp = tmp_path_factory.mktemp("video")
    path = str(tmp / "test_video.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, 5.0, (320, 240))
    for _ in range(10):
        frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture(scope="module")
def damage_detector():
    """DamageDetector instance (model may not be loaded in CI)."""
    from detection.detector import DamageDetector
    return DamageDetector()


@pytest.fixture(scope="module")
def lane_detector():
    """LaneDetector instance."""
    from lane.lane_detector import LaneDetector
    return LaneDetector()


@pytest.fixture(scope="module")
def api_client():
    """FastAPI TestClient for integration tests."""
    from fastapi.testclient import TestClient
    from api.main import app
    return TestClient(app)
