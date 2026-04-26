"""
Integration tests — FastAPI endpoints (standard)
"""
import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


class TestAPIRoot:
    def test_root_endpoint(self, api_client):
        response = api_client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "Road Safety AI" in data["message"]

    def test_root_contains_endpoints(self, api_client):
        response = api_client.get("/")
        data = response.json()
        assert "endpoints" in data
        assert "health" in data["endpoints"]


class TestHealthMonitoring:
    def test_health_returns_200(self, api_client):
        response = api_client.get("/health")
        assert response.status_code == 200

    def test_health_status_is_healthy(self, api_client):
        data = api_client.get("/health").json()
        assert data["status"] == "healthy"

    def test_health_contains_required_fields(self, api_client):
        data = api_client.get("/health").json()
        assert "timestamp" in data
        assert "uptime_seconds" in data
        assert "total_requests" in data
        assert "damage_model_ready" in data
        assert "lane_detector_ready" in data
        assert "detector_stats" in data
        assert "lane_stats" in data

    def test_health_lane_detector_ready(self, api_client):
        data = api_client.get("/health").json()
        assert data["lane_detector_ready"] is True


class TestMetricsEndpoint:
    def test_metrics_returns_200(self, api_client):
        response = api_client.get("/metrics")
        assert response.status_code == 200

    def test_metrics_structure(self, api_client):
        data = api_client.get("/metrics").json()
        assert "damage_detector" in data
        assert "lane_detector" in data
        assert "api" in data


class TestDamageDetection:
    def test_detect_damage_no_file(self, api_client):
        response = api_client.post("/detect/damage")
        assert response.status_code == 422  # Missing required file

    def test_detect_damage_with_blank_image(self, api_client, blank_image_bytes):
        response = api_client.post(
            "/detect/damage",
            files={"file": ("test.jpg", blank_image_bytes, "image/jpeg")},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert "detections" in data
        assert "total_detections" in data
        assert "risk_summary" in data
        assert "download_url" in data
        assert "job_id" in data

    def test_detect_damage_with_road_image(self, api_client, image_bytes):
        response = api_client.post(
            "/detect/damage",
            files={"file": ("road.jpg", image_bytes, "image/jpeg")},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"

    def test_detect_damage_risk_summary_keys(self, api_client, blank_image_bytes):
        data = api_client.post(
            "/detect/damage",
            files={"file": ("test.jpg", blank_image_bytes, "image/jpeg")},
        ).json()
        rs = data["risk_summary"]
        assert "high" in rs
        assert "medium" in rs
        assert "low" in rs

    def test_detect_damage_detection_fields(self, api_client, image_bytes):
        data = api_client.post(
            "/detect/damage",
            files={"file": ("test.jpg", image_bytes, "image/jpeg")},
        ).json()
        for det in data["detections"]:
            assert "class" in det
            assert "confidence" in det
            assert "risk_level" in det
            assert "bbox" in det
            assert "area" in det


class TestLaneDetection:
    def test_detect_lane_no_file(self, api_client):
        response = api_client.post("/detect/lane")
        assert response.status_code == 422

    def test_detect_lane_with_blank_image(self, api_client, blank_image_bytes):
        response = api_client.post(
            "/detect/lane",
            files={"file": ("test.jpg", blank_image_bytes, "image/jpeg")},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert "confidence" in data
        assert "parallel" in data
        assert "download_url" in data

    def test_detect_lane_with_road_image(self, api_client, image_bytes):
        response = api_client.post(
            "/detect/lane",
            files={"file": ("road.jpg", image_bytes, "image/jpeg")},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert 0.0 <= data["confidence"] <= 1.0
        assert isinstance(data["parallel"], bool)

    def test_detect_lane_extended_fields(self, api_client, image_bytes):
        data = api_client.post(
            "/detect/lane",
            files={"file": ("road.jpg", image_bytes, "image/jpeg")},
        ).json()
        assert "curvature" in data
        assert "lane_width" in data


class TestBatchDetection:
    def test_batch_damage_single_image(self, api_client, blank_image_bytes):
        response = api_client.post(
            "/batch/damage",
            files=[("files", ("a.jpg", blank_image_bytes, "image/jpeg"))],
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert data["total_images"] == 1
        assert len(data["results"]) == 1

    def test_batch_damage_multiple_images(self, api_client, blank_image_bytes, image_bytes):
        response = api_client.post(
            "/batch/damage",
            files=[
                ("files", ("a.jpg", blank_image_bytes, "image/jpeg")),
                ("files", ("b.jpg", image_bytes, "image/jpeg")),
            ],
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total_images"] == 2


class TestJobStatusEndpoint:
    def test_job_not_found(self, api_client):
        response = api_client.get("/jobs/nonexistent-job-id-12345")
        assert response.status_code == 404

    def test_download_not_found(self, api_client):
        response = api_client.get("/results/nonexistent_file.jpg")
        assert response.status_code == 404
