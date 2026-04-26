"""
Integration tests — API edge cases & error handling
"""
import io
import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


class TestHealthAndBackground:
    def test_health_check(self, api_client):
        response = api_client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "damage_model_ready" in data

    def test_metrics_check(self, api_client):
        response = api_client.get("/metrics")
        assert response.status_code == 200

    def test_get_job_status_not_found(self, api_client):
        response = api_client.get("/jobs/fake_id_123_xyz")
        assert response.status_code == 404

    def test_download_result_not_found(self, api_client):
        response = api_client.get("/results/fake_file.jpg")
        assert response.status_code == 404

    def test_download_result_path_traversal(self, api_client):
        """Ensure path traversal attempts are handled."""
        response = api_client.get("/results/../config.py")
        # Should 404 (file not in results dir) or 400
        assert response.status_code in (400, 404)


class TestAPIEdgeCases:
    def test_detect_damage_invalid_file(self, api_client):
        """Text file should return 400."""
        file_obj = io.BytesIO(b"This is not an image")
        response = api_client.post(
            "/detect/damage",
            files={"file": ("test.txt", file_obj, "text/plain")},
        )
        assert response.status_code == 400

    def test_detect_lane_invalid_file(self, api_client):
        """Text file should return 400."""
        file_obj = io.BytesIO(b"This is not an image")
        response = api_client.post(
            "/detect/lane",
            files={"file": ("test.txt", file_obj, "text/plain")},
        )
        assert response.status_code == 400

    def test_detect_damage_empty_bytes(self, api_client):
        """Empty bytes should return 400."""
        file_obj = io.BytesIO(b"")
        response = api_client.post(
            "/detect/damage",
            files={"file": ("empty.jpg", file_obj, "image/jpeg")},
        )
        assert response.status_code == 400

    def test_detect_lane_empty_bytes(self, api_client):
        """Empty bytes should return 400."""
        file_obj = io.BytesIO(b"")
        response = api_client.post(
            "/detect/lane",
            files={"file": ("empty.jpg", file_obj, "image/jpeg")},
        )
        assert response.status_code == 400

    def test_detect_damage_corrupted_jpeg(self, api_client):
        """Corrupted partial JPEG header should return 400."""
        corrupt = io.BytesIO(b"\xff\xd8\xff\xe0" + b"\x00" * 50)
        response = api_client.post(
            "/detect/damage",
            files={"file": ("corrupt.jpg", corrupt, "image/jpeg")},
        )
        assert response.status_code == 400

    def test_detect_lane_corrupted_jpeg(self, api_client):
        """Corrupted partial JPEG header should return 400."""
        corrupt = io.BytesIO(b"\xff\xd8\xff\xe0" + b"\x00" * 50)
        response = api_client.post(
            "/detect/lane",
            files={"file": ("corrupt.jpg", corrupt, "image/jpeg")},
        )
        assert response.status_code == 400


class TestBatchEdgeCases:
    def test_batch_damage_no_files(self, api_client):
        """Batch with no files should return 422."""
        response = api_client.post("/batch/damage")
        assert response.status_code == 422

    def test_batch_damage_invalid_file_in_batch(self, api_client, blank_image_bytes):
        """Mix of valid and invalid files — valid ones still processed."""
        invalid = io.BytesIO(b"not an image")
        response = api_client.post(
            "/batch/damage",
            files=[
                ("files", ("valid.jpg", blank_image_bytes, "image/jpeg")),
                ("files", ("bad.txt", invalid, "text/plain")),
            ],
        )
        assert response.status_code == 200
        data = response.json()
        results = data["results"]
        # The valid file should succeed, the invalid one should error
        statuses = {r["filename"]: r["status"] for r in results}
        assert statuses.get("valid.jpg") == "success"
        assert statuses.get("bad.txt") == "error"


class TestCORSHeaders:
    def test_options_request_has_cors(self, api_client):
        response = api_client.options(
            "/health",
            headers={"Origin": "http://localhost:3000",
                     "Access-Control-Request-Method": "GET"},
        )
        # CORS should be enabled (2xx response)
        assert response.status_code < 400


class TestResponseStructure:
    def test_detection_response_has_job_id(self, api_client, blank_image_bytes):
        data = api_client.post(
            "/detect/damage",
            files={"file": ("t.jpg", blank_image_bytes, "image/jpeg")},
        ).json()
        assert "job_id" in data
        assert isinstance(data["job_id"], str)
        assert len(data["job_id"]) > 0

    def test_detection_response_download_url_format(self, api_client, blank_image_bytes):
        data = api_client.post(
            "/detect/damage",
            files={"file": ("t.jpg", blank_image_bytes, "image/jpeg")},
        ).json()
        url = data["download_url"]
        assert url.startswith("/results/")
        assert "_damage.jpg" in url

    def test_lane_response_download_url_format(self, api_client, blank_image_bytes):
        data = api_client.post(
            "/detect/lane",
            files={"file": ("t.jpg", blank_image_bytes, "image/jpeg")},
        ).json()
        url = data["download_url"]
        assert url.startswith("/results/")
        assert "_lane.jpg" in url
