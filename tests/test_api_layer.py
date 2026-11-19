"""
Integration tests for the decoupled Neuravex FastAPI REST API layer.
"""

import base64
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from neuravex.api.app import app, LOADED_MODELS


def _make_b64_png(width: int = 128, height: int = 128) -> str:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (100, 100), (200, 120, 40), -1)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


@pytest.fixture
def client():
    return TestClient(app)


def test_api_health_endpoint(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["version"] == "0.4.0"
    assert "device" in data
    assert data["ready"] is True


def test_api_ready_endpoint(client):
    response = client.get("/api/v1/health/ready")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ready"


def test_api_capabilities_endpoint(client):
    response = client.get("/api/v1/capabilities")
    assert response.status_code == 200
    data = response.json()
    assert "cuda_available" in data
    assert "supported_models" in data
    assert "nano" in data["supported_models"]
    assert "omni" in data["supported_models"]
    assert "tasks" in data


def test_tracking_session_lifecycle(client):
    # 1. Create session
    create_resp = client.post("/api/v1/tracking/sessions", json={"session_id": "test_sess_01", "model_size": "pico"})
    assert create_resp.status_code == 200
    data = create_resp.json()
    assert data["session_id"] == "test_sess_01"

    # 2. Duplicate session creation should conflict
    dup_resp = client.post("/api/v1/tracking/sessions", json={"session_id": "test_sess_01"})
    assert dup_resp.status_code == 409

    # 3. Delete session
    del_resp = client.delete("/api/v1/tracking/sessions/test_sess_01")
    assert del_resp.status_code == 200
    assert del_resp.json()["status"] == "deleted"

    # 4. Deleting non-existent session should 404
    del_missing = client.delete("/api/v1/tracking/sessions/non_existent_123")
    assert del_missing.status_code == 404


def test_api_vision_analyze_and_model_cache(client):
    payload = {
        "image_base64": _make_b64_png(),
        "model_size": "pico",
        "conf_threshold": 0.25,
    }
    resp = client.post("/api/v1/vision/analyze", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert "frame_state" in data
    fs = data["frame_state"]
    assert fs["image_width"] == 128
    assert fs["image_height"] == 128
    assert isinstance(fs["objects"], list)
    assert "pico" in LOADED_MODELS


def test_api_vision_segment(client):
    payload = {
        "image_base64": _make_b64_png(),
        "model_size": "pico",
        "conf_threshold": 0.25,
    }
    resp = client.post("/api/v1/vision/segment", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert "frame_state" in data


def test_api_tracking_session_frames(client):
    sess_id = "test_sess_frames_01"
    create_resp = client.post(
        "/api/v1/tracking/sessions",
        json={"session_id": sess_id, "model_size": "pico"},
    )
    assert create_resp.status_code == 200
    try:
        frame_payload = {
            "image_base64": _make_b64_png(),
            "model_size": "pico",
            "conf_threshold": 0.25,
        }
        frame_resp = client.post(
            f"/api/v1/tracking/sessions/{sess_id}/frames",
            json=frame_payload,
        )
        assert frame_resp.status_code == 200
        data = frame_resp.json()
        assert data["success"] is True
        objs = data["frame_state"]["objects"]
        if objs and objs[0].get("track_id") is not None:
            eid = f"ent_{objs[0]['track_id']}"
            ent_resp = client.get(f"/api/v1/entities/{eid}")
            assert ent_resp.status_code == 200
            assert ent_resp.json()["entity_id"] == eid
    finally:
        client.delete(f"/api/v1/tracking/sessions/{sess_id}")
