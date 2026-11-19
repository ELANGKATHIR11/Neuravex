"""
Production-grade optimization and hardening verification tests for Neuravex v0.4.0.
Covers anchor caching, selective segmentation upsampling, task routing, batched perception,
FastAPI TTL/LRU bounds & guardrails, atomic SHA-256 hub downloads, and Spatial3D hardening.
"""

import base64
import hashlib
import io
import os
import tempfile
import threading
import time
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from neuravex import build_neuravex
from neuravex.api.app import BoundedTTLStore, app, get_loaded_model, LOADED_MODELS
from neuravex.engine.precision_perception import PrecisionPerceptionPipeline, assemble_instance_masks
from neuravex import hub as nvx_hub
from neuravex_spatial3d.sensors import CameraIntrinsics
from neuravex_spatial3d.live import LiveVideoPipeline


def test_detection_head_anchor_cache_and_mask_skip():
    model = build_neuravex("pico", num_classes=5).eval()
    x1 = torch.randn(1, 3, 128, 128)
    x2 = torch.randn(1, 3, 160, 160)

    with torch.inference_mode():
        out1 = model(x1, tasks=("det",))
        assert out1["pred_mask_coeffs"] is None
        cache_after_1 = len(model.det_head._anchor_cache)
        assert cache_after_1 == 3  # P3, P4, P5

        out1_repeat = model(x1, tasks=("det",))
        assert len(model.det_head._anchor_cache) == cache_after_1
        assert torch.allclose(out1["pred_boxes"], out1_repeat["pred_boxes"])

        _ = model(x2, tasks=("det",))
        assert len(model.det_head._anchor_cache) == 6


def test_segmentation_selective_outputs_and_low_res_protos():
    model = build_neuravex("pico", num_classes=5).eval()
    x = torch.randn(1, 3, 128, 128)

    with torch.inference_mode():
        out_det_seg = model(x, tasks=("det", "seg"), proto_full_res=False)
        assert "class_logits" in out_det_seg
        assert "semantic_masks" in out_det_seg
        assert "proto_masks" in out_det_seg
        # Stride-8 prototypes: 128 / 8 == 16
        assert out_det_seg["proto_masks"].shape[-2:] == (16, 16)
        assert out_det_seg["pred_mask_coeffs"] is not None

        # Selective sub-task: only boundary requested
        out_bound_only = model(x, tasks=("boundary",))
        assert "boundary_map" in out_bound_only
        assert "semantic_masks" not in out_bound_only
        assert "part_masks" not in out_bound_only

        # Verify assemble_instance_masks works with stride-8 proto_masks
        masks = assemble_instance_masks(
            out_det_seg["proto_masks"],
            out_det_seg["pred_mask_coeffs"][0, :2],
            torch.tensor([[10.0, 10.0, 60.0, 60.0], [50.0, 50.0, 110.0, 110.0]]),
            128,
            128,
        )
        assert len(masks) == 2
        assert masks[0].shape == (128, 128)


def test_precision_perception_batch_and_task_selective():
    model = build_neuravex("pico", num_classes=4).eval()
    pipe = PrecisionPerceptionPipeline(model=model, device="cpu", conf_thresh=0.5, use_amp=False, deploy_fuse=True)
    img1 = np.zeros((160, 160, 3), dtype=np.uint8)
    img2 = np.full((160, 160, 3), 127, dtype=np.uint8)

    batch_res = pipe.analyze_batch([img1, img2], input_size=160, tasks=("det",))
    assert len(batch_res) == 2
    assert batch_res[0]["image_size"] == [160, 160]
    assert batch_res[1]["image_size"] == [160, 160]


def test_bounded_ttl_store_lru_and_expiry():
    store = BoundedTTLStore(max_size=2, ttl_seconds=0.05)
    store["a"] = 1
    store["b"] = 2
    _ = store["a"]  # refresh 'a' as MRU
    store["c"] = 3  # evicts 'b'
    assert "a" in store and "c" in store and "b" not in store
    assert len(store) == 2

    time.sleep(0.08)
    assert len(store) == 0
    assert "a" not in store


def test_api_timing_header_payload_limit_and_thread_safe_model_cache(monkeypatch):
    client = TestClient(app)

    # 1. X-Process-Time-Ms header on health
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    assert "x-process-time-ms" in {k.lower() for k in resp.headers.keys()}

    # 2. Payload size guardrail (HTTP 413)
    import sys
    api_mod = sys.modules["neuravex.api.app"]
    monkeypatch.setattr(api_mod, "MAX_IMAGE_BYTES", 64)
    huge_b64 = base64.b64encode(b"0" * 200).decode("ascii")
    resp_413 = client.post("/api/v1/vision/analyze", json={"image_base64": huge_b64, "model_size": "pico"})
    assert resp_413.status_code == 413

    # 3. Thread-safe model loading
    LOADED_MODELS.pop("pico", None)
    results = []
    def worker():
        results.append(id(get_loaded_model("pico")))
    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(results)) == 1


def test_hub_atomic_download_and_sha256_verification(monkeypatch):
    payload = b"NEURAVEX_TEST_WEIGHTS_" * 100
    good_sha = hashlib.sha256(payload).hexdigest()
    bad_sha = "0" * 64

    class FakeResponse:
        def __init__(self, data: bytes):
            self._buf = io.BytesIO(data)
            self.headers = {"Content-Length": str(len(data))}
        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    monkeypatch.setattr(nvx_hub.urllib.request, "urlopen", lambda req, timeout=30: FakeResponse(payload))

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Good checksum succeeds and removes .part
        out_path = nvx_hub.download_model("neuravex-nano-sota", dest_dir=tmpdir, force=True, expected_sha256=good_sha)
        assert os.path.exists(out_path)
        assert not os.path.exists(f"{out_path}.part")
        assert nvx_hub.verify_sha256(out_path, good_sha)

        # 2. Bad checksum fails cleanly without leaving corrupt file or .part
        with pytest.raises(RuntimeError, match="Failed downloading"):
            nvx_hub.download_model("neuravex-nano-sota", dest_dir=tmpdir, force=True, expected_sha256=bad_sha)
        assert not os.path.exists(f"{out_path}.part")


def test_spatial3d_distortion_and_live_dashboard_projection():
    cam_no_dist = CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)
    cam_dist = CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480, k1=-0.2, k2=0.05)
    pt = torch.tensor([[1.0, 0.5, 4.0]])
    u0, v0, _ = cam_no_dist.project_points(pt)
    u1, v1, _ = cam_dist.project_points(pt)
    assert not torch.allclose(u0, u1)
    assert not torch.allclose(v0, v1)

    pipe = LiveVideoPipeline(model=None, camera=cam_no_dist, device="cpu")
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    fake_result = {
        "fps": 30.0,
        "latency_ms": 10.0,
        "dem_metrics": {"mean_elevation_m": 2.5, "mean_slope_deg": 4.0},
        "spatial_counts": {"total_tracked_objects": 1},
        "boxes_3d": [{
            "track_id": 1,
            "class_name": "class_0",
            "score": 0.9,
            "xyz": [0.5, 0.0, 5.0],
            "lwh": [1.5, 1.0, 1.2],
            "volume_m3": 1.8,
        }],
    }
    vis = pipe.render_live_dashboard(frame, fake_result)
    assert vis.shape == frame.shape
    assert vis.sum() > 0
