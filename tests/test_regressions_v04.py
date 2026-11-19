"""
Regression tests for Neuravex v0.4.0 fixes across core, CLI, hub, and spatial3d.
"""

import inspect
import math
import os
import sys

import cv2
import numpy as np
import pytest
import torch

from neuravex.models.neuravex import build_neuravex
from neuravex.engine import precision_perception as pp_mod
from neuravex import cli as neuravex_cli
from neuravex import hub as neuravex_hub
from neuravex_spatial3d.analyzer import NativeSpatialAnalyzer
from neuravex_spatial3d.dem import NativeDEMSurface
from neuravex_spatial3d.geometry3d import (
    BoundingBox3D,
    compute_lwh_from_pointcloud,
    oriented_iou3d,
)
from neuravex_spatial3d.sensors import CameraIntrinsics


# ---------------------------------------------------------------------------
# 1. Neuravex.analyze() uses `self`
# ---------------------------------------------------------------------------

def test_neuravex_analyze_uses_self_instance(monkeypatch):
    model = build_neuravex(size="pico", num_classes=5)
    captured = {}

    orig_init = pp_mod.PrecisionPerceptionPipeline.__init__

    def spy_init(self, *args, **kwargs):
        captured["model"] = kwargs.get("model")
        return orig_init(self, *args, **kwargs)

    monkeypatch.setattr(pp_mod.PrecisionPerceptionPipeline, "__init__", spy_init)
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    _ = model.analyze(img, conf_thresh=0.5)
    assert captured.get("model") is model


# ---------------------------------------------------------------------------
# 2. build_neuravex() validation and enable_slots semantics
# ---------------------------------------------------------------------------

def test_build_neuravex_unknown_size_raises():
    with pytest.raises(ValueError, match="Unknown Neuravex model size"):
        build_neuravex(size="nonexistent-tier")


def test_build_neuravex_omni_slots_override():
    m_default = build_neuravex(size="omni", num_classes=5)
    assert m_default.enable_slots is True

    m_disabled = build_neuravex(size="omni", num_classes=5, enable_slots=False)
    assert m_disabled.enable_slots is False


# ---------------------------------------------------------------------------
# 3. neuravex.cli dispatch
# ---------------------------------------------------------------------------

def test_cli_info_and_hardware(monkeypatch, capsys):
    for cmd in (["neuravex", "info"], ["neuravex", "hardware"]):
        monkeypatch.setattr(sys, "argv", cmd)
        neuravex_cli.main()
        out = capsys.readouterr().out
        assert len(out.strip()) > 0


def test_cli_segment_on_temp_image(monkeypatch, tmp_path, capsys):
    img_path = tmp_path / "synthetic.png"
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (100, 100), (255, 255, 255), -1)
    cv2.imwrite(str(img_path), img)

    monkeypatch.setattr(sys, "argv", ["neuravex", "segment", "--image", str(img_path), "--size", "pico"])
    neuravex_cli.main()
    out = capsys.readouterr().out
    assert len(out.strip()) > 0


def test_cli_train_missing_dataset_exits_nonzero(monkeypatch, tmp_path):
    missing = tmp_path / "does_not_exist_dataset"
    monkeypatch.setattr(sys, "argv", ["neuravex", "train", "--dataset", str(missing)])
    with pytest.raises(SystemExit) as exc:
        neuravex_cli.main()
    assert exc.value.code != 0


# ---------------------------------------------------------------------------
# 4. neuravex.hub clean search paths & ONNX dispatch
# ---------------------------------------------------------------------------

def test_hub_download_model_has_no_ml_neuravex_paths():
    src = inspect.getsource(neuravex_hub.download_model)
    assert "ml_neuravex" not in src


def test_hub_load_model_dispatches_onnx_to_ort(monkeypatch, tmp_path):
    dummy_onnx = str(tmp_path / "dummy.onnx")
    with open(dummy_onnx, "wb") as f:
        f.write(b"")

    sentinel = object()

    class DummyORT:
        def __init__(self, path, *args, **kwargs):
            self.path = path
            self.sentinel = sentinel

    monkeypatch.setattr(neuravex_hub, "download_model", lambda *a, **kw: dummy_onnx)
    import neuravex.deployment.onnx_backend as onnx_backend
    monkeypatch.setattr(onnx_backend, "ORTInferenceEngine", DummyORT)

    engine = neuravex_hub.load_model("neuravex-nano-onnx")
    assert isinstance(engine, DummyORT)
    assert engine.path == dummy_onnx


# ---------------------------------------------------------------------------
# 5. neuravex_spatial3d fixes
# ---------------------------------------------------------------------------

def test_spatial3d_analyzer_respects_model_and_tracks_counts(tmp_path):
    img_path = tmp_path / "scene.png"
    img = np.zeros((160, 160, 3), dtype=np.uint8)
    cv2.rectangle(img, (30, 30), (110, 110), (180, 200, 220), -1)
    cv2.imwrite(str(img_path), img)

    analyzer = NativeSpatialAnalyzer(model_name="neuravex-pico", device="cpu")
    assert analyzer.model is not None
    pico_params = sum(p.numel() for p in build_neuravex(size="pico").parameters())
    assert sum(p.numel() for p in analyzer.model.parameters()) == pico_params

    res = analyzer.analyze_image(str(img_path))
    assert "spatial_counts" in res
    assert "boxes_3d" in res
    for b in res["boxes_3d"]:
        assert b.track_id is not None
        assert tuple(round(v.item(), 2) for v in b.lwh) != (1.2, 0.8, 1.0)


def test_oriented_iou3d_identical_cubes_rotated_90_deg():
    b1 = BoundingBox3D(center=(0.0, 0.0, 2.0), size_lwh=(2.0, 2.0, 2.0), yaw=0.0)
    b2 = BoundingBox3D(center=(0.0, 0.0, 2.0), size_lwh=(2.0, 2.0, 2.0), yaw=math.pi / 2.0)
    iou = oriented_iou3d(b1, b2)
    assert iou > 0.95, f"Expected IoU ~1.0 for identical cubes rotated 90 deg, got {iou}"


def test_compute_lwh_from_pointcloud_enu_and_camera_frames():
    x = torch.linspace(-1.0, 1.0, 15)
    y = torch.linspace(-0.5, 0.5, 10)
    z = torch.linspace(-0.25, 0.25, 6)
    gx, gy, gz = torch.meshgrid(x, y, z, indexing="ij")
    pts = torch.stack([gx.flatten(), gy.flatten(), gz.flatten()], dim=-1)

    center_enu, lwh_enu, _ = compute_lwh_from_pointcloud(pts, frame="enu")
    assert torch.allclose(center_enu, torch.zeros(3), atol=1e-2)
    assert abs(lwh_enu[2].item() - 0.5) < 0.1  # Z is height in ENU

    center_cam, lwh_cam, _ = compute_lwh_from_pointcloud(pts, frame="camera")
    assert torch.allclose(center_cam, torch.zeros(3), atol=1e-2)
    assert abs(lwh_cam[2].item() - 1.0) < 0.1  # Y is height in camera frame


def test_dem_fit_ground_plane_unit_normal_and_scaled_offset():
    # Synthetic tilted plane: Z = 0.2*X + 0.1*Y + 3.0 with X=u*res, Y=v*res
    H, W = 12, 12
    v = torch.arange(H, dtype=torch.float32)
    u = torch.arange(W, dtype=torch.float32)
    gv, gu = torch.meshgrid(v, u, indexing="ij")
    gz = 0.2 * gu + 0.1 * gv + 3.0

    dem = NativeDEMSurface(elevation_grid=gz, cell_resolution_m=1.0)
    normal, d_offset = dem.fit_ground_plane(quantile=0.5)

    assert torch.isclose(torch.norm(normal), torch.tensor(1.0), atol=1e-5)
    pts = torch.stack([gu.reshape(-1), gv.reshape(-1), gz.reshape(-1)], dim=-1)
    residuals = pts @ normal + d_offset
    assert residuals.abs().max().item() < 1e-4
