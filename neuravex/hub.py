"""
Neuravex Model Hub: Dynamic model zoo, download manager, and checkpoint loader.

Provides seamless programmatic and CLI downloading of pretrained Neuravex model
checkpoints and ONNX deployment graphs from GitHub releases and HuggingFace mirrors.
"""

import os
import sys
import urllib.request
import hashlib
from typing import Optional, Dict, Any
import torch
import torch.nn as nn

# Base GitHub URLs for Neuravex asset downloads
GITHUB_MEDIA_BASE = "https://media.githubusercontent.com/media/ELANGKATHIR11/Neuravex/main/weights"
GITHUB_RAW_BASE = "https://github.com/ELANGKATHIR11/Neuravex/raw/main/weights"

# Model registry detailing variant, filename, size, tasks, and target device
MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "neuravex-pico": {
        "filename": "neuravex_pico_trained.pt",
        "size_mb": 2.24,
        "variant": "pico",
        "description": "Ultra-lightweight foundation micro model for microcontrollers & IoT edge (0.53M params)",
        "default_resolution": (320, 320),
        "target": "CPU / Raspberry Pi / MCU / ESP32"
    },
    "neuravex-femto": {
        "filename": "neuravex_femto_trained.pt",
        "size_mb": 4.57,
        "variant": "femto",
        "description": "Femto edge model for low-power drones and mobile vision (1.14M params)",
        "default_resolution": (320, 320),
        "target": "Low-power Edge CPU / Jetson Nano"
    },
    "neuravex-nano": {
        "filename": "neuravex_nano_trained.pt",
        "size_mb": 7.82,
        "variant": "nano",
        "description": "Pareto-optimal real-time nano perception model (1.99M params, 42 FPS on RTX 5060)",
        "default_resolution": (320, 320),
        "target": "Mobile / Jetson Orin / RTX 5060 Real-Time"
    },
    "neuravex-lite": {
        "filename": "neuravex_lite_trained.pt",
        "size_mb": 17.59,
        "variant": "lite",
        "description": "Balanced edge model for smart cameras and robotics (4.54M params)",
        "default_resolution": (320, 320),
        "target": "Robotics / Smart Edge Devices"
    },
    "neuravex-edge": {
        "filename": "neuravex_edge_trained.pt",
        "size_mb": 34.78,
        "variant": "edge",
        "description": "High-accuracy edge server model (9.03M params)",
        "default_resolution": (320, 320),
        "target": "Edge Servers / Workstations / RTX 3050 / RTX 4060"
    },
    "neuravex-pro": {
        "filename": "neuravex_pro_trained.pt",
        "size_mb": 85.43,
        "variant": "pro",
        "description": "Full production workstation model for video analytics (22.28M params)",
        "default_resolution": (320, 320),
        "target": "Production Workstations / RTX 4090 / RTX 5060"
    },
    "neuravex-omni": {
        "filename": "neuravex_omni_trained.pt",
        "size_mb": 167.37,
        "variant": "omni",
        "description": "Unified multimodal foundation stack (2D/3D/Depth/Seg/Pose/Track) (43.71M params, 99.4% Wildlife Acc)",
        "default_resolution": (320, 320),
        "target": "Cloud GPU / Multi-Camera Analytics"
    },
    "neuravex-dgpu": {
        "filename": "neuravex_dgpu_trained.pt",
        "size_mb": 7.82,
        "variant": "nano",
        "description": "Unified 4,497-image DGPU trained multi-task model with MMA autoencoder, Slot Attention & Camera-Aware DEM",
        "default_resolution": (320, 320),
        "target": "NVIDIA RTX 5060 / Jetson Orin / Workstation"
    },
    "neuravex-nano-sota": {
        "filename": "sota_neuravex_nano_best.pth",
        "size_mb": 8.40,
        "variant": "nano",
        "description": "Distilled SOTA nano model with FitNets intermediate hint alignment",
        "default_resolution": (640, 640),
        "target": "Edge GPU / Workstation"
    },
    "neuravex-nano-onnx": {
        "filename": "sota_neuravex_nano.onnx",
        "size_mb": 4.12,
        "variant": "nano",
        "description": "Exported ONNX inference graph for Neuravex-Nano (FP32)",
        "default_resolution": (640, 640),
        "target": "ONNX Runtime (CPU/CUDA/TensorRT)"
    },
    "neuravex-nano-int8": {
        "filename": "sota_neuravex_nano_int8.onnx",
        "size_mb": 1.13,
        "variant": "nano",
        "description": "Quantized INT8 ONNX graph with dynamic range quantization",
        "default_resolution": (640, 640),
        "target": "ONNX Runtime INT8 Engine"
    }
}


def get_cache_dir() -> str:
    """Return cache directory path for downloaded Neuravex models."""
    home = os.path.expanduser("~")
    cache_dir = os.path.join(home, ".cache", "neuravex", "models")
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def list_models():
    """Print the table of all downloadable Neuravex models."""
    print("=" * 95)
    print(f"{'Model Key':<24} | {'Variant':<8} | {'Size (MB)':<10} | {'Target Platform':<30} | {'Format'}")
    print("-" * 95)
    for key, info in MODEL_REGISTRY.items():
        fmt = "ONNX" if info["filename"].endswith(".onnx") else "PyTorch"
        print(f"{key:<24} | {info['variant']:<8} | {info['size_mb']:<10.2f} | {info['target']:<30} | {fmt}")
    print("=" * 95)


def verify_sha256(filepath: str, expected_sha256: str) -> bool:
    """Verify SHA-256 digest of a downloaded checkpoint file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower() == expected_sha256.lower().strip()


def download_model(
    model_name: str,
    dest_dir: Optional[str] = None,
    force: bool = False,
    expected_sha256: Optional[str] = None,
    timeout: int = 30,
) -> str:
    """
    Download a pretrained model or checkpoint by its model key using atomic file writes
    and optional SHA-256 verification.

    Args:
        model_name: Model name key (e.g. 'neuravex-nano', 'neuravex-dgpu', 'neuravex-edge')
        dest_dir: Optional custom destination folder. If None, uses ~/.cache/neuravex/models/
        force: If True, re-downloads even if file already exists locally.
        expected_sha256: Optional SHA-256 hex digest to verify integrity.
        timeout: Network socket timeout in seconds (default: 30).

    Returns:
        Local filepath to the downloaded model checkpoint.
    """
    key = model_name.lower().strip()
    if key not in MODEL_REGISTRY:
        matched = None
        for k in MODEL_REGISTRY:
            if k == f"neuravex-{key}" or k.endswith(key):
                matched = k
                break
        if matched:
            key = matched
        else:
            valid_keys = ", ".join(MODEL_REGISTRY.keys())
            raise ValueError(f"Unknown model '{model_name}'. Available models:\n{valid_keys}")

    meta = MODEL_REGISTRY[key]
    filename = meta["filename"]
    save_folder = dest_dir or get_cache_dir()
    os.makedirs(save_folder, exist_ok=True)
    local_path = os.path.join(save_folder, filename)
    sha_target = expected_sha256 or meta.get("sha256")

    if os.path.exists(local_path) and not force and os.path.getsize(local_path) > 1000:
        if sha_target and not verify_sha256(local_path, sha_target):
            print(f"[Neuravex Hub] Checksum mismatch on cached file {local_path}; re-downloading...")
        else:
            print(f"[Neuravex Hub] Using cached model: {local_path} ({os.path.getsize(local_path)/1e6:.2f} MB)")
            return local_path

    # Check local workspace paths before downloading over network
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    search_paths = [
        os.path.join(repo_root, "weights", filename),
        os.path.join(repo_root, "benchmark_runs", "industry_report", filename),
        os.path.join(repo_root, "benchmark_runs", "family_comparison", "checkpoints", filename),
    ]
    for sp in search_paths:
        if os.path.exists(sp) and os.path.getsize(sp) > 1000:
            import shutil
            tmp_path = f"{local_path}.part"
            shutil.copy2(sp, tmp_path)
            if sha_target and not verify_sha256(tmp_path, sha_target):
                os.remove(tmp_path)
                continue
            os.replace(tmp_path, local_path)
            print(f"[Neuravex Hub] Loaded local repository weights from {sp} -> {local_path}")
            return local_path

    candidate_urls = [
        f"https://github.com/ELANGKATHIR11/Neuravex/releases/download/v0.4.0/{filename}",
        f"https://github.com/ELANGKATHIR11/Neuravex/releases/download/v0.3.0/{filename}",
        f"{GITHUB_RAW_BASE}/{filename}",
        f"{GITHUB_MEDIA_BASE}/{filename}",
    ]

    download_success = False
    last_err = None
    tmp_path = f"{local_path}.part"
    for url in candidate_urls:
        print(f"[Neuravex Hub] Attempting download for {key} ({meta['size_mb']:.2f} MB) from:\n  -> {url}")
        print(f"  Destination: {local_path}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Neuravex-Hub/0.4.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as out_f:
                total_size = int(resp.headers.get("Content-Length", "0") or "0")
                downloaded = 0
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        percent = min(100.0, downloaded * 100.0 / total_size)
                        bar = "#" * int(percent // 2) + "-" * (50 - int(percent // 2))
                        sys.stdout.write(f"\r  [{bar}] {percent:5.1f}% ({downloaded / 1e6:5.2f} / {total_size / 1e6:5.2f} MB)")
                        sys.stdout.flush()

            if os.path.exists(tmp_path) and os.path.getsize(tmp_path) < 1000 and meta["size_mb"] > 1.0:
                with open(tmp_path, "rb") as test_f:
                    header = test_f.read(30)
                    if b"git-lfs" in header:
                        os.remove(tmp_path)
                        raise RuntimeError("Received Git LFS pointer instead of binary weights. Trying next endpoint...")

            if sha_target and not verify_sha256(tmp_path, sha_target):
                os.remove(tmp_path)
                raise RuntimeError(f"SHA-256 verification failed for {filename} from {url}")

            os.replace(tmp_path, local_path)
            print("\n[Neuravex Hub] Download complete successfully!")
            download_success = True
            break
        except Exception as e:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            last_err = e
            print(f"\n[Neuravex Hub] Endpoint failed ({e}). Trying next fallback...")

    if not download_success:
        raise RuntimeError(
            f"Failed downloading {filename} from all candidate URLs.\n"
            f"Last Error: {last_err}\n"
            f"Check your internet connection or verify the repository hosting status."
        )

    return local_path



def load_model(model_name: str, num_classes: int = 80, device: Optional[str] = None, **kwargs) -> nn.Module:
    """
    Convenience method to download (if not cached) and instantiate a ready-to-infer Neuravex model.

    Args:
        model_name: Model identifier (e.g. 'neuravex-nano', 'neuravex-edge')
        num_classes: Number of detection classes (default: 80 for COCO)
        device: 'cuda', 'cpu', or None (auto-detects)
        **kwargs: Additional arguments forwarded to build_neuravex

    Returns:
        Instantiated and weighted torch.nn.Module in eval mode.
    """
    from .models.neuravex import build_neuravex

    key = model_name.lower().strip()
    if key not in MODEL_REGISTRY:
        for k in MODEL_REGISTRY:
            if k == f"neuravex-{key}" or k.endswith(key):
                key = k
                break

    meta = MODEL_REGISTRY.get(key, {})
    variant = meta.get("variant", "nano")
    weights_path = download_model(key)

    if weights_path.endswith(".onnx"):
        from .deployment.onnx_backend import ORTInferenceEngine
        return ORTInferenceEngine(weights_path)

    if device is None:
        target_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        target_device = torch.device(device)

    model = build_neuravex(size=variant, num_classes=num_classes, **kwargs)
    ckpt = torch.load(weights_path, map_location=target_device, weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict, strict=False)
    model.to(target_device).eval()
    return model


# Public alias for hub loading
load_hub_model = load_model

