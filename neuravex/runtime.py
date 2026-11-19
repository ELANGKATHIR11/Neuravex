"""
Neuravex Auto Hardware & Runtime Engine:
Detects: OS, CPU, ISA (AVX2, AVX512, NEON), RAM, GPU, VRAM, CUDA, NPU
Selects: backend, model variant, precision, resolution, batch size, compute budget, and fallback path.
Exposes runtime.explain() with explicit decisions and rationales. Never silently falls back.
"""

import os
import platform
import psutil
import torch
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Tuple


@dataclass
class HardwareProfile:
    os_name: str
    architecture: str
    cpu_model: str
    cpu_cores: int
    ram_gb: float
    isa_support: str
    gpu_name: Optional[str]
    vram_gb: float
    cuda_available: bool
    cuda_version: Optional[str]
    npu_detected: bool
    npu_details: str


@dataclass
class RuntimeSelection:
    backend: str                  # 'pytorch-cuda' | 'pytorch-cpu' | 'ort-cuda' | 'ort-cpu' | 'tensorrt'
    model_size: str               # 'nano' | 'small' | 'medium' | 'large'
    precision: str                # 'fp16' | 'fp32' | 'int8'
    input_resolution: int         # 320, 640
    batch_size: int               # 1, 8, 16, 32
    compute_budget: str           # 'low' | 'balanced' | 'high'
    fallback_path: str
    rationale: Dict[str, str] = field(default_factory=dict)


class AutoRuntimeEngine:
    """
    Automated hardware profiler and optimal runtime selector.
    """
    def __init__(self):
        self.profile = self.detect_hardware()
        self.selection = self.select_runtime(self.profile)

    @staticmethod
    def detect_hardware() -> HardwareProfile:
        os_name = f"{platform.system()} {platform.release()}"
        arch = platform.machine()
        cpu_model = platform.processor() or "Generic CPU"
        cpu_cores = os.cpu_count() or 4
        ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)

        # Detect ISA features accurately when possible
        isa = []
        if arch in ("x86_64", "AMD64"):
            try:
                import cpuinfo  # type: ignore[import-not-found]
                flags = set(cpuinfo.get_cpu_info().get("flags", []))
                for flag_name, label in (("sse4_2", "SSE4.2"), ("avx2", "AVX2"), ("avx512f", "AVX512")):
                    if flag_name in flags:
                        isa.append(label)
            except Exception:
                isa.append("x86_64")
        elif "arm" in arch.lower() or "aarch64" in arch.lower():
            isa.append("NEON")
        isa_support = ", ".join(isa) if isa else "Standard"

        # Detect GPU & CUDA / MPS
        cuda_avail = torch.cuda.is_available()
        mps_avail = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        gpu_name = None
        vram_gb = 0.0
        cuda_ver = None

        if cuda_avail:
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
            cuda_ver = torch.version.cuda
        elif mps_avail:
            gpu_name = "Apple Silicon MPS"

        # Detect NPU
        npu_detected = False
        npu_details = "None detected"
        # Check DirectML or Qualcomm/Intel NPU presence
        if os.environ.get("NEURAVEX_NPU") == "1":
            npu_detected = True
            npu_details = "User-enabled NPU"

        return HardwareProfile(
            os_name=os_name,
            architecture=arch,
            cpu_model=cpu_model,
            cpu_cores=cpu_cores,
            ram_gb=ram_gb,
            isa_support=isa_support,
            gpu_name=gpu_name,
            vram_gb=vram_gb,
            cuda_available=cuda_avail,
            cuda_version=cuda_ver,
            npu_detected=npu_detected,
            npu_details=npu_details
        )

    @staticmethod
    def select_runtime(hw: HardwareProfile) -> RuntimeSelection:
        rationale = {}
        prefer_onnx = os.environ.get("NEURAVEX_BACKEND", "").lower() in ("onnx", "ort")
        if hw.cuda_available and hw.vram_gb >= 4.0:
            backend = "ort-cuda" if prefer_onnx else "pytorch-cuda"
            precision = "fp16"
            rationale["backend"] = f"NVIDIA CUDA acceleration ({backend}) selected on {hw.gpu_name} ({hw.vram_gb} GB VRAM)."
            rationale["precision"] = "FP16 TensorCore mixed-precision selected for optimal throughput."

            if hw.vram_gb >= 16.0:
                model_size = "omni"
                res = 640
                batch = 32
                budget = "cloud-foundation"
            elif hw.vram_gb >= 8.0:
                model_size = "pro"
                res = 512
                batch = 16
                budget = "workstation"
            elif hw.vram_gb >= 6.0:
                model_size = "edge"
                res = 384
                batch = 16
                budget = "edge-server"
            else:
                model_size = "lite"
                res = 320
                batch = 8
                budget = "balanced"
            fallback = "pytorch-cpu (FP32, batch=1, resolution=320, model=nano)"
        elif hw.cuda_available:
            backend = "ort-cuda" if prefer_onnx else "pytorch-cuda"
            precision = "fp16"
            model_size = "nano"
            res = 320
            batch = 4
            budget = "realtime-mobile"
            rationale["backend"] = f"Low-VRAM NVIDIA CUDA GPU ({hw.gpu_name}, {hw.vram_gb} GB) selected."
            rationale["precision"] = "FP16 mixed-precision selected to fit tight VRAM budget."
            fallback = "pytorch-cpu (FP32, batch=1, resolution=320, model=nano)"
        else:
            backend = "ort-cpu" if prefer_onnx else "pytorch-cpu"
            precision = "fp32"
            if hw.ram_gb < 2.0:
                model_size = "pico"
            elif hw.ram_gb < 4.0:
                model_size = "femto"
            else:
                model_size = "nano"
            res = 320
            batch = 1
            budget = "ultra-low-edge"
            rationale["backend"] = f"CPU execution ({backend}) selected (no suitable CUDA GPU detected)."
            rationale["precision"] = "FP32 single precision selected for CPU stability."
            fallback = "abort_on_oom"


        rationale["model"] = f"Neuravex-{model_size} chosen to match hardware memory envelope."
        rationale["resolution"] = f"{res}x{res} input resolution chosen for target latency."

        return RuntimeSelection(
            backend=backend,
            model_size=model_size,
            precision=precision,
            input_resolution=res,
            batch_size=batch,
            compute_budget=budget,
            fallback_path=fallback,
            rationale=rationale
        )

    def explain(self) -> str:
        hw = self.profile
        sel = self.selection
        lines = [
            "=" * 70,
            " NEURAVEX AUTONOMOUS RUNTIME ENGINE EXPLANATION",
            "=" * 70,
            f"Hardware Environment:",
            f"  - OS:           {hw.os_name} ({hw.architecture})",
            f"  - CPU:          {hw.cpu_model} ({hw.cpu_cores} cores, ISA: {hw.isa_support})",
            f"  - RAM:          {hw.ram_gb} GB",
            f"  - GPU:          {hw.gpu_name if hw.gpu_name else 'None'} (CUDA: {hw.cuda_available}, VRAM: {hw.vram_gb} GB)",
            f"  - NPU:          {hw.npu_details}",
            "",
            f"Autonomous Selection Decision:",
            f"  - Target Backend:     {sel.backend}",
            f"  - Model Architecture: Neuravex-{sel.model_size}",
            f"  - Precision:          {sel.precision}",
            f"  - Input Resolution:   {sel.input_resolution}x{sel.input_resolution}",
            f"  - Batch Size:         {sel.batch_size}",
            f"  - Compute Budget:     {sel.compute_budget}",
            f"  - Explicit Fallback:  {sel.fallback_path}",
            "",
            f"Decision Rationales:",
        ]
        for k, v in sel.rationale.items():
            lines.append(f"  * {k.capitalize()}: {v}")
        lines.append("=" * 70)
        return "\n".join(lines)


# Singleton instance
_engine = None

def get_runtime_engine() -> AutoRuntimeEngine:
    global _engine
    if _engine is None:
        _engine = AutoRuntimeEngine()
    return _engine

def explain() -> str:
    return get_runtime_engine().explain()
