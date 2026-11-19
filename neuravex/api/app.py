"""
Neuravex Decoupled FastAPI Server Layer.
Provides high-performance, non-blocking asynchronous REST endpoints for
computer vision, 3D perception, multi-modal analysis, and session-isolated tracking.
"""

import os
import time
import base64
import uuid
import asyncio
import logging
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Dict, Any, Optional, List
import numpy as np
import cv2
import torch

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware

from .. import __version__
from .schemas import (
    HealthResponse,
    CapabilitiesResponse,
    AnalyzeRequest,
    AnalyzeResponse,
    FrameStateSchema,
    ObjectStateSchema,
    TrackingSessionCreate,
    TrackingSessionResponse,
    EntityResponse,
)

logger = logging.getLogger("neuravex.api")

# Production guardrails (configurable via environment variables)
MAX_SESSIONS = int(os.environ.get("NEURAVEX_MAX_SESSIONS", "256"))
SESSION_TTL_S = float(os.environ.get("NEURAVEX_SESSION_TTL_S", "1800"))
MAX_ENTITIES = int(os.environ.get("NEURAVEX_MAX_ENTITIES", "5000"))
MAX_IMAGE_BYTES = int(os.environ.get("NEURAVEX_MAX_IMAGE_BYTES", str(15 * 1024 * 1024)))
MAX_IMAGE_DIM = int(os.environ.get("NEURAVEX_MAX_IMAGE_DIM", "4096"))


class BoundedTTLStore:
    """Thread-safe LRU + TTL dictionary preventing unbounded memory growth in production."""

    def __init__(self, max_size: int = 256, ttl_seconds: float = 1800.0):
        self.max_size = max(1, int(max_size))
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self._data: "OrderedDict[str, tuple[float, Any]]" = OrderedDict()
        self._lock = threading.Lock()

    def _evict_expired_locked(self, now: float) -> None:
        if self.ttl_seconds <= 0:
            return
        expired = [k for k, (ts, _) in self._data.items() if (now - ts) > self.ttl_seconds]
        for k in expired:
            del self._data[k]

    def __setitem__(self, key: str, value: Any) -> None:
        now = time.time()
        with self._lock:
            self._evict_expired_locked(now)
            if key in self._data:
                self._data.move_to_end(key)
            self._data[key] = (now, value)
            while len(self._data) > self.max_size:
                self._data.popitem(last=False)

    def __getitem__(self, key: str) -> Any:
        now = time.time()
        with self._lock:
            self._evict_expired_locked(now)
            ts, val = self._data[key]
            self._data.move_to_end(key)
            self._data[key] = (now, val)
            return val

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        now = time.time()
        with self._lock:
            self._evict_expired_locked(now)
            return key in self._data

    def __delitem__(self, key: str) -> None:
        with self._lock:
            del self._data[key]

    def __len__(self) -> int:
        now = time.time()
        with self._lock:
            self._evict_expired_locked(now)
            return len(self._data)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


# Active tracking sessions, entities, and thread-safe model cache
TRACKING_SESSIONS = BoundedTTLStore(max_size=MAX_SESSIONS, ttl_seconds=SESSION_TTL_S)
ENTITIES_STORE = BoundedTTLStore(max_size=MAX_ENTITIES, ttl_seconds=SESSION_TTL_S)
LOADED_MODELS: Dict[str, Any] = {}
_MODEL_LOCK = threading.Lock()


def get_loaded_model(size: str = "nano"):
    """Fetch or thread-safely lazy-load and deploy-fuse model into worker cache."""
    clean_size = size.lower().replace("neuravex-", "").replace("neuravex_", "")
    model = LOADED_MODELS.get(clean_size)
    if model is not None:
        return model
    with _MODEL_LOCK:
        model = LOADED_MODELS.get(clean_size)
        if model is None:
            from ..models.neuravex import build_neuravex
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = build_neuravex(size=clean_size).to(device).eval()
            if hasattr(model, "switch_to_deploy"):
                model.switch_to_deploy()
            LOADED_MODELS[clean_size] = model
            logger.info("Loaded and fused Neuravex-%s on %s", clean_size, device)
    return model


def decode_image_bytes(b64_str: str) -> np.ndarray:
    """Safely decode base64 string into BGR numpy image with size and dimension guardrails."""
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    # Fast upper-bound byte check before decoding
    estimated_bytes = (len(b64_str) * 3) // 4
    if estimated_bytes > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413),
            detail=f"Image payload exceeds limit of {MAX_IMAGE_BYTES} bytes."
        )
    try:
        img_bytes = base64.b64decode(b64_str)
        if len(img_bytes) > MAX_IMAGE_BYTES:
            raise HTTPException(
                status_code=getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413),
                detail=f"Image payload exceeds limit of {MAX_IMAGE_BYTES} bytes."
            )
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("cv2.imdecode returned None")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid base64 image data: {str(e)}"
        )

    h, w = img.shape[:2]
    if h > MAX_IMAGE_DIM or w > MAX_IMAGE_DIM:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Image dimensions ({w}x{h}) exceed maximum allowed ({MAX_IMAGE_DIM}px)."
        )
    return img


def create_app() -> FastAPI:
    """Factory creating the configured FastAPI application."""
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        logger.info("Starting Neuravex Vision & Spatial 3D API v%s", __version__)
        yield
        logger.info("Shutting down Neuravex API (cached models: %d)", len(LOADED_MODELS))

    app = FastAPI(
        title="Neuravex Vision & Spatial 3D API",
        version=__version__,
        description="High-performance edge & cloud multi-modal perception REST API.",
        lifespan=lifespan,
    )

    cors_env = os.environ.get("NEURAVEX_CORS_ORIGINS", "*").strip()
    allow_origins = ["*"] if cors_env == "*" else [o.strip() for o in cors_env.split(",") if o.strip()]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def add_timing_header(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        return response

    @app.get("/api/v1/health", response_model=HealthResponse)
    async def health():
        device = "cuda" if torch.cuda.is_available() else "cpu"
        return HealthResponse(
            status="ok",
            version=__version__,
            device=device,
            ready=True
        )

    @app.get("/api/v1/health/ready", response_model=HealthResponse)
    async def health_ready():
        device = "cuda" if torch.cuda.is_available() else "cpu"
        return HealthResponse(
            status="ready",
            version=__version__,
            device=device,
            ready=True
        )

    @app.get("/api/v1/capabilities", response_model=CapabilitiesResponse)
    async def capabilities():
        cuda_avail = torch.cuda.is_available()
        vram = 0.0
        device_name = "CPU"
        if cuda_avail:
            device_name = torch.cuda.get_device_name(0)
            vram = round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 2)

        return CapabilitiesResponse(
            platform=torch.__version__,
            cuda_available=cuda_avail,
            device_name=device_name,
            vram_total_mb=vram,
            supported_models=["pico", "femto", "nano", "lite", "edge", "pro", "omni"],
            tasks=["det", "seg", "depth", "pose", "dem", "tracking", "counting"]
        )

    def _sync_analyze(
        img_bgr: np.ndarray,
        model_size: str,
        conf_thresh: float,
        tasks: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        from ..engine.precision_perception import PrecisionPerceptionPipeline
        model = get_loaded_model(model_size)
        dev = str(next(model.parameters()).device)
        pipeline = PrecisionPerceptionPipeline(model=model, conf_thresh=conf_thresh, device=dev, deploy_fuse=False)
        task_tuple = tuple(tasks) if tasks else None
        return pipeline.analyze(img_bgr, tasks=task_tuple)

    @app.post("/api/v1/vision/analyze", response_model=AnalyzeResponse)
    async def analyze(req: AnalyzeRequest):
        t0 = time.time()
        if not req.image_base64:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Must provide 'image_base64' in request payload."
            )

        img_bgr = decode_image_bytes(req.image_base64)
        h, w = img_bgr.shape[:2]

        # Non-blocking execution in worker thread
        frame_state = await asyncio.to_thread(
            _sync_analyze, img_bgr, req.model_size, req.conf_threshold, req.tasks
        )

        latency_ms = (time.time() - t0) * 1000.0
        fps = 1000.0 / max(latency_ms, 1e-3)
        dev = "cuda" if torch.cuda.is_available() else "cpu"

        _get = lambda obj, k, default=None: obj.get(k, default) if isinstance(obj, dict) else getattr(obj, k, default)

        raw_objects = _get(frame_state, "objects", []) or []
        objs_schema = []
        for idx, o in enumerate(raw_objects):
            objs_schema.append(ObjectStateSchema(
                id=_get(o, "id", idx),
                class_id=_get(o, "class_id", 0),
                class_name=_get(o, "class_name", ""),
                bbox2d=_get(o, "bbox2d"),
                score=float(_get(o, "score", 0.0)),
                mask_confidence=float(_get(o, "mask_confidence", 0.0)),
                mask_source=_get(o, "mask_source", "none"),
                depth=_get(o, "depth"),
                depth_confidence=float(_get(o, "depth_confidence", 0.0)),
                depth_source=_get(o, "depth_source", "UNVALIDATED"),
                xyz=_get(o, "xyz"),
                lwh=_get(o, "lwh"),
                yaw=_get(o, "yaw"),
                geometry_confidence=float(_get(o, "geometry_confidence", 0.0)),
                distance=_get(o, "distance"),
                track_id=_get(o, "track_id"),
                ood_score=_get(o, "ood_score")
            ))

        img_size = _get(frame_state, "image_size")
        fs_w = _get(frame_state, "image_width")
        fs_h = _get(frame_state, "image_height")
        if fs_w is None and isinstance(img_size, (list, tuple)) and len(img_size) == 2:
            fs_w, fs_h = int(img_size[0]), int(img_size[1])
        fs_w = int(fs_w) if fs_w is not None else w
        fs_h = int(fs_h) if fs_h is not None else h

        fs_schema = FrameStateSchema(
            frame_id=int(_get(frame_state, "frame_id", 0)),
            timestamp=float(_get(frame_state, "timestamp", 0.0)),
            image_width=fs_w,
            image_height=fs_h,
            objects=objs_schema,
            total_visible=len(objs_schema),
            depth_validated=bool(_get(frame_state, "depth_validated", False)),
            masks_validated=bool(_get(frame_state, "masks_validated", False)),
            intrinsics_provided=bool(_get(frame_state, "intrinsics_provided", False))
        )

        return AnalyzeResponse(
            success=True,
            frame_state=fs_schema,
            fps=round(fps, 1),
            latency_ms=round(latency_ms, 2),
            device=dev
        )

    @app.post("/api/v1/vision/segment", response_model=AnalyzeResponse)
    async def segment(req: AnalyzeRequest):
        req.tasks = ["seg", "det"]
        return await analyze(req)

    @app.post("/api/v1/tracking/sessions", response_model=TrackingSessionResponse)
    async def create_tracking_session(req: TrackingSessionCreate):
        sess_id = req.session_id or str(uuid.uuid4())[:8]
        if sess_id in TRACKING_SESSIONS:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Tracking session '{sess_id}' already exists."
            )

        from neuravex_spatial3d.live import LiveObjectTracker
        TRACKING_SESSIONS[sess_id] = {
            "tracker": LiveObjectTracker(max_cosine_dist=req.distance_threshold, max_missed=req.max_missed),
            "created_at": time.time(),
            "model_size": req.model_size,
            "total_unique": 0
        }

        return TrackingSessionResponse(
            session_id=sess_id,
            created_at=TRACKING_SESSIONS[sess_id]["created_at"],
            active_tracks=0,
            total_unique_tracked=0
        )

    @app.post("/api/v1/tracking/sessions/{session_id}/frames", response_model=AnalyzeResponse)
    async def process_session_frame(session_id: str, req: AnalyzeRequest):
        if session_id not in TRACKING_SESSIONS:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Tracking session '{session_id}' not found."
            )

        res = await analyze(req)
        tracker = TRACKING_SESSIONS[session_id]["tracker"]

        from neuravex_spatial3d.geometry3d import BoundingBox3D
        boxes_3d = []
        for obj in res.frame_state.objects:
            c = obj.xyz or [0.0, 0.0, 1.0]
            s = obj.lwh or [0.5, 0.5, 0.5]
            b = BoundingBox3D(
                center=tuple(c),
                size_lwh=tuple(s),
                yaw=obj.yaw or 0.0,
                score=obj.score,
                class_id=obj.class_id,
                class_name=obj.class_name
            )
            boxes_3d.append(b)

        tracked = tracker.update(boxes_3d)
        for idx, tb in enumerate(tracked):
            if idx < len(res.frame_state.objects):
                res.frame_state.objects[idx].track_id = tb.track_id
            eid = f"{session_id}:ent_{tb.track_id}"
            prev_entry = ENTITIES_STORE.get(eid)
            prev_len = prev_entry["trajectory_len"] if prev_entry is not None else 0
            ENTITIES_STORE[eid] = {
                "entity_id": eid,
                "track_id": tb.track_id,
                "class_name": tb.class_name,
                "xyz": [round(v.item(), 3) for v in tb.center],
                "lwh": [round(v.item(), 3) for v in tb.lwh],
                "trajectory_len": prev_len + 1
            }

        TRACKING_SESSIONS[session_id]["total_unique"] = len(tracker.active_tracks)
        return res

    @app.delete("/api/v1/tracking/sessions/{session_id}")
    async def delete_tracking_session(session_id: str):
        if session_id not in TRACKING_SESSIONS:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Tracking session '{session_id}' not found."
            )
        del TRACKING_SESSIONS[session_id]
        return {"status": "deleted", "session_id": session_id}

    @app.get("/api/v1/entities/{entity_id}", response_model=EntityResponse)
    async def get_entity(entity_id: str):
        if entity_id not in ENTITIES_STORE:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Entity '{entity_id}' not found in active spatial memory."
            )
        data = ENTITIES_STORE[entity_id]
        return EntityResponse(
            entity_id=data["entity_id"],
            track_id=data["track_id"],
            class_name=data["class_name"],
            last_known_xyz=data["xyz"],
            last_known_lwh=data["lwh"],
            trajectory_length=data["trajectory_len"]
        )

    return app


app = create_app()
