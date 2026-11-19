"""
High-level Native Analyzer for Images, Photos, and Video Streams.
Connects any Neuravex Deep Learning model to camera intrinsics, 3D LWH bounding,
native DEM surface generation, instance masks, and volumetric counting.
"""

from typing import Union, List, Dict, Any, Optional, Tuple
import os
import time
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image

from .sensors import CameraIntrinsics
from .geometry3d import BoundingBox3D, compute_lwh_from_mask_depth
from .dem import NativeDEMSurface
from .segmentation import Mask3DProjector
from .marking import SpatialMarkerStore
from .counting import SpatialCounter, CountingZone3D
from .hardware import DeviceContext
from .image_io import ImageProcessor
from .video_io import VideoStreamProcessor, VideoWriter
from .live import LiveObjectTracker

class NativeSpatialAnalyzer:
    """
    All-in-one analysis pipeline unlocking the full capacity of Neuravex deep learning models:
      - 2D Bounding Boxes & Class Confidence
      - 3D Volumetric Bounding Boxes (Center, L, W, H, Yaw)
      - Camera-aware Metric Depth & DEM Surface (Slope, Aspect, Elevation)
      - Native 3D Instance Segmentation Masks
      - Spatial Memory, Entity Marking & Volumetric Counting
    """
    def __init__(
        self,
        model: Optional[Any] = None,
        model_name: str = "neuravex-nano",
        camera: Optional[CameraIntrinsics] = None,
        device: Optional[str] = None
    ):
        self.dev_ctx = DeviceContext(device)
        self.device = self.dev_ctx.device

        # If model is not passed directly, load from model registry/weights
        if model is not None:
            self.model = model.to(self.device).eval()
        else:
            try:
                import neuravex
                size_clean = model_name.lower().replace("neuravex-", "").replace("neuravex_", "")
                self.model = neuravex.build_neuravex(size=size_clean).to(self.device).eval()
            except Exception:
                self.model = None

        # Camera intrinsics
        self.camera = camera or CameraIntrinsics(
            fx=1000.0, fy=1000.0, cx=960.0, cy=540.0, width=1920, height=1080, device=self.device
        )
        self.tracker = LiveObjectTracker()
        self.projector = Mask3DProjector(self.camera)
        self.marker_store = SpatialMarkerStore()
        self.counter = SpatialCounter()

    def analyze_image(
        self,
        image_input: Union[str, np.ndarray, Image.Image, torch.Tensor],
        conf_threshold: float = 0.25,
        target_size: Tuple[int, int] = (640, 640)
    ) -> Dict[str, Any]:
        """
        Runs comprehensive native 3D spatial perception on a single photo or image.
        """
        tensor, orig_rgb, (h_orig, w_orig) = ImageProcessor.load_image(
            image_input, target_size=target_size, device=self.device
        )

        t_start = time.time()
        boxes_3d: List[BoundingBox3D] = []
        dem_surface: Optional[NativeDEMSurface] = None

        if self.model is not None:
            with torch.no_grad():
                outputs = self.model(tensor, tasks=("det", "seg", "depth"))

            # Extract 2D/3D detections
            cls_logits = outputs.get("class_logits", None)
            depth_map = outputs.get("depth_map", None)
            pred_boxes = outputs.get("pred_boxes", None)
            pred_xyz = outputs.get("pred_xyz", None)
            pred_lwh = outputs.get("pred_lwh", None)
            pred_rot = outputs.get("pred_yaw_sincos", None)
            proto_masks = outputs.get("proto_masks", None)
            mask_coeffs = outputs.get("pred_mask_coeffs", None)

            # Fallback or synthetic metric depth if model output not dense
            if depth_map is None:
                depth_map_2d = torch.ones((target_size[1], target_size[0]), device=self.device) * 5.0
            else:
                depth_map_2d = torch.clamp(depth_map.squeeze(), min=0.1, max=100.0)
                if depth_map_2d.ndim == 3:
                    depth_map_2d = depth_map_2d[0]

            # Fit Native DEM Surface
            dem_surface = NativeDEMSurface(depth_map_2d.cpu(), cell_resolution_m=0.05)

            depth_h, depth_w = depth_map_2d.shape[-2:]
            cam_depth = self.camera.scale(depth_w / self.camera.width, depth_h / self.camera.height)

            # If detections exist, extract real 3D boxes
            if cls_logits is not None:
                probs = torch.sigmoid(cls_logits[0])
                scores, labels = probs.max(dim=-1)
                valid_idx = torch.where(scores > conf_threshold)[0]

                # Convert top detections into native 3D boxes
                for i in valid_idx[:25]:
                    score = float(scores[i].item())
                    label = int(labels[i].item())

                    mask_i = None
                    if proto_masks is not None and mask_coeffs is not None and i < mask_coeffs.shape[1]:
                        Hp, Wp = proto_masks.shape[-2:]
                        coeffs_i = mask_coeffs[0, i:i+1]
                        p_flat = proto_masks[0].flatten(1)
                        m_logits = torch.matmul(coeffs_i, p_flat).view(1, 1, Hp, Wp)
                        if (Hp, Wp) != (depth_h, depth_w):
                            m_logits = F.interpolate(m_logits, size=(depth_h, depth_w), mode="bilinear", align_corners=False)
                        mask_i = (torch.sigmoid(m_logits[0, 0]) > 0.5)

                    b3d: Optional[BoundingBox3D] = None
                    if mask_i is not None:
                        b3d = compute_lwh_from_mask_depth(mask_i, depth_map_2d, cam_depth)

                    if b3d is None and pred_boxes is not None and i < pred_boxes.shape[1]:
                        b_xy = pred_boxes[0, i]
                        sx = depth_w / float(target_size[0])
                        sy = depth_h / float(target_size[1])
                        x1 = int(torch.clamp(b_xy[0] * sx, 0, depth_w - 1).item())
                        y1 = int(torch.clamp(b_xy[1] * sy, 0, depth_h - 1).item())
                        x2 = int(torch.clamp(b_xy[2] * sx, 0, depth_w - 1).item())
                        y2 = int(torch.clamp(b_xy[3] * sy, 0, depth_h - 1).item())
                        if x2 > x1 + 2 and y2 > y1 + 2:
                            box_mask = torch.zeros_like(depth_map_2d, dtype=torch.bool)
                            box_mask[y1:y2, x1:x2] = True
                            b3d = compute_lwh_from_mask_depth(box_mask, depth_map_2d, cam_depth)

                    if b3d is None and pred_xyz is not None and pred_lwh is not None and i < pred_xyz.shape[1]:
                        c_xyz = pred_xyz[0, i]
                        s_lwh = torch.clamp(pred_lwh[0, i], min=0.05)
                        yaw_val = 0.0
                        if pred_rot is not None and i < pred_rot.shape[1]:
                            yaw_val = float(torch.atan2(pred_rot[0, i, 0], pred_rot[0, i, 1]).item())
                        b3d = BoundingBox3D(
                            center=c_xyz,
                            size_lwh=s_lwh,
                            yaw=yaw_val,
                            score=score,
                            class_id=label,
                            class_name=f"class_{label}",
                            device=str(self.device)
                        )

                    if b3d is None:
                        if pred_boxes is not None and i < pred_boxes.shape[1]:
                            b_xy = pred_boxes[0, i]
                            sx = depth_w / float(target_size[0])
                            sy = depth_h / float(target_size[1])
                            u_c = torch.clamp(0.5 * (b_xy[0] + b_xy[2]) * sx, 0, depth_w - 1)
                            v_c = torch.clamp(0.5 * (b_xy[1] + b_xy[3]) * sy, 0, depth_h - 1)
                            bw_px = torch.clamp(torch.abs(b_xy[2] - b_xy[0]) * sx, min=2.0)
                            bh_px = torch.clamp(torch.abs(b_xy[3] - b_xy[1]) * sy, min=2.0)
                            z_box = depth_map_2d[int(v_c.item()), int(u_c.item())]
                            center = cam_depth.unproject_pixels(u_c, v_c, z_box)
                            w_m = torch.clamp(bw_px * z_box / max(cam_depth.fx, 1e-6), min=0.05)
                            h_m = torch.clamp(bh_px * z_box / max(cam_depth.fy, 1e-6), min=0.05)
                            l_m = torch.clamp(torch.maximum(w_m, h_m), min=0.05)
                            lwh = torch.stack([l_m, w_m, h_m])
                        else:
                            z_est = float(torch.median(depth_map_2d).item())
                            u_c = torch.tensor(depth_w * 0.5, device=self.device)
                            v_c = torch.tensor(depth_h * 0.5, device=self.device)
                            center = cam_depth.unproject_pixels(u_c, v_c, torch.tensor(z_est, device=self.device))
                            lwh = torch.tensor([0.5, 0.5, 0.5], device=self.device)
                        b3d = BoundingBox3D(
                            center=center,
                            size_lwh=lwh,
                            yaw=0.0,
                            score=score,
                            class_id=label,
                            class_name=f"class_{label}",
                            device=str(self.device)
                        )
                    else:
                        b3d.score = score
                        b3d.class_id = label
                        b3d.class_name = f"class_{label}"

                    boxes_3d.append(b3d)

        latency_ms = (time.time() - t_start) * 1000.0

        # Assign persistent track IDs, update spatial memory, and run volumetric counter
        boxes_3d = self.tracker.update(boxes_3d)
        for b in boxes_3d:
            self.marker_store.mark_entity(
                entity_id=f"ent_{b.track_id}",
                name=f"{b.class_name}_{b.track_id}",
                box3d=b,
                category="analyzed"
            )
        count_report = self.counter.process_detections(boxes_3d)

        return {
            "image_size": (w_orig, h_orig),
            "latency_ms": round(latency_ms, 2),
            "num_detections": len(boxes_3d),
            "boxes_3d": [b.to_dict() for b in boxes_3d],
            "dem_metrics": {
                "min_elevation_m": round(dem_surface.min_elevation, 3) if dem_surface else 0.0,
                "max_elevation_m": round(dem_surface.max_elevation, 3) if dem_surface else 0.0,
                "mean_elevation_m": round(dem_surface.mean_elevation, 3) if dem_surface else 0.0,
            },
            "spatial_counts": count_report,
            "device": str(self.device),
        }

    def analyze_video(
        self,
        video_source: Union[str, int],
        output_path: Optional[str] = None,
        max_frames: Optional[int] = None,
        conf_threshold: float = 0.25
    ) -> Dict[str, Any]:
        """
        Runs continuous 3D spatial analysis frame-by-frame on video files or live camera feeds.
        """
        processor = VideoStreamProcessor(video_source)
        writer = VideoWriter(output_path, fps=processor.fps, frame_size=(processor.width, processor.height)) if output_path else None

        frame_results = []
        total_start = time.time()
        count = 0

        for frame_idx, frame_rgb in processor.frames(max_frames=max_frames):
            res = self.analyze_image(frame_rgb, conf_threshold=conf_threshold)
            res["frame_index"] = frame_idx
            frame_results.append(res)
            count += 1

            if writer is not None:
                # Annotate frame
                annotated = self._render_2d_3d_overlay(frame_rgb, res["boxes_3d"])
                writer.write_frame(annotated)

        processor.release()
        if writer is not None:
            writer.release()

        total_time = time.time() - total_start
        fps = count / max(total_time, 1e-6)

        return {
            "total_frames_processed": count,
            "fps": round(fps, 2),
            "total_time_seconds": round(total_time, 2),
            "output_video": output_path,
            "cumulative_counts": self.counter.class_counts,
            "active_zone_counts": {zid: z.total_count for zid, z in self.counter.zones.items()},
        }

    def _render_2d_3d_overlay(self, rgb: np.ndarray, boxes_3d_dict: List[Dict[str, Any]]) -> np.ndarray:
        """Draws spatial 3D information on top of an image frame."""
        vis = rgb.copy()
        for idx, b in enumerate(boxes_3d_dict):
            xyz = b["xyz"]
            lwh = b["lwh"]
            name = b["class_name"]
            score = b["score"]
            y_pos = 40 + idx * 28
            text = f"{name} {score:.2f} | Z:{xyz[2]:.1f}m | LWH:{lwh[0]:.1f}x{lwh[1]:.1f}x{lwh[2]:.1f}m"
            cv2.putText(vis, text, (30, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        return vis
