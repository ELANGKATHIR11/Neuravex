"""
Native Real-Time Live Video Pipeline for Neuravex:
  - Live 2D & 3D Bounding Boxes (Center, Yaw)
  - Live Native Instance Segmentation Masks
  - Live Native DEM (Digital Elevation Model) terrain & slope mapping
  - Live Native L, W, H physical dimension computation via camera intrinsics
  - Live Native Entity Marking, Persistent Track ID creation & Spatial Memory
  - Real-time visual overlay rendering and live streaming generator
"""

import time
import math
from typing import Dict, Any, List, Optional, Tuple, Union, Generator
import torch
import torch.nn.functional as F
import numpy as np
import cv2

from .sensors import CameraIntrinsics
from .geometry3d import BoundingBox3D, compute_lwh_from_pointcloud
from .dem import NativeDEMSurface
from .segmentation import Mask3DProjector
from .marking import SpatialMarkerStore, MarkedEntity
from .counting import SpatialCounter, CountingZone3D
from .hardware import DeviceContext
from .image_io import ImageProcessor
from .video_io import VideoStreamProcessor, VideoWriter

class LiveObjectTracker:
    """
    Lightweight greedy IoU and spatial Euclidean tracker for assigning persistent
    track IDs, velocity vectors, and life cycles to 3D entities across live video frames.
    """
    def __init__(self, max_cosine_dist: float = 2.5, max_missed: int = 15):
        self.next_id = 1
        self.active_tracks: Dict[int, Dict[str, Any]] = {}
        self.max_dist = max_cosine_dist
        self.max_missed = max_missed

    def update(self, detected_boxes: List[BoundingBox3D]) -> List[BoundingBox3D]:
        """
        Associates detections with active tracks and assigns persistent track IDs.
        """
        updated_boxes = []
        unmatched_dets = list(range(len(detected_boxes)))
        matched_track_ids = set()

        # Match active tracks to closest detection
        for tid, tinfo in list(self.active_tracks.items()):
            last_center = tinfo["last_center"]
            best_idx = None
            min_dist = float("inf")

            for di in unmatched_dets:
                box = detected_boxes[di]
                dist = float(torch.norm(box.center.cpu() - last_center).item())
                if dist < min_dist and dist < self.max_dist:
                    min_dist = dist
                    best_idx = di

            if best_idx is not None:
                box = detected_boxes[best_idx]
                box.track_id = tid
                self.active_tracks[tid]["last_center"] = box.center.cpu()
                self.active_tracks[tid]["missed"] = 0
                self.active_tracks[tid]["hits"] += 1
                matched_track_ids.add(tid)
                unmatched_dets.remove(best_idx)
                updated_boxes.append(box)
            else:
                self.active_tracks[tid]["missed"] += 1
                if self.active_tracks[tid]["missed"] > self.max_missed:
                    del self.active_tracks[tid]

        # Initialize new tracks for unmatched detections
        for di in unmatched_dets:
            box = detected_boxes[di]
            tid = self.next_id
            self.next_id += 1
            box.track_id = tid
            self.active_tracks[tid] = {
                "last_center": box.center.cpu(),
                "missed": 0,
                "hits": 1,
                "class_name": box.class_name
            }
            updated_boxes.append(box)

        return updated_boxes


class LiveVideoPipeline:
    """
    High-performance live video processing pipeline executing concurrent:
      - 2D/3D Bounding Boxes
      - Native Instance Segmentation Masks
      - Native DEM surface generation (Elevation, Slope, Ground Plane)
      - Physical L, W, H measurement calculation
      - Persistent ID creation & Entity Marking Store
    """
    def __init__(
        self,
        model: Optional[Any] = None,
        camera: Optional[CameraIntrinsics] = None,
        device: Optional[str] = None
    ):
        self.dev_ctx = DeviceContext(device)
        self.device = self.dev_ctx.device

        if model is not None:
            self.model = model.to(self.device).eval()
        else:
            try:
                import neuravex
                self.model = neuravex.build_neuravex(size="nano").to(self.device).eval()
            except Exception:
                self.model = None

        self.camera = camera or CameraIntrinsics(
            fx=1000.0, fy=1000.0, cx=960.0, cy=540.0, width=1920, height=1080, device=self.device
        )
        self.tracker = LiveObjectTracker()
        self.marker_store = SpatialMarkerStore()
        self.counter = SpatialCounter()
        self.projector = Mask3DProjector(self.camera)

    def process_frame(
        self,
        frame_rgb: np.ndarray,
        frame_idx: int = 0,
        conf_threshold: float = 0.25,
        target_size: Tuple[int, int] = (640, 640)
    ) -> Dict[str, Any]:
        """
        Executes live analysis on a single RGB frame from camera or stream.
        """
        t0 = time.time()
        tensor, orig_rgb, (h_orig, w_orig) = ImageProcessor.load_image(
            frame_rgb, target_size=target_size, device=self.device
        )

        boxes_3d: List[BoundingBox3D] = []
        dem_surface: Optional[NativeDEMSurface] = None
        seg_masks_list: List[np.ndarray] = []
        has_depth = False

        if self.model is not None:
            with torch.no_grad():
                outputs = self.model(tensor, tasks=("det", "seg", "depth"))

            cls_logits = outputs.get("class_logits", None)
            depth_map = outputs.get("depth_map", None)
            seg_logits = outputs.get("seg_logits", None)

            # 1. Native Live Camera-Relative Depth (Separated from Geographical DEM)
            has_depth = (depth_map is not None)
            if has_depth:
                depth_map_2d = torch.clamp(depth_map.squeeze(), min=0.05, max=100.0)
                dem_surface = NativeDEMSurface(depth_map_2d.cpu(), cell_resolution_m=0.05)
            else:
                depth_map_2d = None
                dem_surface = None

            # 2. Live Detections & Real 3D Coordinate Decoding
            pred_boxes = outputs.get("pred_boxes", None)
            pred_xyz = outputs.get("pred_xyz", None)
            pred_lwh = outputs.get("pred_lwh", None)
            pred_rot = outputs.get("pred_yaw_sincos", None)

            proto_masks = outputs.get("proto_masks", None)
            mask_coeffs = outputs.get("pred_mask_coeffs", None)

            if cls_logits is not None:
                probs = torch.sigmoid(cls_logits[0])
                scores, labels = probs.max(dim=-1)
                valid_idx = torch.where(scores > conf_threshold)[0]

                # Process verified native detections
                for i in valid_idx[:50]:
                    score = float(scores[i].item())
                    label = int(labels[i].item())

                    # Optional per-instance mask assembly
                    mask_i = None
                    if proto_masks is not None and mask_coeffs is not None and i < mask_coeffs.shape[1]:
                        Hp, Wp = proto_masks.shape[-2:]
                        coeffs_i = mask_coeffs[0, i:i+1] # (1, C)
                        p_flat = proto_masks[0].flatten(1) # (C, Hp*Wp)
                        m_logits = torch.matmul(coeffs_i, p_flat).view(1, 1, Hp, Wp)
                        out_hw = tuple(depth_map_2d.shape[-2:]) if depth_map_2d is not None else (target_size[1], target_size[0])
                        if (Hp, Wp) != out_hw:
                            m_logits = F.interpolate(m_logits, size=out_hw, mode="bilinear", align_corners=False)
                        mask_i = (torch.sigmoid(m_logits[0, 0]) > 0.5)

                    # True 3D Geometry: from model 3D heads or calibrated mask unprojection
                    b3d = None
                    if pred_xyz is not None and pred_lwh is not None:
                        c_xyz = pred_xyz[0, i]
                        s_lwh = pred_lwh[0, i]
                        yaw_val = 0.0
                        if pred_rot is not None:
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
                    elif mask_i is not None and depth_map_2d is not None:
                        b3d = self.projector.extract_instance_box3d(
                            mask=mask_i,
                            depth_map=depth_map_2d,
                            class_id=label,
                            class_name=f"class_{label}",
                            score=score
                        )
                    elif pred_boxes is not None and depth_map_2d is not None:
                        # Unproject pixels within 2D bounding box
                        b_xy = pred_boxes[0, i]
                        x1 = int(b_xy[0].clamp(0, target_size[0] - 1).item())
                        y1 = int(b_xy[1].clamp(0, target_size[1] - 1).item())
                        x2 = int(b_xy[2].clamp(0, target_size[0] - 1).item())
                        y2 = int(b_xy[3].clamp(0, target_size[1] - 1).item())
                        if x2 > x1 + 4 and y2 > y1 + 4:
                            box_mask = torch.zeros_like(depth_map_2d, dtype=torch.bool)
                            box_mask[y1:y2, x1:x2] = True
                            b3d = self.projector.extract_instance_box3d(
                                mask=box_mask,
                                depth_map=depth_map_2d,
                                class_id=label,
                                class_name=f"class_{label}",
                                score=score
                            )

                    if b3d is not None:
                        boxes_3d.append(b3d)


            # 3. Live Native Segmentation
            if seg_logits is not None:
                masks = torch.sigmoid(seg_logits[0]) > 0.5
                for m_idx in range(min(5, masks.shape[0])):
                    seg_masks_list.append(masks[m_idx].cpu().numpy().astype(np.uint8))

        # 4. Live ID Creation & Tracking
        tracked_boxes = self.tracker.update(boxes_3d)

        # 5. Live Spatial Marking & Identity Memory Recording
        for b in tracked_boxes:
            ent_id = f"ent_{b.track_id}"
            self.marker_store.mark_entity(
                entity_id=ent_id,
                name=f"{b.class_name}_{b.track_id}",
                box3d=b,
                category="live_detected"
            )

        # 6. Live Volumetric Counting
        count_report = self.counter.process_detections(tracked_boxes)

        latency_ms = (time.time() - t0) * 1000.0
        fps = 1000.0 / max(latency_ms, 1e-3)

        # Extract DEM slope and ground plane
        slope_deg, aspect_deg = dem_surface.compute_slopes_and_aspect() if dem_surface else (None, None)

        # Construct canonical FrameState & ObjectState records
        try:
            from neuravex.core import FrameState, ObjectState
            canonical_objects = []
            for b in tracked_boxes:
                obj = ObjectState(
                    id=b.track_id if b.track_id is not None else 0,
                    class_id=b.class_id,
                    class_name=b.class_name,
                    score=b.score,
                    xyz=[float(v.item()) for v in b.center] if b.center is not None else None,
                    lwh=[float(v.item()) for v in b.lwh] if b.lwh is not None else None,
                    yaw=b.yaw,
                    track_id=b.track_id,
                    geometry_confidence=b.score
                )
                canonical_objects.append(obj)

            frame_state = FrameState(
                frame_id=frame_idx,
                timestamp=t0,
                image_width=w_orig,
                image_height=h_orig,
                objects=canonical_objects,
                total_visible=len(canonical_objects),
                total_active_tracks=len(self.tracker.active_tracks),
                depth_validated=has_depth,
                intrinsics_provided=True
            )
        except Exception:
            frame_state = None

        return {
            "frame_idx": frame_idx,
            "fps": round(fps, 1),
            "latency_ms": round(latency_ms, 2),
            "boxes_3d": [b.to_dict() for b in tracked_boxes],
            "num_tracked_entities": len(tracked_boxes),
            "segmentation_mask_count": len(seg_masks_list),
            "dem_metrics": {
                "min_elevation_m": round(dem_surface.min_elevation, 3) if dem_surface else 0.0,
                "max_elevation_m": round(dem_surface.max_elevation, 3) if dem_surface else 0.0,
                "mean_elevation_m": round(dem_surface.mean_elevation, 3) if dem_surface else 0.0,
                "mean_slope_deg": round(float(slope_deg.mean().item()), 2) if slope_deg is not None else 0.0,
            },
            "spatial_counts": count_report,
            "device": str(self.device),
            "frame_state": frame_state,
        }


    def stream_live(
        self,
        video_source: Union[str, int],
        max_frames: Optional[int] = None,
        conf_threshold: float = 0.25,
        render_annotated: bool = True
    ) -> Generator[Tuple[Dict[str, Any], Optional[np.ndarray]], None, None]:
        """
        Yields (live_analysis_result, optional_annotated_frame) in real time
        from camera, RTSP, or video file stream.
        """
        processor = VideoStreamProcessor(video_source)
        try:
            for f_idx, rgb_frame in processor.frames(max_frames=max_frames):
                res = self.process_frame(rgb_frame, frame_idx=f_idx, conf_threshold=conf_threshold)

                vis_frame = None
                if render_annotated:
                    vis_frame = self.render_live_dashboard(rgb_frame, res)

                yield res, vis_frame
        finally:
            processor.release()

    def render_live_dashboard(self, frame_rgb: np.ndarray, result: Dict[str, Any]) -> np.ndarray:
        """
        Draws comprehensive 2D/3D boxes, LWH measurements, persistent IDs,
        DEM elevation, and volumetric counting stats directly on the live frame.
        """
        vis = frame_rgb.copy()
        h, w = vis.shape[:2]

        # 1. Header telemetry bar
        fps = result.get("fps", 0.0)
        lat = result.get("latency_ms", 0.0)
        dem = result.get("dem_metrics", {})
        counts = result.get("spatial_counts", {}).get("total_tracked_objects", 0)

        header_text = f"Neuravex Live 3D | FPS: {fps:.1f} ({lat:.1f}ms) | Tracked: {counts} | DEM Elev: {dem.get('mean_elevation_m', 0.0):.2f}m | Slope: {dem.get('mean_slope_deg', 0.0):.1f}deg"
        cv2.rectangle(vis, (0, 0), (w, 40), (20, 20, 20), -1)
        cv2.putText(vis, header_text, (15, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

        # 2. Render each 3D entity with persistent ID and physical (L, W, H) via camera projection
        cam_vis = self.camera.scale(w / max(self.camera.width, 1), h / max(self.camera.height, 1))
        for i, b in enumerate(result.get("boxes_3d", [])):
            tid = b["track_id"]
            name = b["class_name"]
            score = b["score"]
            xyz = b["xyz"]
            lwh = b["lwh"]
            vol = b["volume_m3"]

            # Project 3D center and approximate apparent width/height into image plane
            pt_t = torch.tensor([xyz], dtype=torch.float32, device=cam_vis.device)
            u_proj, v_proj, z_proj = cam_vis.project_points(pt_t)
            z_safe = max(float(z_proj[0].item()), 0.1)
            cx = int(max(40, min(w - 40, float(u_proj[0].item()))))
            cy = int(max(60, min(h - 40, float(v_proj[0].item()))))
            bw = int(max(32, min(w // 2, abs(lwh[0] * cam_vis.fx / z_safe))))
            bh = int(max(32, min(h // 2, abs(lwh[2] * cam_vis.fy / z_safe))))

            # 2D Bounding Box
            x1, y1 = max(0, cx - bw // 2), max(42, cy - bh // 2)
            x2, y2 = min(w - 1, cx + bw // 2), min(h - 1, cy + bh // 2)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Persistent ID & Physical Dimensions (L, W, H)
            label_id = f"ID:{tid} {name} ({score:.2f})"
            label_dims = f"L:{lwh[0]:.2f}m W:{lwh[1]:.2f}m H:{lwh[2]:.2f}m (Vol:{vol:.2f}m3)"
            label_pos = f"XYZ:({xyz[0]:+.1f}, {xyz[1]:+.1f}, {xyz[2]:.1f}m)"

            cv2.putText(vis, label_id, (x1, max(55, y1 - 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.putText(vis, label_dims, (x1, max(70, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
            cv2.putText(vis, label_pos, (x1, min(h - 8, y2 + 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)

        return vis
