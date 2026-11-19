import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbone import ConvBNAct, RepBlock

class MultiLayerSegmentationHead(nn.Module):
    """
    Multi-layer dense segmentation head outputting:
      - semantic_masks: raw class logits (B, num_classes, H, W)
      - boundary_map: raw boundary logits (B, 1, H, W)
      - instance_embeddings: unit-normalized discriminative embeddings (B, embed_dim, H, W)
      - mask_quality: raw quality prediction logits (B, 1, H, W)
      - part_masks: optional part segmentation logits (B, parts, H, W)
      - proto_masks: instance mask prototypes (B, num_prototypes, H, W)
    """
    def __init__(self, in_channels: int, num_classes: int = 80, embed_dim: int = 16, num_parts: int = 16, num_prototypes: int = 32):
        super().__init__()
        c = in_channels
        self.num_prototypes = num_prototypes
        self.fuse_conv = nn.Sequential(
            ConvBNAct(c * 3, c, 3),
            RepBlock(c)
        )
        # Projections
        self.semantic_head = nn.Conv2d(c, num_classes, 1)
        self.boundary_head = nn.Conv2d(c, 1, 1)
        self.instance_head = nn.Conv2d(c, embed_dim, 1)
        self.quality_head = nn.Conv2d(c, 1, 1)
        self.parts_head = nn.Conv2d(c, num_parts, 1)
        self.proto_head = nn.Conv2d(c, num_prototypes, 1)

    def forward(self, q3, q4, q5, out_hw: tuple, active_outputs=None, proto_full_res: bool = True):
        """
        Args:
            out_hw: Target (H, W) spatial resolution.
            active_outputs: Optional collection of output keys to compute
                ("semantic", "boundary", "instance", "quality", "parts", "proto").
                If None, computes all outputs (backward-compatible default).
            proto_full_res: If False, keeps `proto_masks` at stride-8 feature resolution
                to drastically reduce VRAM and upsampling latency during inference.
        """
        f3 = q3
        f4 = F.interpolate(q4, size=q3.shape[-2:], mode="bilinear", align_corners=False)
        f5 = F.interpolate(q5, size=q3.shape[-2:], mode="bilinear", align_corners=False)
        feat = self.fuse_conv(torch.cat([f3, f4, f5], dim=1))

        active = set(active_outputs) if active_outputs is not None else {
            "semantic", "boundary", "instance", "quality", "parts", "proto"
        }
        out = {}

        if "semantic" in active:
            out["semantic_masks"] = F.interpolate(self.semantic_head(feat), size=out_hw, mode="bilinear", align_corners=False)
        if "boundary" in active:
            out["boundary_map"] = F.interpolate(self.boundary_head(feat), size=out_hw, mode="bilinear", align_corners=False)
        if "instance" in active:
            inst_raw = F.interpolate(self.instance_head(feat), size=out_hw, mode="bilinear", align_corners=False)
            out["instance_embeddings"] = F.normalize(inst_raw, dim=1)
        if "quality" in active:
            out["mask_quality"] = F.interpolate(self.quality_head(feat), size=out_hw, mode="bilinear", align_corners=False)
        if "parts" in active:
            out["part_masks"] = F.interpolate(self.parts_head(feat), size=out_hw, mode="bilinear", align_corners=False)
        if "proto" in active:
            proto_raw = self.proto_head(feat)
            if proto_full_res:
                out["proto_masks"] = F.interpolate(proto_raw, size=out_hw, mode="bilinear", align_corners=False)
            else:
                out["proto_masks"] = proto_raw

        return out
