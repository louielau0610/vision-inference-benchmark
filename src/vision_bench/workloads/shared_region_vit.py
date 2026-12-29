"""Public two-stage shared-image + batched focal-crop ViT region visual encoder workload."""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from vision_bench.batching.types import ImageRegions
from vision_bench.batching.validation import validate_box
from vision_bench.metrics.timing import cuda_sync, get_peak_memory_mb
from vision_bench.models.registry import LoadedModel
from vision_bench.workloads.adapter import (
    RegionTaskPrediction,
    RegionWorkloadAdapter,
    WorkloadRunTelemetry,
)


def _expand_crop_xyxy(
    box_xyxy: tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    scale: float = 1.2,
) -> tuple[int, int, int, int]:
    """Expand a box around its center by `scale` and clamp to image bounds."""
    x1, y1, x2, y2 = box_xyxy
    bw = x2 - x1
    bh = y2 - y1
    dx = bw * (scale - 1.0) / 2.0
    dy = bh * (scale - 1.0) / 2.0
    nx1 = max(0, int(math.floor(x1 - dx)))
    ny1 = max(0, int(math.floor(y1 - dy)))
    nx2 = min(img_w, int(math.ceil(x2 + dx)))
    ny2 = min(img_h, int(math.ceil(y2 + dy)))
    return (nx1, ny1, max(nx1 + 1, nx2), max(ny1 + 1, ny2))


class SharedImageViTRegionAdapter(RegionWorkloadAdapter):
    """Public two-stage multi-region visual encoder built on torchvision ViT-B/16.

    Mirrors real region-level vision-language serving pipelines:
      1. Shared Full-Image Feature Extraction: encodes each image ONCE into 14x14 ViT patch tokens
         and performs area-weighted patch-grid RoI pooling per bounding box (global view).
      2. Batched Focal Crop Encoding: crops expanded 1.2x focal boxes and encodes them in
         configurable `crop_batch_size` micro-batches (local detail view).
      3. Dual-View Feature Fusion + Optional Adaptive View-Disagreement Precision Fallback:
         fuses normalized global and local features; optionally re-encodes regions whose
         global/local cosine agreement falls below `adaptive_threshold` in strict FP32.
    """

    def __init__(
        self,
        loaded_vit: LoadedModel,
        device: torch.device,
        focal_scale: float = 1.2,
    ) -> None:
        if loaded_vit.spec.name != "vit_b_16":
            raise ValueError(
                f"SharedImageViTRegionAdapter expects 'vit_b_16', got '{loaded_vit.spec.name}'"
            )
        self.loaded = loaded_vit
        self.model = loaded_vit.model.eval().to(device)
        self.device = device
        self.focal_scale = float(focal_scale)
        self.grid_size = loaded_vit.spec.input_size // 16  # 224 // 16 = 14

    def _encode_vit_tokens(self, x: torch.Tensor, precision: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cls_tokens [B, D], patch_grid [B, D, Gh, Gw]) from frozen ViT-B/16."""
        if precision == "fp16_amp" and self.device.type == "cuda":
            ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        elif precision == "bf16_amp":
            ctx = torch.amp.autocast(
                device_type="cuda" if self.device.type == "cuda" else "cpu",
                dtype=torch.bfloat16,
            )
        else:
            ctx = torch.amp.autocast(
                device_type="cuda" if self.device.type == "cuda" else "cpu",
                enabled=False,
            )

        with ctx:
            # Standard torchvision VisionTransformer token path
            inp = self.model._process_input(x)
            n = inp.shape[0]
            batch_class_token = self.model.class_token.expand(n, -1, -1)
            seq = torch.cat([batch_class_token, inp], dim=1)
            encoded = self.model.encoder(seq)  # [B, 1 + 196, 768]

        cls_tok = encoded[:, 0, :].float()
        patch_toks = encoded[:, 1:, :].float()
        bsz, _, dim = patch_toks.shape
        patch_grid = patch_toks.transpose(1, 2).reshape(bsz, dim, self.grid_size, self.grid_size)
        return cls_tok, patch_grid

    def _pool_patch_grid(
        self,
        patch_grid: torch.Tensor,  # [1, D, G, G]
        box_xyxy: tuple[int, int, int, int],
        img_w: int,
        img_h: int,
    ) -> torch.Tensor:
        """Area-weighted patch-grid RoI pooling over normalized bounding box coordinates."""
        g = self.grid_size
        gx1 = max(0, min(g - 1, int(math.floor(box_xyxy[0] / img_w * g))))
        gy1 = max(0, min(g - 1, int(math.floor(box_xyxy[1] / img_h * g))))
        gx2 = max(gx1 + 1, min(g, int(math.ceil(box_xyxy[2] / img_w * g))))
        gy2 = max(gy1 + 1, min(g, int(math.ceil(box_xyxy[3] / img_h * g))))
        pooled = patch_grid[0, :, gy1:gy2, gx1:gx2].mean(dim=(1, 2))
        return F.normalize(pooled, dim=-1, eps=1e-8)

    def _preprocess_image_direct(self, img: Image.Image) -> torch.Tensor:
        return self.loaded.preprocess_crop_pil(img)

    @torch.inference_mode()
    def run_workload(
        self,
        images_regions: list[ImageRegions],
        *,
        mode: str = "shared_batched",
        crop_batch_size: int = 8,
        precision: str = "fp32",
        adaptive_threshold: float | None = None,
    ) -> WorkloadRunTelemetry:
        """Execute shared-image or sequential multi-region dual-view encoding with full telemetry."""
        if crop_batch_size < 1:
            raise ValueError("crop_batch_size must be >= 1")
        if mode not in {"sequential", "shared_sequential", "shared_batched", "adaptive_view"}:
            raise ValueError(f"Unsupported workload mode '{mode}'")

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

        full_ms = 0.0
        crop_ms = 0.0
        fusion_ms = 0.0
        fallback_ms = 0.0
        fallback_count = 0
        preds: list[RegionTaskPrediction] = []
        global_idx = 0

        t_total0 = time.perf_counter()

        for item in images_regions:
            img = item.image.convert("RGB") if item.image.mode != "RGB" else item.image
            w, h = img.size

            valid_items: list[tuple[str, int, tuple[int, int, int, int]]] = []
            for box in item.regions:
                clamped, _, _ = validate_box(box, w, h)
                if clamped is not None:
                    valid_items.append((box.region_id, global_idx, clamped))
                global_idx += 1

            if not valid_items:
                continue

            if mode == "sequential":
                # Re-encode full image + single focal crop independently per box (baseline)
                for reg_id, orig_idx, clamped in valid_items:
                    t0 = time.perf_counter()
                    full_t = self._preprocess_image_direct(img).unsqueeze(0).to(self.device)
                    _, patch_grid = self._encode_vit_tokens(full_t, precision)
                    cuda_sync(self.device)
                    full_ms += (time.perf_counter() - t0) * 1000.0

                    t1 = time.perf_counter()
                    exp_box = _expand_crop_xyxy(clamped, w, h, self.focal_scale)
                    crop_t = (
                        self._preprocess_image_direct(img.crop(exp_box)).unsqueeze(0).to(self.device)
                    )
                    cls_local, _ = self._encode_vit_tokens(crop_t, precision)
                    cuda_sync(self.device)
                    crop_ms += (time.perf_counter() - t1) * 1000.0

                    t2 = time.perf_counter()
                    g_feat = self._pool_patch_grid(patch_grid, clamped, w, h)
                    l_feat = F.normalize(cls_local[0], dim=-1, eps=1e-8)
                    gl_cos = float(torch.dot(g_feat, l_feat).item())
                    fused = F.normalize(0.5 * g_feat + 0.5 * l_feat, dim=-1, eps=1e-8)
                    cuda_sync(self.device)
                    fusion_ms += (time.perf_counter() - t2) * 1000.0

                    preds.append(
                        RegionTaskPrediction(
                            image_id=item.image_id,
                            region_id=reg_id,
                            original_index=orig_idx,
                            bbox_xyxy=clamped,
                            feature_vector=fused.cpu().numpy().astype(np.float32),
                            global_local_cosine=gl_cos,
                            fallback_triggered=False,
                        )
                    )
                continue

            # Shared full-image feature extraction (ONCE per image!)
            t0 = time.perf_counter()
            full_t = self._preprocess_image_direct(img).unsqueeze(0).to(self.device)
            _, patch_grid = self._encode_vit_tokens(full_t, precision)
            cuda_sync(self.device)
            full_ms += (time.perf_counter() - t0) * 1000.0

            # Batched (or B=1 for shared_sequential) focal crop visual encoding
            eff_bs = 1 if mode == "shared_sequential" else crop_batch_size
            t1 = time.perf_counter()
            crop_tensors = [
                self._preprocess_image_direct(img.crop(_expand_crop_xyxy(clamped, w, h, self.focal_scale)))
                for _, _, clamped in valid_items
            ]
            local_feats_list: list[torch.Tensor] = []
            for start in range(0, len(crop_tensors), eff_bs):
                batch_c = torch.stack(crop_tensors[start : start + eff_bs], dim=0).to(self.device)
                cls_b, _ = self._encode_vit_tokens(batch_c, precision)
                local_feats_list.append(F.normalize(cls_b, dim=-1, eps=1e-8))
            local_feats = torch.cat(local_feats_list, dim=0)  # [R, D]
            cuda_sync(self.device)
            crop_ms += (time.perf_counter() - t1) * 1000.0

            # Global RoI pooling + dual-view fusion
            t2 = time.perf_counter()
            global_feats = torch.stack(
                [self._pool_patch_grid(patch_grid, clamped, w, h) for _, _, clamped in valid_items],
                dim=0,
            )
            gl_cosines = torch.sum(global_feats * local_feats, dim=-1)  # [R]
            fused_feats = F.normalize(0.5 * global_feats + 0.5 * local_feats, dim=-1, eps=1e-8)
            cuda_sync(self.device)
            fusion_ms += (time.perf_counter() - t2) * 1000.0

            # Optional adaptive precision fallback based on global/local view disagreement
            fb_flags = [False] * len(valid_items)
            if mode == "adaptive_view" and adaptive_threshold is not None and precision != "fp32":
                t_fb0 = time.perf_counter()
                uncertain_idx = torch.nonzero(gl_cosines < adaptive_threshold, as_tuple=False).squeeze(-1)
                k = int(uncertain_idx.numel())
                if k > 0:
                    fallback_count += k
                    # Re-encode full image once in strict FP32 + only uncertain crops in FP32
                    _, pg_fp32 = self._encode_vit_tokens(full_t, "fp32")
                    idx_list = uncertain_idx.cpu().tolist()
                    sub_crops = torch.stack([crop_tensors[i] for i in idx_list], dim=0).to(self.device)
                    cls_fp32, _ = self._encode_vit_tokens(sub_crops, "fp32")
                    l_fp32 = F.normalize(cls_fp32, dim=-1, eps=1e-8)
                    for pos, r_i in enumerate(idx_list):
                        clamped = valid_items[r_i][2]
                        g_fp32 = self._pool_patch_grid(pg_fp32, clamped, w, h)
                        fused_feats[r_i] = F.normalize(0.5 * g_fp32 + 0.5 * l_fp32[pos], dim=-1, eps=1e-8)
                        gl_cosines[r_i] = torch.dot(g_fp32, l_fp32[pos])
                        fb_flags[r_i] = True
                cuda_sync(self.device)
                fallback_ms += (time.perf_counter() - t_fb0) * 1000.0

            fused_np = fused_feats.cpu().numpy().astype(np.float32)
            cos_np = gl_cosines.cpu().numpy()
            for i, (reg_id, orig_idx, clamped) in enumerate(valid_items):
                preds.append(
                    RegionTaskPrediction(
                        image_id=item.image_id,
                        region_id=reg_id,
                        original_index=orig_idx,
                        bbox_xyxy=clamped,
                        feature_vector=fused_np[i],
                        global_local_cosine=float(cos_np[i]),
                        fallback_triggered=fb_flags[i],
                    )
                )

        preds.sort(key=lambda p: p.original_index)
        cuda_sync(self.device)
        total_ms = (time.perf_counter() - t_total0) * 1000.0
        peak_alloc, peak_res = get_peak_memory_mb(self.device)

        return WorkloadRunTelemetry(
            mode=mode,
            precision=precision,
            crop_batch_size=crop_batch_size,
            num_images=len(images_regions),
            num_regions=len(preds),
            full_image_encode_ms=full_ms,
            focal_crop_encode_ms=crop_ms,
            fusion_and_pool_ms=fusion_ms,
            fallback_ms=fallback_ms,
            total_ms=total_ms,
            regions_per_sec=(len(preds) / (total_ms / 1000.0)) if total_ms > 0 else 0.0,
            peak_memory_mb=peak_alloc,
            peak_reserved_mb=peak_res,
            fallback_count=fallback_count,
            predictions=preds,
        )
