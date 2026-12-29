"""Generic region-level vision workload adapter interface and external captioner bridge."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from vision_bench.batching.types import ImageRegions, RegionBox


@dataclass
class RegionTaskPrediction:
    """Unified region-level workload output preserving exact image/region identity and ordering."""

    image_id: str
    region_id: str
    original_index: int
    bbox_xyxy: tuple[int, int, int, int]
    feature_vector: np.ndarray | None = None
    global_local_cosine: float | None = None
    fallback_triggered: bool = False
    text_output: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class WorkloadRunTelemetry:
    """Stage-level timing and memory telemetry for a multi-region vision workload execution."""

    mode: str
    precision: str
    crop_batch_size: int
    num_images: int
    num_regions: int
    full_image_encode_ms: float
    focal_crop_encode_ms: float
    fusion_and_pool_ms: float
    fallback_ms: float
    total_ms: float
    regions_per_sec: float
    peak_memory_mb: float
    peak_reserved_mb: float
    fallback_count: int = 0
    predictions: list[RegionTaskPrediction] = field(default_factory=list)


@dataclass
class WorkloadParityAudit:
    """Ordering, feature consistency, and optional text exact-match parity audit."""

    reference_mode: str
    candidate_mode: str
    num_reference: int
    num_candidate: int
    missing_predictions: int
    extra_predictions: int
    ordering_exact: bool
    id_mapping_exact: bool
    feature_cosine_mean: float | None
    feature_cosine_min: float | None
    feature_l2_mean: float | None
    feature_l2_max: float | None
    text_exact_match_rate: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_workload_parity(
    reference: WorkloadRunTelemetry,
    candidate: WorkloadRunTelemetry,
) -> WorkloadParityAudit:
    """Verify exact region ordering, ID mapping, feature cosine consistency, and text parity."""
    ref_keys = [(p.image_id, p.region_id, p.original_index) for p in reference.predictions]
    cand_keys = [(p.image_id, p.region_id, p.original_index) for p in candidate.predictions]

    ref_set = set(ref_keys)
    cand_set = set(cand_keys)
    missing = len(ref_set - cand_set)
    extra = len(cand_set - ref_set)
    ordering_exact = ref_keys == cand_keys
    id_mapping_exact = ref_set == cand_set and len(ref_keys) == len(cand_keys)

    cand_map = {(p.image_id, p.region_id, p.original_index): p for p in candidate.predictions}
    cos_vals: list[float] = []
    l2_vals: list[float] = []
    text_matches: list[bool] = []

    for rp in reference.predictions:
        key = (rp.image_id, rp.region_id, rp.original_index)
        cp = cand_map.get(key)
        if cp is None:
            continue
        if rp.feature_vector is not None and cp.feature_vector is not None:
            a = rp.feature_vector.astype(np.float64)
            b = cp.feature_vector.astype(np.float64)
            denom = max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12)
            cos_vals.append(float(np.clip(np.dot(a, b) / denom, -1.0, 1.0)))
            l2_vals.append(float(np.linalg.norm(b - a)))
        if rp.text_output is not None and cp.text_output is not None:
            text_matches.append(rp.text_output.strip() == cp.text_output.strip())

    return WorkloadParityAudit(
        reference_mode=reference.mode,
        candidate_mode=candidate.mode,
        num_reference=len(reference.predictions),
        num_candidate=len(candidate.predictions),
        missing_predictions=missing,
        extra_predictions=extra,
        ordering_exact=ordering_exact,
        id_mapping_exact=id_mapping_exact,
        feature_cosine_mean=float(np.mean(cos_vals)) if cos_vals else None,
        feature_cosine_min=float(np.min(cos_vals)) if cos_vals else None,
        feature_l2_mean=float(np.mean(l2_vals)) if l2_vals else None,
        feature_l2_max=float(np.max(l2_vals)) if l2_vals else None,
        text_exact_match_rate=float(np.mean(text_matches)) if text_matches else None,
    )


class RegionWorkloadAdapter(ABC):
    """Abstract contract for two-stage shared-image + batched-crop region vision workloads."""

    @abstractmethod
    def run_workload(
        self,
        images_regions: list[ImageRegions],
        *,
        mode: str = "shared_batched",
        crop_batch_size: int = 8,
        precision: str = "fp32",
        adaptive_threshold: float | None = None,
    ) -> WorkloadRunTelemetry:
        """Execute a multi-image, variable-box region workload under the specified scheduling mode."""


class ExternalRegionCaptionerAdapter(RegionWorkloadAdapter):
    """Optional runtime bridge for external region captioners exposing predict / predict_image.

    Accepts any local model object implementing:
      - `predict(image, bbox_xywh, config) -> dict` with `'caption'`
      - `predict_image(image, bboxes_xywh, config, crop_batch_size=...) -> list[dict]`
    without embedding or coupling to any external private codebase.
    """

    def __init__(
        self,
        model_obj: Any,
        method_config: dict[str, Any],
        device_sync_fn: Callable[[], None] | None = None,
    ) -> None:
        if not (hasattr(model_obj, "predict") and hasattr(model_obj, "predict_image")):
            raise TypeError(
                "External captioner object must expose both `predict(image, bbox, config)` "
                "and `predict_image(image, bboxes, config, crop_batch_size=...)`."
            )
        self.model_obj = model_obj
        self.method_config = dict(method_config)
        self.device_sync_fn = device_sync_fn

    def _xyxy_to_xywh(self, box: RegionBox, image: Image.Image) -> tuple[float, float, float, float]:
        w, h = image.size
        x1 = max(0.0, min(float(w), box.x1))
        y1 = max(0.0, min(float(h), box.y1))
        x2 = max(x1 + 1.0, min(float(w), box.x2))
        y2 = max(y1 + 1.0, min(float(h), box.y2))
        return (x1, y1, x2 - x1, y2 - y1)

    def run_workload(
        self,
        images_regions: list[ImageRegions],
        *,
        mode: str = "shared_batched",
        crop_batch_size: int = 8,
        precision: str = "fp32",
        adaptive_threshold: float | None = None,
    ) -> WorkloadRunTelemetry:
        import time

        if crop_batch_size < 1:
            raise ValueError("crop_batch_size must be >= 1")

        preds: list[RegionTaskPrediction] = []
        global_idx = 0
        t0 = time.perf_counter()

        for item in images_regions:
            if not item.regions:
                continue
            xywh_boxes = [self._xyxy_to_xywh(b, item.image) for b in item.regions]
            if mode == "sequential":
                raw_outputs = [
                    self.model_obj.predict(item.image, xywh, self.method_config)
                    for xywh in xywh_boxes
                ]
            else:
                raw_outputs = self.model_obj.predict_image(
                    item.image,
                    xywh_boxes,
                    self.method_config,
                    crop_batch_size=crop_batch_size,
                )

            for box, out in zip(item.regions, raw_outputs, strict=True):
                preds.append(
                    RegionTaskPrediction(
                        image_id=item.image_id,
                        region_id=box.region_id,
                        original_index=global_idx,
                        bbox_xyxy=(int(box.x1), int(box.y1), int(box.x2), int(box.y2)),
                        text_output=str(out.get("caption", "")),
                        metadata={
                            "detail_active": out.get("detail_active"),
                            "detail_weight": out.get("detail_weight"),
                        },
                    )
                )
                global_idx += 1

        if self.device_sync_fn is not None:
            self.device_sync_fn()
        total_ms = (time.perf_counter() - t0) * 1000.0
        n_reg = len(preds)
        return WorkloadRunTelemetry(
            mode=mode,
            precision=precision,
            crop_batch_size=crop_batch_size,
            num_images=len(images_regions),
            num_regions=n_reg,
            full_image_encode_ms=0.0,
            focal_crop_encode_ms=0.0,
            fusion_and_pool_ms=0.0,
            fallback_ms=0.0,
            total_ms=total_ms,
            regions_per_sec=(n_reg / (total_ms / 1000.0)) if total_ms > 0 else 0.0,
            peak_memory_mb=0.0,
            peak_reserved_mb=0.0,
            predictions=preds,
        )
