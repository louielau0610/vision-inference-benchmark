"""Tests for Phase 6 region-level vision workload adapters, ordering parity, and external bridge."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from vision_bench.batching.types import ImageRegions, RegionBox
from vision_bench.models.registry import load_model
from vision_bench.workloads import (
    ExternalRegionCaptionerAdapter,
    SharedImageViTRegionAdapter,
    verify_workload_parity,
)


def _make_img(w: int, h: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8), mode="RGB")


class _MockExternalCaptioner:
    """Deterministic stub mimicking predict(image, xywh, cfg) & predict_image(..., crop_batch_size)."""

    def predict(self, image: Image.Image, bbox_xywh: tuple[float, ...], config: dict[str, Any]) -> dict[str, Any]:
        x, y, w, h = [round(v, 1) for v in bbox_xywh]
        return {
            "caption": f"region at {x},{y} size {w}x{h} [{config.get('id', 'base')}]",
            "detail_active": w * h < 4000,
            "detail_weight": 0.5,
        }

    def predict_image(
        self,
        image: Image.Image,
        bboxes_xywh: list[tuple[float, ...]],
        config: dict[str, Any],
        *,
        crop_batch_size: int = 8,
    ) -> list[dict[str, Any]]:
        assert crop_batch_size >= 1
        return [self.predict(image, b, config) for b in bboxes_xywh]


def test_external_captioner_adapter_ordering_and_exact_text_parity() -> None:
    stub = _MockExternalCaptioner()
    adapter = ExternalRegionCaptionerAdapter(stub, method_config={"id": "dual_view"})

    workload = [
        ImageRegions(
            "scene_a",
            _make_img(200, 150, 1),
            [RegionBox("r0", 10, 10, 80, 70), RegionBox("r1", 90, 40, 190, 140)],
        ),
        ImageRegions("scene_empty", _make_img(100, 100, 2), []),
        ImageRegions(
            "scene_b",
            _make_img(240, 180, 3),
            [RegionBox("r2", 0, 0, 60, 60)],
        ),
    ]

    seq = adapter.run_workload(workload, mode="sequential", crop_batch_size=1)
    batched = adapter.run_workload(workload, mode="shared_batched", crop_batch_size=4)

    audit = verify_workload_parity(seq, batched)
    assert audit.num_reference == 3
    assert audit.missing_predictions == 0
    assert audit.ordering_exact is True
    assert audit.id_mapping_exact is True
    assert audit.text_exact_match_rate == 1.0

    with pytest.raises(TypeError, match="must expose both"):
        ExternalRegionCaptionerAdapter(object(), method_config={})


def test_shared_image_vit_adapter_parity_and_variable_boxes() -> None:
    loaded = load_model("vit_b_16", pretrained=False, device="cpu")
    adapter = SharedImageViTRegionAdapter(loaded, device=torch.device("cpu"))

    workload = [
        ImageRegions(
            "img_0",
            _make_img(160, 120, 11),
            [
                RegionBox("b0", 10, 10, 70, 70),
                RegionBox("b1", 50, 20, 150, 110),
                RegionBox("b2", -10, 0, 40, 60),  # partially OOB -> clamped
            ],
        ),
        ImageRegions(
            "img_1",
            _make_img(128, 128, 12),
            [RegionBox("b3", 20, 20, 100, 100)],
        ),
    ]

    ref = adapter.run_workload(workload, mode="sequential", crop_batch_size=1, precision="fp32")
    shared = adapter.run_workload(workload, mode="shared_batched", crop_batch_size=2, precision="fp32")

    audit = verify_workload_parity(ref, shared)
    assert audit.num_reference == 4
    assert audit.missing_predictions == 0
    assert audit.ordering_exact is True
    assert audit.id_mapping_exact is True
    assert audit.feature_cosine_mean is not None and audit.feature_cosine_mean > 0.9999
    assert audit.feature_l2_max is not None and audit.feature_l2_max < 1e-4
