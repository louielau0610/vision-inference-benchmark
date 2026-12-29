"""Comprehensive tests for region-level batched inference parity and all 8 edge cases."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from vision_bench.batching import (
    REGION_STRATEGIES,
    ImageRegions,
    RegionBatchEngine,
    RegionBox,
    verify_region_parity,
)
from vision_bench.models.registry import IMAGENET_MEAN, IMAGENET_STD, LoadedModel, ModelSpec


class _TinyDeterministicCNN(nn.Module):
    """Fast deterministic CNN for unit tests (no weight download required)."""

    def __init__(self, num_classes: int = 16) -> None:
        super().__init__()
        torch.manual_seed(123)
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(8, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _make_tiny_loaded_model() -> LoadedModel:
    spec = ModelSpec(
        name="tiny_test_cnn",
        family="cnn",
        weights_name="unit_test",
        input_size=64,
        resize_size=64,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        num_classes=16,
    )
    model = _TinyDeterministicCNN(num_classes=16).eval()
    return LoadedModel(
        spec=spec,
        model=model,
        pretrained=False,
        weights_version="unit_test",
        num_parameters=sum(p.numel() for p in model.parameters()),
        categories=None,
        preprocess_pil=lambda img: torch.zeros(3, 64, 64),
    )


def _make_rgb_image(w: int, h: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8), mode="RGB")


def test_parity_across_all_strategies_heterogeneous_images_and_non_divisible_batches() -> None:
    loaded = _make_tiny_loaded_model()
    engine = RegionBatchEngine(loaded, device=torch.device("cpu"), max_batch_size=4)

    # 3 images of DIFFERENT dimensions with 11 total valid regions (non-divisible by 4!)
    workload = [
        ImageRegions(
            image_id="img_a",
            image=_make_rgb_image(128, 96, 1),
            regions=[
                RegionBox("r0", 0, 0, 60, 50),
                RegionBox("r1", 20, 10, 120, 90),
                RegionBox("r2", 5, 5, 45, 45),
                RegionBox("r3", 10, 20, 80, 70),
                RegionBox("r4", 30, 10, 100, 80),
            ],
        ),
        ImageRegions(
            image_id="img_b",
            image=_make_rgb_image(300, 200, 2),
            regions=[
                RegionBox("r5", 10, 10, 150, 120),
                RegionBox("r6", 100, 50, 280, 190),
            ],
        ),
        ImageRegions(
            image_id="img_c",
            image=_make_rgb_image(180, 240, 3),
            regions=[
                RegionBox("r7", 0, 0, 100, 100),
                RegionBox("r8", 40, 80, 170, 230),
                RegionBox("r9", 20, 20, 120, 160),
                RegionBox("r10", 50, 10, 160, 110),
            ],
        ),
    ]

    ref = engine.run(workload, strategy="sequential")
    assert ref.num_valid_regions == 11
    assert ref.num_batches_executed == 11

    for strat in REGION_STRATEGIES:
        cand = engine.run(workload, strategy=strat)
        audit = verify_region_parity(ref, cand)
        assert audit.missing_predictions == 0
        assert audit.extra_predictions == 0
        assert audit.ordering_exact is True
        assert audit.id_mapping_exact is True
        assert audit.top1_agreement == 1.0
        assert audit.max_abs_logit_diff < 1e-4

    cross = engine.run(workload, strategy="cross_image")
    assert cross.batch_sizes_executed == [4, 4, 3]


def test_edge_cases_empty_invalid_oob_and_duplicates() -> None:
    loaded = _make_tiny_loaded_model()
    engine = RegionBatchEngine(loaded, device=torch.device("cpu"), max_batch_size=3)

    img1 = _make_rgb_image(100, 100, 10)
    img2 = _make_rgb_image(120, 80, 11)

    # All-empty workload
    empty_res = engine.run([ImageRegions("empty", img1, [])], strategy="dynamic_microbatch")
    assert empty_res.num_valid_regions == 0
    assert empty_res.predictions == []
    assert empty_res.rejected == []

    # Mixed edge cases: empty image, NaN, Inf, inverted box, completely OOB, partially OOB, duplicates
    workload = [
        ImageRegions("img_empty", img1, []),
        ImageRegions(
            "img_mixed",
            img2,
            [
                RegionBox("valid_1", 10, 10, 60, 60),
                RegionBox("dup_1", 10, 10, 60, 60),  # Exact duplicate coordinates
                RegionBox("partial_oob", -20, -10, 50, 40),  # Should clamp to (0, 0, 50, 40)
                RegionBox("full_oob", 200, 200, 250, 250),  # Rejected
                RegionBox("inverted", 50, 50, 20, 60),  # Rejected
                RegionBox("nan_box", float("nan"), 0, 30, 30),  # Rejected
                RegionBox("inf_box", 0, 0, float("inf"), 30),  # Rejected
            ],
        ),
    ]

    ref = engine.run(workload, strategy="sequential")
    assert ref.num_valid_regions == 3  # valid_1, dup_1, partial_oob
    assert len(ref.rejected) == 4
    reasons = {r.region_id: r.reason for r in ref.rejected}
    assert reasons["full_oob"] == "completely_out_of_bounds"
    assert reasons["inverted"] == "inverted_or_zero_area_box"
    assert reasons["nan_box"] == "non_finite_coordinates"
    assert reasons["inf_box"] == "non_finite_coordinates"

    # Duplicate predictions must both be present with identical logits
    assert ref.predictions[0].region_id == "valid_1"
    assert ref.predictions[1].region_id == "dup_1"
    assert np.allclose(ref.predictions[0].logits, ref.predictions[1].logits, atol=1e-6)

    cand = engine.run(workload, strategy="dynamic_microbatch")
    audit = verify_region_parity(ref, cand)
    assert audit.missing_predictions == 0
    assert audit.ordering_exact is True
    assert audit.top1_agreement == 1.0


def test_input_order_permutation_invariance() -> None:
    loaded = _make_tiny_loaded_model()
    engine = RegionBatchEngine(loaded, device=torch.device("cpu"), max_batch_size=4)

    img = _make_rgb_image(160, 160, 21)
    boxes = [
        RegionBox("a", 0, 0, 50, 50),
        RegionBox("b", 40, 20, 120, 90),
        RegionBox("c", 80, 80, 155, 155),
        RegionBox("d", 10, 90, 70, 150),
        RegionBox("e", 60, 10, 140, 75),
    ]
    res_fwd = engine.run([ImageRegions("img", img, boxes)], strategy="dynamic_microbatch")
    res_rev = engine.run(
        [ImageRegions("img", img, list(reversed(boxes)))], strategy="dynamic_microbatch"
    )

    assert [p.region_id for p in res_fwd.predictions] == ["a", "b", "c", "d", "e"]
    assert [p.region_id for p in res_rev.predictions] == ["e", "d", "c", "b", "a"]

    fwd_by_id = {p.region_id: p.logits for p in res_fwd.predictions}
    for pred in res_rev.predictions:
        assert np.allclose(pred.logits, fwd_by_id[pred.region_id], atol=1e-5)


def test_oom_adaptive_microbatch_recovery() -> None:
    loaded = _make_tiny_loaded_model()
    base_model = loaded.model

    def _oom_above_bs2(x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] > 2:
            raise RuntimeError("CUDA out of memory. Simulated OOM for batch > 2")
        return base_model(x)

    img = _make_rgb_image(160, 160, 33)
    boxes = [RegionBox(f"r{i}", i * 10, i * 8, i * 10 + 50, i * 8 + 50) for i in range(7)]
    workload = [ImageRegions("img_oom", img, boxes)]

    ref_engine = RegionBatchEngine(loaded, device=torch.device("cpu"), max_batch_size=1)
    oom_engine = RegionBatchEngine(
        loaded,
        device=torch.device("cpu"),
        max_batch_size=8,
        forward_fn=_oom_above_bs2,
    )

    ref = ref_engine.run(workload, strategy="sequential")
    recovered = oom_engine.run(workload, strategy="dynamic_microbatch")

    assert recovered.oom_retries >= 2
    assert all(bs <= 2 for bs in recovered.batch_sizes_executed)
    audit = verify_region_parity(ref, recovered)
    assert audit.missing_predictions == 0
    assert audit.ordering_exact is True
    assert audit.top1_agreement == 1.0
    assert audit.max_abs_logit_diff < 1e-4
