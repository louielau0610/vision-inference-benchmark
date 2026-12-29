"""Typed data structures for region-level batched inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class RegionBox:
    """Single bounding box in pixel XYXY coordinates attached to an image."""

    region_id: str
    x1: float
    y1: float
    x2: float
    y2: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ImageRegions:
    """An input image paired with zero or more requested bounding box regions."""

    image_id: str
    image: Image.Image
    regions: list[RegionBox] = field(default_factory=list)


@dataclass(frozen=True)
class ValidatedRegion:
    """Sanitized region bound to its parent image and exact input sequence position."""

    image_id: str
    region_id: str
    image_index: int
    original_index: int
    box_clamped: tuple[int, int, int, int]
    area: int
    was_clamped: bool
    is_duplicate_box: bool


@dataclass(frozen=True)
class RejectedRegion:
    """Invalid or fully out-of-bounds region recorded cleanly without crashing inference."""

    image_id: str
    region_id: str
    original_index: int
    reason: str


@dataclass
class RegionPrediction:
    """Model output for one validated region with preserved image/region provenance."""

    image_id: str
    region_id: str
    original_index: int
    top1_class: int
    top1_prob: float
    logits: np.ndarray


@dataclass
class RegionInferenceResult:
    """Complete execution output and timing/memory telemetry for a region batching run."""

    strategy: str
    predictions: list[RegionPrediction]
    rejected: list[RejectedRegion]
    num_valid_regions: int
    num_batches_executed: int
    batch_sizes_executed: list[int]
    oom_retries: int
    preprocess_ms: float
    inference_ms: float
    total_ms: float
    peak_memory_mb: float
    peak_reserved_mb: float = 0.0
    preprocessing_mode: str = "pil_cpu"
