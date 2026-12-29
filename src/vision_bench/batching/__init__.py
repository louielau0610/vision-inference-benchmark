"""Standalone region-level batched inference engine and parity verification utilities."""

from vision_bench.batching.strategies import (
    REGION_STRATEGIES,
    RegionBatchEngine,
    RegionParityAudit,
    verify_region_parity,
)
from vision_bench.batching.types import (
    ImageRegions,
    RegionBox,
    RegionInferenceResult,
    RegionPrediction,
    RejectedRegion,
    ValidatedRegion,
)
from vision_bench.batching.validation import validate_box, validate_workload

__all__ = [
    "REGION_STRATEGIES",
    "ImageRegions",
    "RegionBatchEngine",
    "RegionBox",
    "RegionInferenceResult",
    "RegionParityAudit",
    "RegionPrediction",
    "RejectedRegion",
    "ValidatedRegion",
    "validate_box",
    "validate_workload",
    "verify_region_parity",
]
