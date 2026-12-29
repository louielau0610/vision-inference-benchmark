"""Standalone region-level batched inference engine and parity verification utilities."""

from vision_bench.batching.strategies import (
    REGION_STRATEGIES,
    DetailedRegionParityAudit,
    FlippedRegionRecord,
    RegionBatchEngine,
    RegionParityAudit,
    compare_flip_sets,
    verify_region_parity,
    verify_region_parity_detailed,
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
    "DetailedRegionParityAudit",
    "FlippedRegionRecord",
    "ImageRegions",
    "RegionBatchEngine",
    "RegionBox",
    "RegionInferenceResult",
    "RegionParityAudit",
    "RegionPrediction",
    "RejectedRegion",
    "ValidatedRegion",
    "compare_flip_sets",
    "validate_box",
    "validate_workload",
    "verify_region_parity",
    "verify_region_parity_detailed",
]
