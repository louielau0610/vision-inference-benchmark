"""Optional region-level vision workload adapters and Experiment F2 runner."""

from vision_bench.workloads.adapter import (
    ExternalRegionCaptionerAdapter,
    RegionTaskPrediction,
    RegionWorkloadAdapter,
    WorkloadParityAudit,
    verify_workload_parity,
)
from vision_bench.workloads.shared_region_vit import SharedImageViTRegionAdapter

__all__ = [
    "ExternalRegionCaptionerAdapter",
    "RegionTaskPrediction",
    "RegionWorkloadAdapter",
    "SharedImageViTRegionAdapter",
    "WorkloadParityAudit",
    "verify_workload_parity",
]
