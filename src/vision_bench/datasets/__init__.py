"""Dataset loaders for synthetic performance tests, Imagenette, and multi-region workloads."""

from vision_bench.datasets.imagenette import (
    IMAGENETTE_TO_IMAGENET1K,
    ImagenetteDataset,
    ensure_imagenette,
    verify_imagenette_mapping,
)
from vision_bench.datasets.regions import (
    build_coco_region_workload,
    build_imagenette_region_workload,
    build_synthetic_region_workload,
    ensure_coco_val_subset,
)
from vision_bench.datasets.synthetic import (
    SyntheticDatasetMeta,
    generate_synthetic_batch,
)

__all__ = [
    "IMAGENETTE_TO_IMAGENET1K",
    "ImagenetteDataset",
    "SyntheticDatasetMeta",
    "build_coco_region_workload",
    "build_imagenette_region_workload",
    "build_synthetic_region_workload",
    "ensure_coco_val_subset",
    "ensure_imagenette",
    "generate_synthetic_batch",
    "verify_imagenette_mapping",
]
