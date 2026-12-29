"""Tests for unified model registry, synthetic provenance, and Imagenette/region dataset loaders."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vision_bench.datasets.imagenette import IMAGENETTE_TO_IMAGENET1K, ImagenetteDataset
from vision_bench.datasets.regions import build_synthetic_region_workload
from vision_bench.datasets.synthetic import SyntheticDatasetMeta, generate_synthetic_batch
from vision_bench.models.registry import describe_model_metadata, list_models, load_model


def test_model_registry_contract() -> None:
    names = list_models()
    assert "resnet50" in names
    assert "vit_b_16" in names
    assert "mobilenet_v3_large" in names
    assert "clip_vit_b_32" in names

    loaded = load_model("mobilenet_v3_large", pretrained=False, device="cpu")
    meta = describe_model_metadata(loaded)
    assert meta["name"] == "mobilenet_v3_large"
    assert meta["family"] == "lightweight_cnn"
    assert meta["num_parameters"] > 1_000_000
    assert meta["input_size"] == 224

    # Verify eval mode and frozen parameters
    assert loaded.model.training is False
    assert all(not p.requires_grad for p in loaded.model.parameters())

    with pytest.raises(ValueError, match="Unknown model"):
        load_model("nonexistent_model_xyz", pretrained=False)


def test_synthetic_batch_reproducibility_and_provenance() -> None:
    meta = SyntheticDatasetMeta(seed=42)
    assert meta.is_real_data is False
    assert meta.task_accuracy_valid is False

    a = generate_synthetic_batch(4, 3, 64, 64, seed=42)
    b = generate_synthetic_batch(4, 3, 64, 64, seed=42)
    c = generate_synthetic_batch(4, 3, 64, 64, seed=99)
    assert np.array_equal(a.numpy(), b.numpy())
    assert not np.array_equal(a.numpy(), c.numpy())


def test_imagenette_dataset_stratified_sampling(tmp_path: Path) -> None:
    # Construct a mock Imagenette2-320/val directory with 2 images per class across all 10 classes
    val_dir = tmp_path / "imagenette2-320" / "val"
    rng = np.random.default_rng(7)
    for wnid in sorted(IMAGENETTE_TO_IMAGENET1K.keys()):
        cls_dir = val_dir / wnid
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(2):
            arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(cls_dir / f"sample_{i}.JPEG")

    loaded = load_model("mobilenet_v3_large", pretrained=False, device="cpu")
    ds = ImagenetteDataset(
        root=tmp_path / "imagenette2-320",
        transform=loaded.preprocess_pil,
        split="val",
        max_samples=10,
        seed=42,
    )
    assert len(ds) == 10
    # Stratified sampling of 10 from 10 classes must include every single class once!
    seen_labels = {ds[i][1] for i in range(len(ds))}
    expected_labels = {idx for idx, _ in IMAGENETTE_TO_IMAGENET1K.values()}
    assert seen_labels == expected_labels
    tensor, label, fname = ds[0]
    assert tensor.shape == (3, 224, 224)
    assert label in expected_labels
    assert fname.endswith(".JPEG")


def test_synthetic_region_workload_builder() -> None:
    workload = build_synthetic_region_workload(num_images=4, regions_per_image=6, seed=42)
    assert len(workload) == 4
    assert all(len(item.regions) == 6 for item in workload)
    # Varying image sizes enabled by default
    sizes = {item.image.size for item in workload}
    assert len(sizes) >= 2
