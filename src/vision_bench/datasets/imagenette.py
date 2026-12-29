"""Imagenette2-320 validation dataset downloader and verified ImageNet-1K class mapper."""

from __future__ import annotations

import hashlib
import random
import tarfile
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from vision_bench.logging_utils import get_logger

logger = get_logger("datasets.imagenette")

IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"

# Exact verified mapping from Imagenette WordNet directory names to ImageNet-1K class indices.
IMAGENETTE_TO_IMAGENET1K: dict[str, tuple[int, str]] = {
    "n01440764": (0, "tench"),
    "n02102040": (217, "English springer"),
    "n02979186": (482, "cassette player"),
    "n03000684": (491, "chain saw"),
    "n03028079": (497, "church"),
    "n03394916": (566, "French horn"),
    "n03417042": (569, "garbage truck"),
    "n03425413": (571, "gas pump"),
    "n03445777": (574, "golf ball"),
    "n03888257": (701, "parachute"),
}


@dataclass(frozen=True)
class ImagenetteSample:
    """Single validation sample with explicit ImageNet-1K ground-truth index."""

    path: Path
    wnid: str
    imagenet1k_idx: int
    class_name: str


def verify_imagenette_mapping(imagenet_categories: list[str] | None) -> None:
    """Cross-check IMAGENETTE_TO_IMAGENET1K indices against torchvision's ImageNet-1K labels."""
    if not imagenet_categories:
        return
    if len(imagenet_categories) != 1000:
        raise ValueError(f"Expected 1000 ImageNet categories, got {len(imagenet_categories)}")
    for wnid, (idx, expected_name) in IMAGENETTE_TO_IMAGENET1K.items():
        actual = imagenet_categories[idx]
        if actual.lower() != expected_name.lower():
            raise ValueError(
                f"Imagenette mapping mismatch for {wnid} at index {idx}: "
                f"expected '{expected_name}', torchvision reports '{actual}'"
            )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_imagenette(data_dir: str | Path, download: bool = True) -> Path:
    """Ensure Imagenette2-320 validation directory exists locally and return root path."""
    root = Path(data_dir) / "imagenette2-320"
    val_dir = root / "val"
    if val_dir.exists() and any(val_dir.iterdir()):
        return root

    if not download:
        raise FileNotFoundError(
            f"Imagenette2-320 not found at {root}. Run `vision-bench data --dataset imagenette` "
            "or pass download=True."
        )

    Path(data_dir).mkdir(parents=True, exist_ok=True)
    archive_path = Path(data_dir) / "imagenette2-320.tgz"

    if not archive_path.exists():
        logger.info("Downloading Imagenette2-320 from %s ...", IMAGENETTE_URL)
        tmp_path = archive_path.with_suffix(".tgz.part")
        urllib.request.urlretrieve(IMAGENETTE_URL, tmp_path)
        tmp_path.replace(archive_path)
        logger.info(
            "Downloaded %s (%.1f MB, sha256=%s)",
            archive_path.name,
            archive_path.stat().st_size / (1024**2),
            _sha256_file(archive_path)[:16],
        )

    logger.info("Extracting %s into %s ...", archive_path.name, data_dir)
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=data_dir)

    if not val_dir.exists():
        raise RuntimeError(f"Extraction succeeded but {val_dir} was not found.")
    return root


class ImagenetteDataset(Dataset[tuple[torch.Tensor, int, str]]):
    """Stratified validation split of Imagenette mapped to official ImageNet-1K indices."""

    def __init__(
        self,
        root: str | Path,
        transform: Callable[[Image.Image], torch.Tensor],
        split: str = "val",
        max_samples: int | None = None,
        seed: int = 42,
    ) -> None:
        self.root = Path(root)
        self.split_dir = self.root / split
        self.transform = transform
        self.seed = seed

        if not self.split_dir.exists():
            raise FileNotFoundError(f"Imagenette split directory not found: {self.split_dir}")

        per_class: dict[str, list[ImagenetteSample]] = {}
        for wnid, (idx, cname) in sorted(IMAGENETTE_TO_IMAGENET1K.items()):
            class_dir = self.split_dir / wnid
            if not class_dir.exists():
                continue
            files = sorted(
                p for p in class_dir.iterdir() if p.suffix.lower() in {".jpeg", ".jpg", ".png"}
            )
            per_class[wnid] = [
                ImagenetteSample(path=p, wnid=wnid, imagenet1k_idx=idx, class_name=cname)
                for p in files
            ]

        if not per_class:
            raise RuntimeError(f"No valid Imagenette class folders found in {self.split_dir}")

        rng = random.Random(seed)
        if max_samples is not None and max_samples > 0:
            # Stratified deterministic sampling across the 10 classes.
            classes = sorted(per_class.keys())
            per_cls_quota = max(1, max_samples // len(classes))
            remainder = max(0, max_samples - per_cls_quota * len(classes))
            selected: list[ImagenetteSample] = []
            leftover: list[ImagenetteSample] = []
            for i, wnid in enumerate(classes):
                items = list(per_class[wnid])
                rng.shuffle(items)
                take = min(len(items), per_cls_quota + (1 if i < remainder else 0))
                selected.extend(items[:take])
                leftover.extend(items[take:])
            if len(selected) < max_samples and leftover:
                rng.shuffle(leftover)
                selected.extend(leftover[: max_samples - len(selected)])
            selected = selected[:max_samples]
            # Sort deterministically by filename for reproducible batching order
            selected.sort(key=lambda s: str(s.path))
            self.samples = selected
        else:
            all_samples = [s for wnid in sorted(per_class) for s in per_class[wnid]]
            self.samples = all_samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        sample = self.samples[index]
        with Image.open(sample.path) as img:
            tensor = self.transform(img.convert("RGB"))
        return tensor, sample.imagenet1k_idx, sample.path.name
