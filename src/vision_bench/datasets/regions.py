"""Multi-region image workloads backed by COCO 2017 val subset, Imagenette, or synthetic data."""

from __future__ import annotations

import json
import random
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from vision_bench.batching.types import ImageRegions, RegionBox
from vision_bench.datasets.imagenette import ensure_imagenette
from vision_bench.io_utils import write_json_canonical
from vision_bench.logging_utils import get_logger

logger = get_logger("datasets.regions")

COCO_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_VAL_IMAGE_BASE = "http://images.cocodataset.org/val2017"


def _sample_deterministic_boxes(
    width: int,
    height: int,
    num_regions: int,
    rng: random.Random,
    image_id: str,
) -> list[RegionBox]:
    """Generate diverse realistic multi-scale bounding boxes inside an image."""
    boxes: list[RegionBox] = []
    min_dim = max(16, int(min(width, height) * 0.12))
    for r_idx in range(num_regions):
        bw = rng.randint(min_dim, max(min_dim, int(width * 0.65)))
        bh = rng.randint(min_dim, max(min_dim, int(height * 0.65)))
        x1 = rng.randint(0, max(0, width - bw))
        y1 = rng.randint(0, max(0, height - bh))
        x2 = min(width, x1 + bw)
        y2 = min(height, y1 + bh)
        boxes.append(
            RegionBox(
                region_id=f"{image_id}_r{r_idx:03d}",
                x1=float(x1),
                y1=float(y1),
                x2=float(x2),
                y2=float(y2),
            )
        )
    return boxes


def build_synthetic_region_workload(
    num_images: int,
    regions_per_image: int,
    seed: int = 42,
    vary_image_sizes: bool = True,
) -> list[ImageRegions]:
    """Build an in-memory multi-region workload with deterministic synthetic RGB images."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    size_choices = [(320, 240), (480, 360), (640, 480), (512, 512)]

    workload: list[ImageRegions] = []
    for i in range(num_images):
        w, h = size_choices[i % len(size_choices)] if vary_image_sizes else (384, 384)
        arr = np_rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        img = Image.fromarray(arr, mode="RGB")
        image_id = f"syn_img_{i:03d}"
        boxes = _sample_deterministic_boxes(w, h, regions_per_image, rng, image_id)
        workload.append(ImageRegions(image_id=image_id, image=img, regions=boxes))
    return workload


def build_imagenette_region_workload(
    data_dir: str | Path,
    num_images: int,
    regions_per_image: int,
    seed: int = 42,
    download: bool = True,
) -> list[ImageRegions]:
    """Construct a real-image multi-region workload from Imagenette validation photos."""
    root = ensure_imagenette(data_dir, download=download)
    val_dir = root / "val"
    all_paths = sorted(p for p in val_dir.rglob("*") if p.suffix.lower() in {".jpeg", ".jpg", ".png"})
    if not all_paths:
        raise RuntimeError(f"No images found in {val_dir}")

    rng = random.Random(seed)
    shuffled = list(all_paths)
    rng.shuffle(shuffled)
    chosen = shuffled[:num_images]

    workload: list[ImageRegions] = []
    for i, path in enumerate(chosen):
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        image_id = f"img_{i:03d}_{path.stem}"
        boxes = _sample_deterministic_boxes(rgb.width, rgb.height, regions_per_image, rng, image_id)
        workload.append(ImageRegions(image_id=image_id, image=rgb, regions=boxes))
    return workload


def ensure_coco_val_subset(
    data_dir: str | Path,
    max_images: int = 32,
    min_boxes_per_image: int = 8,
    seed: int = 42,
    download: bool = True,
) -> Path:
    """Download COCO 2017 val annotations and cache a compact real subset of multi-object images."""
    subset_dir = Path(data_dir) / "coco_val2017_subset"
    manifest_path = subset_dir / "manifest.json"
    existing_images: list[dict[str, object]] = []
    if manifest_path.exists():
        existing_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing_images = list(existing_data.get("images", []))
        img_dir_check = subset_dir / "images"
        all_present = all(
            (img_dir_check / str(entry["file_name"])).exists() for entry in existing_images
        )
        if len(existing_images) >= max_images and all_present:
            return subset_dir
        if not download:
            if existing_images and all_present:
                return subset_dir
            raise FileNotFoundError(
                f"COCO subset at {subset_dir} has {len(existing_images)} images (< {max_images}) "
                "and download=False."
            )

    if not download:
        raise FileNotFoundError(
            f"COCO subset not found at {subset_dir}. Run `vision-bench data --dataset coco_regions`."
        )

    subset_dir.mkdir(parents=True, exist_ok=True)
    img_dir = subset_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    ann_zip = Path(data_dir) / "annotations_trainval2017.zip"
    ann_json = subset_dir / "instances_val2017.json"

    if not ann_json.exists():
        if not ann_zip.exists():
            logger.info("Downloading COCO 2017 annotations zip from %s ...", COCO_ANN_URL)
            tmp = ann_zip.with_suffix(".zip.part")
            urllib.request.urlretrieve(COCO_ANN_URL, tmp)
            tmp.replace(ann_zip)
        with zipfile.ZipFile(ann_zip, "r") as zf, zf.open("annotations/instances_val2017.json") as src:
            ann_json.write_bytes(src.read())

    data = json.loads(ann_json.read_text(encoding="utf-8"))
    images_by_id = {img["id"]: img for img in data["images"]}
    boxes_by_image: dict[int, list[list[float]]] = {}
    for ann in data["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        x, y, w, h = ann["bbox"]
        if w >= 16 and h >= 16:
            boxes_by_image.setdefault(ann["image_id"], []).append([x, y, x + w, y + h])

    eligible_ids = [
        img_id for img_id, boxes in boxes_by_image.items() if len(boxes) >= min_boxes_per_image
    ]
    eligible_ids.sort()
    rng = random.Random(seed)
    rng.shuffle(eligible_ids)

    # Preserve any previously cached prefix so older experiments remain reproducible.
    existing_ids = [int(e["image_id"]) for e in existing_images]
    seen = set(existing_ids)
    selected_ids = list(existing_ids)
    for img_id in eligible_ids:
        if len(selected_ids) >= max_images:
            break
        if img_id not in seen:
            selected_ids.append(img_id)
            seen.add(img_id)
    selected_ids = selected_ids[:max_images]

    manifest_entries = []
    for img_id in selected_ids:
        meta = images_by_id[img_id]
        fname = meta["file_name"]
        dst = img_dir / fname
        if not dst.exists():
            url = f"{COCO_VAL_IMAGE_BASE}/{fname}"
            urllib.request.urlretrieve(url, dst)
        manifest_entries.append(
            {
                "image_id": str(img_id),
                "file_name": fname,
                "width": meta["width"],
                "height": meta["height"],
                "boxes_xyxy": boxes_by_image[img_id],
            }
        )

    write_json_canonical(manifest_path, {"seed": seed, "images": manifest_entries})
    logger.info("Cached COCO val2017 subset (%d images) at %s", len(manifest_entries), subset_dir)
    return subset_dir


def build_coco_region_workload(
    data_dir: str | Path,
    num_images: int,
    regions_per_image: int,
    seed: int = 42,
    download: bool = True,
) -> list[ImageRegions]:
    """Load COCO 2017 val subset images with ground-truth boxes (padded deterministically if needed)."""
    subset_dir = ensure_coco_val_subset(
        data_dir=data_dir,
        max_images=max(num_images, 16),
        seed=seed,
        download=download,
    )
    manifest = json.loads((subset_dir / "manifest.json").read_text(encoding="utf-8"))
    entries = manifest["images"][:num_images]
    rng = random.Random(seed)

    workload: list[ImageRegions] = []
    for entry in entries:
        img_path = subset_dir / "images" / entry["file_name"]
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
        image_id = f"coco_{entry['image_id']}"
        gt_boxes = list(entry["boxes_xyxy"])
        boxes: list[RegionBox] = []
        for idx, b in enumerate(gt_boxes[:regions_per_image]):
            boxes.append(
                RegionBox(
                    region_id=f"{image_id}_gt{idx:03d}",
                    x1=float(b[0]),
                    y1=float(b[1]),
                    x2=float(b[2]),
                    y2=float(b[3]),
                )
            )
        # If benchmark asks for more regions than GT annotations in this photo (e.g. 64),
        # deterministically augment with jittered/sub-region boxes from the same real photo.
        if len(boxes) < regions_per_image:
            extra = _sample_deterministic_boxes(
                rgb.width, rgb.height, regions_per_image - len(boxes), rng, f"{image_id}_aug"
            )
            boxes.extend(extra)
        workload.append(ImageRegions(image_id=image_id, image=rgb, regions=boxes))
    return workload
