"""Multi-region image workloads backed by cache-independent COCO 2017 val sampling, Imagenette, or synthetic data."""

from __future__ import annotations

import json
import random
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from vision_bench.batching.types import ImageRegions, RegionBox
from vision_bench.datasets.imagenette import ensure_imagenette
from vision_bench.io_utils import write_json_canonical
from vision_bench.logging_utils import get_logger
from vision_bench.provenance import fingerprint_strings

logger = get_logger("datasets.regions")

COCO_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_VAL_IMAGE_BASE = "http://images.cocodataset.org/val2017"
COCO_DATASET_VERSION = "coco_val2017"
COCO_SAMPLING_PROTOCOL_VERSION = "coco_val2017_deterministic_v2"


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


def compute_coco_selection_fingerprint(
    entries: list[dict[str, Any]],
    *,
    protocol_version: str = COCO_SAMPLING_PROTOCOL_VERSION,
    dataset_version: str = COCO_DATASET_VERSION,
    seed: int = 42,
    min_boxes_per_image: int = 4,
    max_boxes_per_image: int | None = None,
    min_box_side: float = 16.0,
) -> str:
    """Compute a deterministic v2 fingerprint over protocol, ordered image IDs, and selected box coordinates."""
    tokens: list[str] = [
        f"protocol={protocol_version}",
        f"dataset={dataset_version}",
        f"seed={seed}",
        f"min_boxes={min_boxes_per_image}",
        f"max_boxes={max_boxes_per_image}",
        f"min_side={min_box_side:.2f}",
    ]
    for entry in entries:
        img_id = str(entry["image_id"])
        boxes = entry.get("boxes_xyxy", [])
        box_strs = [
            f"{float(b[0]):.2f},{float(b[1]):.2f},{float(b[2]):.2f},{float(b[3]):.2f}"
            for b in boxes
        ]
        tokens.append(f"coco_{img_id}[{len(box_strs)}]:{';'.join(box_strs)}")
    return fingerprint_strings(tokens)


def ensure_coco_val_annotations(data_dir: str | Path, *, download: bool = True) -> Path:
    """Ensure COCO 2017 val instances JSON exists in the decoupled local raw cache."""
    subset_dir = Path(data_dir) / "coco_val2017_subset"
    ann_json = subset_dir / "instances_val2017.json"
    if ann_json.exists():
        return ann_json

    if not download:
        raise FileNotFoundError(
            f"COCO annotations not found at {ann_json}. Run `vision-bench data --dataset coco_regions`."
        )

    subset_dir.mkdir(parents=True, exist_ok=True)
    ann_zip = Path(data_dir) / "annotations_trainval2017.zip"
    if not ann_zip.exists():
        logger.info("Downloading COCO 2017 annotations zip from %s ...", COCO_ANN_URL)
        tmp = ann_zip.with_suffix(".zip.part")
        urllib.request.urlretrieve(COCO_ANN_URL, tmp)
        tmp.replace(ann_zip)
    with zipfile.ZipFile(ann_zip, "r") as zf, zf.open("annotations/instances_val2017.json") as src:
        ann_json.write_bytes(src.read())
    return ann_json


def select_coco_val_samples(
    ann_json_path: str | Path,
    *,
    num_images: int,
    min_boxes_per_image: int = 4,
    max_boxes_per_image: int | None = None,
    min_box_side: float = 16.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministically select COCO val2017 images & GT boxes strictly from annotations + protocol.

    Completely independent of raw image cache contents or any prior experiment runs.
    """
    ann_path = Path(ann_json_path)
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    images_by_id = {int(img["id"]): img for img in data["images"]}

    # Collect valid non-crowd boxes with explicit deterministic box sorting by annotation ID & coords
    raw_boxes_by_image: dict[int, list[tuple[int, list[float]]]] = {}
    for idx, ann in enumerate(data["annotations"]):
        if ann.get("iscrowd", 0):
            continue
        x, y, w, h = ann["bbox"]
        if float(w) >= min_box_side and float(h) >= min_box_side:
            ann_id = int(ann.get("id", idx))
            box_xyxy = [float(x), float(y), float(x) + float(w), float(y) + float(h)]
            raw_boxes_by_image.setdefault(int(ann["image_id"]), []).append((ann_id, box_xyxy))

    boxes_by_image: dict[int, list[list[float]]] = {}
    for img_id, pairs in raw_boxes_by_image.items():
        if img_id not in images_by_id:
            continue
        pairs.sort(key=lambda item: (item[0], item[1][0], item[1][1], item[1][2], item[1][3]))
        boxes_by_image[img_id] = [b for _, b in pairs]

    eligible_ids = sorted(
        img_id for img_id, boxes in boxes_by_image.items() if len(boxes) >= min_boxes_per_image
    )
    if len(eligible_ids) < num_images:
        raise ValueError(
            f"Requested {num_images} COCO images with min_boxes_per_image={min_boxes_per_image}, "
            f"but only {len(eligible_ids)} eligible images exist in {ann_path}."
        )

    rng = random.Random(seed)
    rng.shuffle(eligible_ids)
    selected_ids = eligible_ids[:num_images]

    entries: list[dict[str, Any]] = []
    for img_id in selected_ids:
        meta = images_by_id[img_id]
        boxes = boxes_by_image[img_id]
        if max_boxes_per_image is not None:
            boxes = boxes[:max_boxes_per_image]
        entries.append(
            {
                "image_id": str(img_id),
                "file_name": str(meta["file_name"]),
                "width": int(meta["width"]),
                "height": int(meta["height"]),
                "boxes_xyxy": boxes,
            }
        )

    fp_v2 = compute_coco_selection_fingerprint(
        entries,
        protocol_version=COCO_SAMPLING_PROTOCOL_VERSION,
        dataset_version=COCO_DATASET_VERSION,
        seed=seed,
        min_boxes_per_image=min_boxes_per_image,
        max_boxes_per_image=max_boxes_per_image,
        min_box_side=min_box_side,
    )
    return {
        "schema_version": "2.0",
        "dataset_version": COCO_DATASET_VERSION,
        "sampling_protocol": COCO_SAMPLING_PROTOCOL_VERSION,
        "seed": int(seed),
        "num_images": len(entries),
        "min_boxes_per_image": int(min_boxes_per_image),
        "max_boxes_per_image": int(max_boxes_per_image) if max_boxes_per_image is not None else None,
        "min_box_side": float(min_box_side),
        "total_regions": sum(len(e["boxes_xyxy"]) for e in entries),
        "dataset_fingerprint_v2": fp_v2,
        "effective_dataset_fingerprint": fp_v2,
        "source_manifest_fingerprint": None,
        "is_derived_subset": False,
        "images": entries,
    }


def ensure_coco_images_cached(
    data_dir: str | Path,
    entries: list[dict[str, Any]],
    *,
    download: bool = True,
) -> Path:
    """Ensure all image files referenced by a selection exist in the shared raw image pool."""
    img_dir = Path(data_dir) / "coco_val2017_subset" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        fname = str(entry["file_name"])
        dst = img_dir / fname
        if dst.exists():
            continue
        if not download:
            raise FileNotFoundError(
                f"COCO image {dst} missing from local cache and download=False."
            )
        url = f"{COCO_VAL_IMAGE_BASE}/{fname}"
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dst)
    return img_dir


def ensure_coco_val_subset(
    data_dir: str | Path,
    max_images: int = 50,
    min_boxes_per_image: int = 4,
    max_boxes_per_image: int | None = None,
    seed: int = 42,
    download: bool = True,
) -> Path:
    """Cache COCO annotations, deterministically select samples, and cache missing image files.

    Never inherits sample prefixes or order from previously cached manifests.
    """
    subset_dir = Path(data_dir) / "coco_val2017_subset"
    ann_json = ensure_coco_val_annotations(data_dir=data_dir, download=download)
    selection = select_coco_val_samples(
        ann_json,
        num_images=max_images,
        min_boxes_per_image=min_boxes_per_image,
        max_boxes_per_image=max_boxes_per_image,
        seed=seed,
    )
    ensure_coco_images_cached(data_dir=data_dir, entries=selection["images"], download=download)

    max_tag = str(max_boxes_per_image) if max_boxes_per_image is not None else "all"
    manifest_file = (
        subset_dir
        / "manifests"
        / f"coco_v2_n{max_images}_min{min_boxes_per_image}_max{max_tag}_s{seed}.json"
    )
    write_json_canonical(manifest_file, selection, atomic=True)
    logger.info(
        "Prepared COCO val2017 selection (%s: %d images, %d regions, fp=%s) at %s",
        COCO_SAMPLING_PROTOCOL_VERSION,
        selection["num_images"],
        selection["total_regions"],
        selection["dataset_fingerprint_v2"],
        subset_dir,
    )
    return subset_dir


def _validate_and_slice_frozen_manifest(
    mp: Path,
    *,
    num_images: int,
    min_boxes_per_image: int,
    max_boxes_per_image: int | None,
    seed: int,
) -> dict[str, Any]:
    """Validate a frozen COCO sample manifest's integrity, apply effective bounds, and recompute fingerprints."""
    raw_manifest = json.loads(mp.read_text(encoding="utf-8"))
    if not isinstance(raw_manifest, dict) or not isinstance(raw_manifest.get("images"), list):
        raise ValueError(f"Frozen sample manifest '{mp}' must be a JSON object containing an 'images' list.")

    source_entries: list[dict[str, Any]] = raw_manifest["images"]
    for idx, entry in enumerate(source_entries):
        if (
            not isinstance(entry, dict)
            or "image_id" not in entry
            or "file_name" not in entry
            or not isinstance(entry.get("boxes_xyxy"), list)
        ):
            raise ValueError(f"Frozen sample manifest '{mp}' has invalid image entry at index {idx}.")
        for box in entry["boxes_xyxy"]:
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                raise ValueError(
                    f"Frozen sample manifest '{mp}' has malformed box in image {entry['image_id']!r}."
                )

    src_protocol = str(raw_manifest.get("sampling_protocol", "frozen_manifest"))
    src_dataset_version = str(raw_manifest.get("dataset_version", COCO_DATASET_VERSION))
    src_seed = int(raw_manifest.get("seed", seed))
    src_min_boxes = int(raw_manifest.get("min_boxes_per_image", min_boxes_per_image))
    src_max_boxes = (
        int(raw_manifest["max_boxes_per_image"])
        if raw_manifest.get("max_boxes_per_image") is not None
        else None
    )
    src_min_box_side = float(raw_manifest.get("min_box_side", 16.0))
    src_total_regions = sum(len(e["boxes_xyxy"]) for e in source_entries)

    if raw_manifest.get("num_images") is not None and int(raw_manifest["num_images"]) != len(source_entries):
        raise ValueError(
            f"Frozen sample manifest '{mp}' num_images={raw_manifest['num_images']} "
            f"does not match len(images)={len(source_entries)}."
        )
    if raw_manifest.get("total_regions") is not None and int(raw_manifest["total_regions"]) != src_total_regions:
        raise ValueError(
            f"Frozen sample manifest '{mp}' total_regions={raw_manifest['total_regions']} "
            f"does not match actual box count {src_total_regions}."
        )

    verified_source_fp_v2 = compute_coco_selection_fingerprint(
        source_entries,
        protocol_version=src_protocol,
        dataset_version=src_dataset_version,
        seed=src_seed,
        min_boxes_per_image=src_min_boxes,
        max_boxes_per_image=src_max_boxes,
        min_box_side=src_min_box_side,
    )
    declared_fp_v2 = raw_manifest.get("dataset_fingerprint_v2")
    if declared_fp_v2 is not None and str(declared_fp_v2) != verified_source_fp_v2:
        raise ValueError(
            f"Frozen sample manifest '{mp}' failed source dataset_fingerprint_v2 integrity check: "
            f"declared={declared_fp_v2!r}, computed={verified_source_fp_v2!r}."
        )

    verified_source_fp_v1 = fingerprint_strings(
        [f"coco_{e['image_id']}:{len(e['boxes_xyxy'])}" for e in source_entries]
    )
    declared_fp_v1 = raw_manifest.get("historical_fingerprint_v1")
    if declared_fp_v1 is not None and str(declared_fp_v1) != verified_source_fp_v1:
        raise ValueError(
            f"Frozen sample manifest '{mp}' failed source historical_fingerprint_v1 integrity check: "
            f"declared={declared_fp_v1!r}, computed={verified_source_fp_v1!r}."
        )

    if num_images < 0:
        raise ValueError(f"num_images must be non-negative, got {num_images}.")
    effective_min_boxes = max(src_min_boxes, int(min_boxes_per_image))
    if src_max_boxes is not None and max_boxes_per_image is not None:
        effective_max_boxes: int | None = min(src_max_boxes, int(max_boxes_per_image))
    elif max_boxes_per_image is not None:
        effective_max_boxes = int(max_boxes_per_image)
    else:
        effective_max_boxes = src_max_boxes

    eligible_source = [e for e in source_entries if len(e["boxes_xyxy"]) >= effective_min_boxes]
    if len(eligible_source) < num_images:
        raise ValueError(
            f"Requested {num_images} images from frozen manifest '{mp}' with "
            f"min_boxes_per_image={effective_min_boxes}, but only {len(eligible_source)} eligible images exist."
        )

    entries: list[dict[str, Any]] = []
    for src_e in eligible_source[:num_images]:
        boxes = [[float(c) for c in b] for b in src_e["boxes_xyxy"]]
        if effective_max_boxes is not None:
            boxes = boxes[:effective_max_boxes]
        entry_copy = dict(src_e)
        entry_copy["boxes_xyxy"] = boxes
        entries.append(entry_copy)

    effective_fp_v2 = compute_coco_selection_fingerprint(
        entries,
        protocol_version=src_protocol,
        dataset_version=src_dataset_version,
        seed=src_seed,
        min_boxes_per_image=effective_min_boxes,
        max_boxes_per_image=effective_max_boxes,
        min_box_side=src_min_box_side,
    )
    effective_fp_v1 = fingerprint_strings(
        [f"coco_{e['image_id']}:{len(e['boxes_xyxy'])}" for e in entries]
    )
    is_exact_source_match = (
        len(entries) == len(source_entries)
        and effective_min_boxes == src_min_boxes
        and effective_max_boxes == src_max_boxes
        and effective_fp_v2 == verified_source_fp_v2
        and all(
            str(a["image_id"]) == str(b["image_id"])
            and a["boxes_xyxy"] == [[float(c) for c in box] for box in b["boxes_xyxy"]]
            for a, b in zip(entries, source_entries, strict=True)
        )
    )

    selection: dict[str, Any] = {
        "schema_version": str(raw_manifest.get("schema_version", "1.0")),
        "dataset_version": src_dataset_version,
        "sampling_protocol": src_protocol,
        "seed": src_seed,
        "num_images": len(entries),
        "min_boxes_per_image": effective_min_boxes,
        "max_boxes_per_image": effective_max_boxes,
        "min_box_side": src_min_box_side,
        "total_regions": sum(len(e["boxes_xyxy"]) for e in entries),
        "dataset_fingerprint_v2": effective_fp_v2,
        "effective_dataset_fingerprint": effective_fp_v2,
        "effective_fingerprint_v1": effective_fp_v1,
        "source_manifest_fingerprint": verified_source_fp_v2,
        "source_manifest_num_images": len(source_entries),
        "source_manifest_total_regions": src_total_regions,
        "source_manifest_min_boxes_per_image": src_min_boxes,
        "source_manifest_max_boxes_per_image": src_max_boxes,
        "is_derived_subset": not is_exact_source_match,
        "images": entries,
    }
    if "historical_fingerprint_v1" in raw_manifest:
        selection["source_historical_fingerprint_v1"] = verified_source_fp_v1
    if "historical_run_id" in raw_manifest:
        selection["source_historical_run_id"] = raw_manifest["historical_run_id"]

    if is_exact_source_match:
        if "historical_fingerprint_v1" in raw_manifest:
            selection["historical_fingerprint_v1"] = verified_source_fp_v1
        if "historical_run_id" in raw_manifest:
            selection["historical_run_id"] = raw_manifest["historical_run_id"]
        if "note" in raw_manifest:
            selection["note"] = raw_manifest["note"]
    else:
        selection["note"] = (
            f"Derived subset ({len(entries)}/{len(source_entries)} images, "
            f"{selection['total_regions']}/{src_total_regions} regions; "
            f"min_boxes={effective_min_boxes}, max_boxes={effective_max_boxes}) "
            f"from frozen manifest (source_fp={verified_source_fp_v2}). "
            "Does not represent the full unmodified historical sample."
        )
    return selection


def load_coco_selection(
    data_dir: str | Path,
    *,
    num_images: int,
    min_boxes_per_image: int = 4,
    max_boxes_per_image: int | None = None,
    seed: int = 42,
    download: bool = True,
    sample_manifest_path: str | Path | None = None,
) -> tuple[dict[str, Any], Path]:
    """Resolve deterministic COCO selection (or explicit frozen sample manifest) and cache images."""
    if sample_manifest_path is not None:
        mp = Path(sample_manifest_path)
        selection = _validate_and_slice_frozen_manifest(
            mp,
            num_images=num_images,
            min_boxes_per_image=min_boxes_per_image,
            max_boxes_per_image=max_boxes_per_image,
            seed=seed,
        )
        img_dir = ensure_coco_images_cached(data_dir=data_dir, entries=selection["images"], download=download)
        return selection, img_dir

    ann_json = ensure_coco_val_annotations(data_dir=data_dir, download=download)
    selection = select_coco_val_samples(
        ann_json,
        num_images=num_images,
        min_boxes_per_image=min_boxes_per_image,
        max_boxes_per_image=max_boxes_per_image,
        seed=seed,
    )
    img_dir = ensure_coco_images_cached(
        data_dir=data_dir, entries=selection["images"], download=download
    )
    return selection, img_dir


def build_coco_region_workload(
    data_dir: str | Path,
    num_images: int,
    regions_per_image: int,
    seed: int = 42,
    download: bool = True,
    min_boxes_per_image: int = 8,
) -> list[ImageRegions]:
    """Load COCO 2017 val images via cache-independent selection (padded deterministically if needed)."""
    selection, img_dir = load_coco_selection(
        data_dir=data_dir,
        num_images=num_images,
        min_boxes_per_image=min_boxes_per_image,
        max_boxes_per_image=None,
        seed=seed,
        download=download,
    )
    entries = selection["images"]
    rng = random.Random(seed)

    workload: list[ImageRegions] = []
    for entry in entries:
        img_path = img_dir / entry["file_name"]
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
        if len(boxes) < regions_per_image:
            extra = _sample_deterministic_boxes(
                rgb.width, rgb.height, regions_per_image - len(boxes), rng, f"{image_id}_aug"
            )
            boxes.extend(extra)
        workload.append(ImageRegions(image_id=image_id, image=rgb, regions=boxes))
    return workload
