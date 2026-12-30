"""Offline regression tests ensuring COCO 2017 sampling is 100% independent of cache history (P1-1)."""

from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image

from vision_bench.datasets.regions import (
    COCO_SAMPLING_PROTOCOL_VERSION,
    build_coco_region_workload,
    ensure_coco_val_subset,
    load_coco_selection,
)
from vision_bench.io_utils import detect_line_endings, write_json_canonical
from vision_bench.provenance import fingerprint_strings
from vision_bench.workloads.exp_f2_region_workload import _load_variable_coco_workload

REPO_ROOT = Path(__file__).resolve().parents[1]


def _seed_offline_coco_cache(data_dir: Path, num_pool_images: int = 80) -> Path:
    """Create a fully offline synthetic COCO val2017 annotation file + tiny local JPEG pool."""
    subset_dir = data_dir / "coco_val2017_subset"
    img_dir = subset_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(1234)
    images = []
    annotations = []
    ann_id = 1
    for i in range(1, num_pool_images + 1):
        img_id = 1000 + i
        fname = f"{img_id:012d}.jpg"
        w, h = 128, 96
        images.append({"id": img_id, "file_name": fname, "width": w, "height": h})

        # Create real tiny RGB image locally so ZERO network access is ever needed
        Image.new("RGB", (w, h), color=(i % 255, (i * 3) % 255, (i * 7) % 255)).save(img_dir / fname)

        # Vary box counts across [2..18] so min_boxes=4, 8, 10 select genuinely different subsets
        n_boxes = 2 + (i % 17)
        for _ in range(n_boxes):
            bw = rng.randint(18, 48)
            bh = rng.randint(18, 40)
            x = rng.randint(0, w - bw)
            y = rng.randint(0, h - bh)
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "iscrowd": 0,
                    "bbox": [float(x), float(y), float(bw), float(bh)],
                }
            )
            ann_id += 1
        # Inject one crowd box and one <16px tiny box that MUST be filtered out
        annotations.append({"id": ann_id, "image_id": img_id, "iscrowd": 1, "bbox": [10.0, 10.0, 30.0, 30.0]})
        ann_id += 1
        annotations.append({"id": ann_id, "image_id": img_id, "iscrowd": 0, "bbox": [5.0, 5.0, 10.0, 10.0]})
        ann_id += 1

    write_json_canonical(
        subset_dir / "instances_val2017.json",
        {"images": images, "annotations": annotations},
    )
    return subset_dir


def _extract_signature(data_dir: Path) -> tuple[list[str], list[int], list[list[tuple[float, ...]]], str]:
    workload, meta = _load_variable_coco_workload(
        data_dir=data_dir,
        num_images=20,
        min_boxes=4,
        max_boxes=16,
        seed=42,
        download=False,
    )
    assert meta["sampling_protocol"] == COCO_SAMPLING_PROTOCOL_VERSION
    img_ids = [item.image_id for item in workload]
    counts = [len(item.regions) for item in workload]
    coords = [[(b.x1, b.y1, b.x2, b.y2) for b in item.regions] for item in workload]
    return img_ids, counts, coords, str(meta["dataset_fingerprint_v2"])


def test_coco_selection_is_invariant_across_all_cache_histories(tmp_path: Path) -> None:
    """Identical F2 config must yield identical IDs, box counts, box coords, and fingerprint regardless of cache history."""
    # Scenario 1: Clean/direct F2 run (no prior manifest)
    d_direct = tmp_path / "s1_direct"
    _seed_offline_coco_cache(d_direct)
    sig_direct = _extract_signature(d_direct)

    # Scenario 2: Pre-downloaded 12 images with min_boxes=8 before F2
    d_pre12 = tmp_path / "s2_pre12"
    _seed_offline_coco_cache(d_pre12)
    ensure_coco_val_subset(d_pre12, max_images=12, min_boxes_per_image=8, seed=42, download=False)
    sig_pre12 = _extract_signature(d_pre12)

    # Scenario 3: Pre-downloaded 25 images with min_boxes=8 before F2
    d_pre25 = tmp_path / "s3_pre25"
    _seed_offline_coco_cache(d_pre25)
    ensure_coco_val_subset(d_pre25, max_images=25, min_boxes_per_image=8, seed=42, download=False)
    sig_pre25 = _extract_signature(d_pre25)

    # Scenario 4: Experiment C (build_coco_region_workload) run BEFORE F2
    d_expc = tmp_path / "s4_expc_first"
    _seed_offline_coco_cache(d_expc)
    _ = build_coco_region_workload(d_expc, num_images=8, regions_per_image=16, seed=42, download=False)
    sig_expc = _extract_signature(d_expc)

    # Scenario 5: Prior cache populated with DIFFERENT seed (seed=999)
    d_seed = tmp_path / "s5_diff_seed"
    _seed_offline_coco_cache(d_seed)
    ensure_coco_val_subset(d_seed, max_images=20, min_boxes_per_image=4, seed=999, download=False)
    sig_seed = _extract_signature(d_seed)

    # Scenario 6: Prior cache populated with DIFFERENT threshold (min_boxes=10) + stale legacy manifest.json
    d_thresh = tmp_path / "s6_diff_thresh_and_legacy_manifest"
    sub = _seed_offline_coco_cache(d_thresh)
    ensure_coco_val_subset(d_thresh, max_images=15, min_boxes_per_image=10, seed=42, download=False)
    # Plant a deceptive legacy manifest.json that MUST be ignored by v2 deterministic selection!
    write_json_canonical(
        sub / "manifest.json",
        {"seed": 42, "images": [{"image_id": "999999", "file_name": "fake.jpg", "width": 64, "height": 64, "boxes_xyxy": []}]},
    )
    sig_thresh = _extract_signature(d_thresh)

    for label, sig in [
        ("pre12", sig_pre12),
        ("pre25", sig_pre25),
        ("expc_first", sig_expc),
        ("diff_seed", sig_seed),
        ("diff_thresh", sig_thresh),
    ]:
        assert sig == sig_direct, f"Cache history '{label}' altered COCO selection!"


def test_recovered_historical_f2_sample_manifest_matches_published_fingerprint() -> None:
    """Verify the committed public historical F2 manifest reproduces exact 50 images, 505 regions, and v1 fingerprint."""
    hist_manifest = REPO_ROOT / "configs" / "manifests" / "coco_val2017_f2_historical_50images.json"
    assert hist_manifest.exists()
    raw = hist_manifest.read_bytes()
    assert detect_line_endings(raw) == "LF"

    data = json.loads(raw.decode("utf-8"))
    entries = data["images"]
    assert len(entries) == 50
    counts = [len(e["boxes_xyxy"]) for e in entries]
    assert sum(counts) == 505
    assert min(counts) == 4 and max(counts) == 16

    recomputed_v1 = fingerprint_strings([f"coco_{e['image_id']}:{len(e['boxes_xyxy'])}" for e in entries])
    assert recomputed_v1 == "b6c0fc46eada2944"
    assert data["historical_fingerprint_v1"] == "b6c0fc46eada2944"

    # Also verify load_coco_selection can parse the frozen manifest offline when images exist
    hist_f2_result = json.loads((REPO_ROOT / "results" / "full_gpu" / "exp_f2_region_workload.json").read_text(encoding="utf-8"))
    assert hist_f2_result["dataset_fingerprint"] == recomputed_v1
    assert hist_f2_result["box_count_summary"]["total_regions"] == 505

    # Verify load_coco_selection rejects missing images cleanly when download=False
    try:
        load_coco_selection(
            data_dir=REPO_ROOT / "nonexistent_cache_for_test",
            num_images=50,
            min_boxes_per_image=4,
            max_boxes_per_image=16,
            download=False,
            sample_manifest_path=hist_manifest,
        )
        raise AssertionError("Expected FileNotFoundError when download=False and images absent")
    except FileNotFoundError:
        pass
