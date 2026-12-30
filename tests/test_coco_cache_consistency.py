"""Offline regression tests ensuring COCO 2017 sampling is 100% independent of cache history (P1-1)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
from PIL import Image

from vision_bench.datasets.regions import (
    COCO_SAMPLING_PROTOCOL_VERSION,
    build_coco_region_workload,
    compute_coco_selection_fingerprint,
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
    with pytest.raises(FileNotFoundError):
        load_coco_selection(
            data_dir=REPO_ROOT / "nonexistent_cache_for_test",
            num_images=50,
            min_boxes_per_image=4,
            max_boxes_per_image=16,
            download=False,
            sample_manifest_path=hist_manifest,
        )


def test_frozen_manifest_integrity_cropping_coordinate_mutation_and_fingerprint_separation(
    tmp_path: Path,
) -> None:
    """Verify frozen manifest integrity checks, effective fingerprint recomputation on crops, and source separation."""
    hist_manifest = REPO_ROOT / "configs" / "manifests" / "coco_val2017_f2_historical_50images.json"
    raw = json.loads(hist_manifest.read_text(encoding="utf-8"))

    # Seed tiny local placeholder JPEGs matching the 50 manifest filenames (100% offline)
    data_dir = tmp_path / "offline_data"
    img_dir = data_dir / "coco_val2017_subset" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    tiny = Image.new("RGB", (32, 32), color=(12, 34, 56))
    for entry in raw["images"]:
        tiny.save(img_dir / entry["file_name"])

    # 1. Full unmodified historical manifest
    sel_full, _ = load_coco_selection(
        data_dir=data_dir,
        num_images=50,
        min_boxes_per_image=4,
        max_boxes_per_image=16,
        download=False,
        sample_manifest_path=hist_manifest,
    )
    assert sel_full["num_images"] == 50
    assert sel_full["total_regions"] == 505
    assert sel_full["min_boxes_per_image"] == 4
    assert sel_full["max_boxes_per_image"] == 16
    assert sel_full["is_derived_subset"] is False
    assert sel_full["dataset_fingerprint_v2"] == "b092b049df2e460c"
    assert sel_full["effective_dataset_fingerprint"] == "b092b049df2e460c"
    assert sel_full["source_manifest_fingerprint"] == "b092b049df2e460c"
    assert sel_full["historical_fingerprint_v1"] == "b6c0fc46eada2944"
    assert sel_full["source_historical_fingerprint_v1"] == "b6c0fc46eada2944"
    assert sel_full["historical_run_id"] == "20261229T151941Z_f2regionwo_3df09b"
    assert sel_full["source_historical_run_id"] == "20261229T151941Z_f2regionwo_3df09b"

    # 2. Image-count crop (10 images / 110 regions)
    sel_n10, _ = load_coco_selection(
        data_dir=data_dir,
        num_images=10,
        min_boxes_per_image=4,
        max_boxes_per_image=16,
        download=False,
        sample_manifest_path=hist_manifest,
    )
    assert sel_n10["num_images"] == 10
    assert sel_n10["total_regions"] == 110
    assert sel_n10["min_boxes_per_image"] == 4
    assert sel_n10["max_boxes_per_image"] == 16
    assert sel_n10["is_derived_subset"] is True
    assert sel_n10["dataset_fingerprint_v2"] == "8f62ad1f00eaa59a"
    assert sel_n10["effective_dataset_fingerprint"] == "8f62ad1f00eaa59a"
    assert sel_n10["source_manifest_fingerprint"] == "b092b049df2e460c"
    assert sel_n10["source_historical_fingerprint_v1"] == "b6c0fc46eada2944"
    assert sel_n10["source_historical_run_id"] == "20261229T151941Z_f2regionwo_3df09b"
    # Must NOT mislabel cropped subset as the full historical run
    assert "historical_fingerprint_v1" not in sel_n10
    assert "historical_run_id" not in sel_n10
    assert sel_n10["effective_fingerprint_v1"] != "b6c0fc46eada2944"
    assert sel_n10["dataset_fingerprint_v2"] == compute_coco_selection_fingerprint(
        sel_n10["images"],
        protocol_version=sel_n10["sampling_protocol"],
        dataset_version=sel_n10["dataset_version"],
        seed=sel_n10["seed"],
        min_boxes_per_image=sel_n10["min_boxes_per_image"],
        max_boxes_per_image=sel_n10["max_boxes_per_image"],
        min_box_side=sel_n10["min_box_side"],
    )

    # 3. Region-cap crop (50 images / max 8 boxes -> 354 regions)
    sel_max8, _ = load_coco_selection(
        data_dir=data_dir,
        num_images=50,
        min_boxes_per_image=4,
        max_boxes_per_image=8,
        download=False,
        sample_manifest_path=hist_manifest,
    )
    assert sel_max8["num_images"] == 50
    assert sel_max8["total_regions"] == 354
    assert sel_max8["min_boxes_per_image"] == 4
    assert sel_max8["max_boxes_per_image"] == 8
    assert sel_max8["is_derived_subset"] is True
    assert sel_max8["dataset_fingerprint_v2"] == "13055099884a94dc"
    assert sel_max8["effective_dataset_fingerprint"] == "13055099884a94dc"
    assert sel_max8["source_manifest_fingerprint"] == "b092b049df2e460c"
    assert sel_max8["source_historical_fingerprint_v1"] == "b6c0fc46eada2944"
    assert "historical_fingerprint_v1" not in sel_max8
    assert "historical_run_id" not in sel_max8
    assert sel_max8["dataset_fingerprint_v2"] == compute_coco_selection_fingerprint(
        sel_max8["images"],
        protocol_version=sel_max8["sampling_protocol"],
        dataset_version=sel_max8["dataset_version"],
        seed=sel_max8["seed"],
        min_boxes_per_image=sel_max8["min_boxes_per_image"],
        max_boxes_per_image=sel_max8["max_boxes_per_image"],
        min_box_side=sel_max8["min_box_side"],
    )

    # 4a. Box coordinate mutation with stale source fingerprint MUST fail integrity validation
    mutated_stale = json.loads(hist_manifest.read_text(encoding="utf-8"))
    mutated_stale["images"][0]["boxes_xyxy"][0][0] += 5.0
    p_stale = tmp_path / "mutated_stale.json"
    write_json_canonical(p_stale, mutated_stale)
    with pytest.raises(ValueError, match="dataset_fingerprint_v2"):
        load_coco_selection(
            data_dir=data_dir,
            num_images=50,
            min_boxes_per_image=4,
            max_boxes_per_image=16,
            download=False,
            sample_manifest_path=p_stale,
        )

    # 4b. Validly re-signed coordinate change produces a genuinely distinct effective fingerprint
    mutated_valid = json.loads(hist_manifest.read_text(encoding="utf-8"))
    mutated_valid["images"][0]["boxes_xyxy"][0][0] += 5.0
    new_coord_fp = compute_coco_selection_fingerprint(
        mutated_valid["images"],
        protocol_version=mutated_valid["sampling_protocol"],
        dataset_version=mutated_valid["dataset_version"],
        seed=mutated_valid["seed"],
        min_boxes_per_image=mutated_valid["min_boxes_per_image"],
        max_boxes_per_image=mutated_valid["max_boxes_per_image"],
    )
    mutated_valid["dataset_fingerprint_v2"] = new_coord_fp
    p_coord = tmp_path / "mutated_valid.json"
    write_json_canonical(p_coord, mutated_valid)
    sel_coord, _ = load_coco_selection(
        data_dir=data_dir,
        num_images=50,
        min_boxes_per_image=4,
        max_boxes_per_image=16,
        download=False,
        sample_manifest_path=p_coord,
    )
    assert sel_coord["effective_dataset_fingerprint"] == new_coord_fp
    assert sel_coord["effective_dataset_fingerprint"] != "b092b049df2e460c"

    # 5. Wrong source fingerprints or invalid bounds MUST raise ValueError
    bad_v2 = json.loads(hist_manifest.read_text(encoding="utf-8"))
    bad_v2["dataset_fingerprint_v2"] = "0000000000000000"
    p_bad_v2 = tmp_path / "bad_v2.json"
    write_json_canonical(p_bad_v2, bad_v2)
    with pytest.raises(ValueError, match="dataset_fingerprint_v2"):
        load_coco_selection(
            data_dir=data_dir,
            num_images=50,
            min_boxes_per_image=4,
            max_boxes_per_image=16,
            download=False,
            sample_manifest_path=p_bad_v2,
        )

    bad_v1 = json.loads(hist_manifest.read_text(encoding="utf-8"))
    bad_v1["historical_fingerprint_v1"] = "ffffffffffffffff"
    p_bad_v1 = tmp_path / "bad_v1.json"
    write_json_canonical(p_bad_v1, bad_v1)
    with pytest.raises(ValueError, match="historical_fingerprint_v1"):
        load_coco_selection(
            data_dir=data_dir,
            num_images=50,
            min_boxes_per_image=4,
            max_boxes_per_image=16,
            download=False,
            sample_manifest_path=p_bad_v1,
        )

    with pytest.raises(ValueError, match="eligible images"):
        load_coco_selection(
            data_dir=data_dir,
            num_images=60,
            min_boxes_per_image=4,
            max_boxes_per_image=16,
            download=False,
            sample_manifest_path=hist_manifest,
        )
