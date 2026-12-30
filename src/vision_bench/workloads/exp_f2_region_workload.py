"""Experiment F2: Shared-Image Multi-Region Visual Encoding Workload on Public COCO 2017."""

from __future__ import annotations

import gc
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr

from vision_bench.batching.types import ImageRegions, RegionBox
from vision_bench.config import RegionWorkloadConfig
from vision_bench.datasets.regions import (
    COCO_SAMPLING_PROTOCOL_VERSION,
    build_synthetic_region_workload,
    load_coco_selection,
)
from vision_bench.logging_utils import get_logger
from vision_bench.metrics.stats import paired_difference_ci, summarize_samples
from vision_bench.metrics.timing import (
    configure_tf32,
    reset_peak_memory,
    set_deterministic_seed,
)
from vision_bench.models.registry import describe_model_metadata, load_model
from vision_bench.provenance import fingerprint_strings
from vision_bench.workloads.adapter import verify_workload_parity
from vision_bench.workloads.shared_region_vit import SharedImageViTRegionAdapter

logger = get_logger("workloads.exp_f2")


def _load_variable_coco_workload(
    data_dir: Path,
    num_images: int,
    min_boxes: int,
    max_boxes: int,
    seed: int,
    download: bool = True,
    sample_manifest_path: str | Path | None = None,
) -> tuple[list[ImageRegions], dict[str, Any]]:
    """Load real COCO 2017 val images via cache-independent deterministic selection."""
    selection, img_dir = load_coco_selection(
        data_dir=data_dir,
        num_images=num_images,
        min_boxes_per_image=min_boxes,
        max_boxes_per_image=max_boxes,
        seed=seed,
        download=download,
        sample_manifest_path=sample_manifest_path,
    )
    entries = selection["images"]
    workload: list[ImageRegions] = []
    for entry in entries:
        img_path = img_dir / entry["file_name"]
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
        image_id = f"coco_{entry['image_id']}"
        boxes = [
            RegionBox(
                region_id=f"{image_id}_gt{idx:03d}",
                x1=float(b[0]),
                y1=float(b[1]),
                x2=float(b[2]),
                y2=float(b[3]),
            )
            for idx, b in enumerate(entry["boxes_xyxy"][:max_boxes])
        ]
        workload.append(ImageRegions(image_id=image_id, image=rgb, regions=boxes))
    return workload, selection


def run_experiment_f2(
    cfg: RegionWorkloadConfig,
    device: torch.device,
    data_dir: Path,
    seed: int = 42,
    pretrained: bool = True,
    allow_tf32: bool = False,
) -> dict[str, Any]:
    """Run Experiment F2 on real variable-box COCO scenes (strictly scoped to public visual encoding)."""
    set_deterministic_seed(seed)
    tf32_state = configure_tf32(allow_tf32)
    rng = random.Random(seed)

    selection_meta: dict[str, Any] = {}
    if cfg.dataset == "coco_regions":
        workload, selection_meta = _load_variable_coco_workload(
            data_dir=data_dir,
            num_images=cfg.num_images,
            min_boxes=cfg.min_regions_per_image,
            max_boxes=cfg.max_regions_per_image,
            seed=seed,
            sample_manifest_path=cfg.sample_manifest_path,
        )
        dataset_fp = str(selection_meta["dataset_fingerprint_v2"])
    else:
        workload = build_synthetic_region_workload(
            num_images=cfg.num_images,
            regions_per_image=cfg.min_regions_per_image,
            seed=seed,
        )
        dataset_fp = fingerprint_strings([f"{w.image_id}:{len(w.regions)}" for w in workload])

    box_counts = [len(w.regions) for w in workload]
    total_regions = sum(box_counts)

    loaded = load_model(cfg.backbone, pretrained=pretrained, device=device)
    model_meta = describe_model_metadata(loaded)
    adapter = SharedImageViTRegionAdapter(loaded, device=device, focal_scale=1.2)

    # Configurations A–E mirroring shared-image + batched focal crop serving
    run_specs: list[tuple[str, str, int, str, float | None]] = [
        ("A_sequential_fp32", "sequential", 1, "fp32", None),
        ("B_shared_fp32_cb1", "shared_sequential", 1, "fp32", None),
    ]
    for cb in cfg.crop_batch_sizes:
        if cb > 1:
            run_specs.append((f"C_shared_fp32_cb{cb}", "shared_batched", cb, "fp32", None))

    if device.type == "cuda" and "fp16_amp" in cfg.precisions:
        best_cb = max(cfg.crop_batch_sizes)
        run_specs.append((f"D_shared_fp16_amp_cb{best_cb}", "shared_batched", best_cb, "fp16_amp", None))
        run_specs.append(
            (
                f"E_adaptive_view_fp16_cb{best_cb}",
                "adaptive_view",
                best_cb,
                "fp16_amp",
                cfg.adaptive_cosine_threshold,
            )
        )

    # Warmup
    for _, mode, cb, prec, tau in run_specs:
        for _ in range(max(1, cfg.warmup_trials)):
            _ = adapter.run_workload(
                workload[: min(2, len(workload))],
                mode=mode,
                crop_batch_size=cb,
                precision=prec,
                adaptive_threshold=tau,
            )

    # Interleaved multi-trial execution
    trial_data: dict[str, list[dict[str, Any]]] = {s[0]: [] for s in run_specs}
    last_outputs: dict[str, Any] = {}

    for t_idx in range(cfg.num_trials):
        order = list(run_specs)
        rng.shuffle(order)
        for label, mode, cb, prec, tau in order:
            reset_peak_memory(device)
            res = adapter.run_workload(
                workload,
                mode=mode,
                crop_batch_size=cb,
                precision=prec,
                adaptive_threshold=tau,
            )
            last_outputs[label] = res
            trial_data[label].append(
                {
                    "trial_index": t_idx,
                    "total_ms": res.total_ms,
                    "full_image_encode_ms": res.full_image_encode_ms,
                    "focal_crop_encode_ms": res.focal_crop_encode_ms,
                    "fusion_and_pool_ms": res.fusion_and_pool_ms,
                    "fallback_ms": res.fallback_ms,
                    "regions_per_sec": res.regions_per_sec,
                    "peak_memory_mb": res.peak_memory_mb,
                    "peak_reserved_mb": res.peak_reserved_mb,
                    "fallback_count": res.fallback_count,
                }
            )

    # Evaluate whether global/local view cosine correlates with FP16-vs-FP32 feature drift
    view_signal_analysis: dict[str, Any] = {}
    ref_out = last_outputs["A_sequential_fp32"]
    fp16_keys = [k for k in last_outputs if k.startswith("D_shared_fp16")]
    if fp16_keys:
        fp16_out = last_outputs[fp16_keys[0]]
        gl_cos = np.array([p.global_local_cosine or 0.0 for p in fp16_out.predictions], dtype=np.float64)
        feat_drifts = np.array(
            [
                float(
                    np.linalg.norm(
                        p_f.feature_vector.astype(np.float64) - p_r.feature_vector.astype(np.float64)
                    )
                )
                for p_r, p_f in zip(ref_out.predictions, fp16_out.predictions, strict=True)
                if p_r.feature_vector is not None and p_f.feature_vector is not None
            ],
            dtype=np.float64,
        )
        if len(gl_cos) >= 5 and np.std(gl_cos) > 0 and np.std(feat_drifts) > 0:
            rho, pval = spearmanr(gl_cos, feat_drifts)
            view_signal_analysis = {
                "signal": "global_local_view_cosine",
                "target": "fp16_vs_fp32_fused_feature_l2_drift",
                "num_regions": int(len(gl_cos)),
                "spearman_rho": float(rho),
                "p_value": float(pval),
                "mean_gl_cosine": float(np.mean(gl_cos)),
                "mean_fp16_feature_l2_drift": float(np.mean(feat_drifts)),
                "max_fp16_feature_l2_drift": float(np.max(feat_drifts)),
                "interpretation": (
                    "Tests whether global/local view disagreement predicts numerical drift in dual-view "
                    "visual encoding before deploying adaptive precision fallback."
                ),
            }

    seq_totals = [t["total_ms"] for t in trial_data["A_sequential_fp32"]]
    seq_mean_ms = float(np.mean(seq_totals))
    records: list[dict[str, Any]] = []

    for label, mode, cb, prec, tau in run_specs:
        trials = trial_data[label]
        tot_s = summarize_samples([t["total_ms"] for t in trials], seed=seed)
        rps_s = summarize_samples([t["regions_per_sec"] for t in trials], seed=seed)
        parity = verify_workload_parity(ref_out, last_outputs[label])

        records.append(
            {
                "experiment": "exp_f2_region_workload",
                "config_label": label,
                "mode": mode,
                "crop_batch_size": cb,
                "precision": prec,
                "adaptive_threshold": tau,
                "model": cfg.backbone,
                "model_meta": model_meta,
                "device": str(device),
                "dataset": cfg.dataset,
                "num_images": len(workload),
                "total_regions": total_regions,
                "num_trials": len(trials),
                "total_ms_mean": tot_s.mean,
                "total_ms_std": tot_s.std,
                "total_ms_ci95_low": tot_s.ci95_low,
                "total_ms_ci95_high": tot_s.ci95_high,
                "full_image_encode_ms_mean": float(np.mean([t["full_image_encode_ms"] for t in trials])),
                "focal_crop_encode_ms_mean": float(np.mean([t["focal_crop_encode_ms"] for t in trials])),
                "fusion_and_pool_ms_mean": float(np.mean([t["fusion_and_pool_ms"] for t in trials])),
                "fallback_ms_mean": float(np.mean([t["fallback_ms"] for t in trials])),
                "fallback_count": int(trials[0]["fallback_count"]),
                "fallback_rate": (trials[0]["fallback_count"] / total_regions) if total_regions > 0 else 0.0,
                "regions_per_sec_mean": rps_s.mean,
                "regions_per_sec_ci95_low": rps_s.ci95_low,
                "regions_per_sec_ci95_high": rps_s.ci95_high,
                "speedup_vs_sequential": (seq_mean_ms / tot_s.mean) if tot_s.mean > 0 else 1.0,
                "paired_diff_ms_vs_sequential": (
                    paired_difference_ci(seq_totals, [t["total_ms"] for t in trials], seed=seed)
                    if label != "A_sequential_fp32"
                    else None
                ),
                "peak_memory_mb": float(np.max([t["peak_memory_mb"] for t in trials])),
                "peak_reserved_mb": float(np.max([t["peak_reserved_mb"] for t in trials])),
                "parity": parity.to_dict(),
                "raw_trial_total_ms": [t["total_ms"] for t in trials],
            }
        )

    del loaded, adapter
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "experiment": "exp_f2_region_workload",
        "evidence_scope": (
            "Public shared-image + batched focal-crop ViT-B/16 dual-view visual encoding on real "
            "COCO 2017 multi-object validation images. Distinct from image classification benchmarks "
            "and external training-free region captioning models (which require separate decoder/memory weights)."
        ),
        "dataset": cfg.dataset,
        "dataset_fingerprint": dataset_fp,
        "source_manifest_fingerprint": selection_meta.get("source_manifest_fingerprint"),
        "is_derived_subset": bool(selection_meta.get("is_derived_subset", False)),
        "sampling_protocol": selection_meta.get(
            "sampling_protocol",
            COCO_SAMPLING_PROTOCOL_VERSION if cfg.dataset == "coco_regions" else "synthetic_deterministic",
        ),
        "legacy_fingerprint_v1": fingerprint_strings(
            [f"{w.image_id}:{len(w.regions)}" for w in workload]
        ),
        "box_count_summary": {
            "num_images": len(workload),
            "total_regions": total_regions,
            "min_boxes_per_image": int(min(box_counts)) if box_counts else 0,
            "max_boxes_per_image": int(max(box_counts)) if box_counts else 0,
            "mean_boxes_per_image": float(np.mean(box_counts)) if box_counts else 0.0,
        },
        "tf32_state": tf32_state,
        "view_disagreement_signal_analysis": view_signal_analysis,
        "records": records,
    }
