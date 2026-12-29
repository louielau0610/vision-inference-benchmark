"""Experiment C: Region-Level Batched Inference Performance and Parity Verification."""

from __future__ import annotations

import gc
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vision_bench.batching.strategies import RegionBatchEngine, verify_region_parity
from vision_bench.config import RegionBatchingConfig
from vision_bench.datasets.regions import (
    build_coco_region_workload,
    build_imagenette_region_workload,
    build_synthetic_region_workload,
)
from vision_bench.logging_utils import get_logger
from vision_bench.metrics.stats import summarize_samples
from vision_bench.metrics.timing import (
    configure_tf32,
    reset_peak_memory,
    set_deterministic_seed,
)
from vision_bench.models.registry import describe_model_metadata, load_model

logger = get_logger("benchmarks.exp_c")


def run_experiment_c(
    cfg: RegionBatchingConfig,
    device: torch.device,
    data_dir: Path,
    seed: int = 42,
    pretrained: bool = True,
    allow_tf32: bool = False,
    randomize_order: bool = True,
) -> dict[str, Any]:
    """Run Experiment C across strategies and regions-per-image counts with parity audits."""
    set_deterministic_seed(seed)
    tf32_state = configure_tf32(allow_tf32)
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []

    for model_name in cfg.models:
        loaded = load_model(model_name, pretrained=pretrained, device=device)
        model_meta = describe_model_metadata(loaded)

        # Ensure sequential is always run so parity verification has a golden reference
        strategies = list(cfg.strategies)
        if "sequential" not in strategies:
            strategies.insert(0, "sequential")

        for r_per_img in cfg.regions_per_image:
            if cfg.dataset == "coco_regions":
                workload = build_coco_region_workload(
                    data_dir=data_dir,
                    num_images=cfg.num_images,
                    regions_per_image=r_per_img,
                    seed=seed,
                    download=True,
                )
            elif cfg.dataset == "imagenette_regions":
                workload = build_imagenette_region_workload(
                    data_dir=data_dir,
                    num_images=cfg.num_images,
                    regions_per_image=r_per_img,
                    seed=seed,
                    download=True,
                )
            else:
                workload = build_synthetic_region_workload(
                    num_images=cfg.num_images,
                    regions_per_image=r_per_img,
                    seed=seed,
                )

            total_regions = sum(len(item.regions) for item in workload)
            engine = RegionBatchEngine(
                loaded_model=loaded,
                device=device,
                precision=cfg.precision,
                max_batch_size=cfg.max_batch_size,
                preprocessing_mode="pil_cpu",
            )

            # Warmup each strategy
            for strat in strategies:
                for _ in range(max(1, cfg.warmup_trials)):
                    _ = engine.run(workload, strategy=strat)

            # Interleaved independent trials across strategies
            trial_data: dict[str, list[dict[str, Any]]] = {s: [] for s in strategies}
            ref_result = None
            last_results: dict[str, Any] = {}

            for trial_idx in range(cfg.num_trials):
                order = list(strategies)
                if randomize_order:
                    rng.shuffle(order)

                for strat in order:
                    reset_peak_memory(device)
                    res = engine.run(workload, strategy=strat)
                    last_results[strat] = res
                    if strat == "sequential" and ref_result is None:
                        ref_result = res

                    rps = (
                        res.num_valid_regions / (res.total_ms / 1000.0)
                        if res.total_ms > 0
                        else 0.0
                    )
                    trial_data[strat].append(
                        {
                            "trial_index": trial_idx,
                            "total_ms": res.total_ms,
                            "preprocess_ms": res.preprocess_ms,
                            "inference_ms": res.inference_ms,
                            "regions_per_sec": rps,
                            "peak_memory_mb": res.peak_memory_mb,
                            "num_batches": res.num_batches_executed,
                            "oom_retries": res.oom_retries,
                        }
                    )

            assert ref_result is not None
            seq_rps_mean = float(
                np.mean([t["regions_per_sec"] for t in trial_data["sequential"]])
            )

            for strat in strategies:
                trials = trial_data[strat]
                total_sum = summarize_samples([t["total_ms"] for t in trials], seed=seed)
                pre_sum = summarize_samples([t["preprocess_ms"] for t in trials], seed=seed)
                inf_sum = summarize_samples([t["inference_ms"] for t in trials], seed=seed)
                rps_sum = summarize_samples([t["regions_per_sec"] for t in trials], seed=seed)
                peak_mem = float(np.max([t["peak_memory_mb"] for t in trials]))
                parity = verify_region_parity(ref_result, last_results[strat])

                records.append(
                    {
                        "experiment": "exp_c_region_batching",
                        "model": model_name,
                        "model_family": loaded.spec.family,
                        "model_meta": model_meta,
                        "dataset": cfg.dataset,
                        "precision": cfg.precision,
                        "device": str(device),
                        "num_images": cfg.num_images,
                        "regions_per_image": r_per_img,
                        "total_regions": total_regions,
                        "max_batch_size": cfg.max_batch_size,
                        "strategy": strat,
                        "status": "ok",
                        "num_trials": len(trials),
                        "num_batches_executed": last_results[strat].num_batches_executed,
                        "oom_retries": int(sum(t["oom_retries"] for t in trials)),
                        "total_ms_mean": total_sum.mean,
                        "total_ms_median": total_sum.median,
                        "total_ms_std": total_sum.std,
                        "total_ms_p95": total_sum.p95,
                        "total_ms_ci95_low": total_sum.ci95_low,
                        "total_ms_ci95_high": total_sum.ci95_high,
                        "preprocess_ms_mean": pre_sum.mean,
                        "inference_ms_mean": inf_sum.mean,
                        "regions_per_sec_mean": rps_sum.mean,
                        "regions_per_sec_std": rps_sum.std,
                        "regions_per_sec_ci95_low": rps_sum.ci95_low,
                        "regions_per_sec_ci95_high": rps_sum.ci95_high,
                        "speedup_vs_sequential": (
                            rps_sum.mean / seq_rps_mean if seq_rps_mean > 0 else 1.0
                        ),
                        "peak_memory_mb": peak_mem,
                        "parity": parity.to_dict(),
                        "raw_trial_total_ms": [t["total_ms"] for t in trials],
                        "raw_trial_rps": [t["regions_per_sec"] for t in trials],
                    }
                )
            logger.info(
                "Exp C completed model=%s regions/img=%d (total=%d)",
                model_name,
                r_per_img,
                total_regions,
            )

        del loaded
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "experiment": "exp_c_region_batching",
        "dataset": cfg.dataset,
        "tf32_state": tf32_state,
        "records": records,
    }
