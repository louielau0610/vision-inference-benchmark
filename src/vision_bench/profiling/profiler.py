"""Experiment E: torch.profiler bottleneck analysis and measured optimization A/B test."""

from __future__ import annotations

import gc
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile, record_function

from vision_bench.batching.strategies import RegionBatchEngine, verify_region_parity
from vision_bench.config import ProfilingConfig
from vision_bench.datasets.regions import (
    build_imagenette_region_workload,
    build_synthetic_region_workload,
)
from vision_bench.logging_utils import get_logger
from vision_bench.metrics.stats import paired_difference_ci, summarize_samples
from vision_bench.metrics.timing import (
    configure_tf32,
    cuda_sync,
    reset_peak_memory,
    set_deterministic_seed,
)
from vision_bench.models.registry import describe_model_metadata, load_model

logger = get_logger("profiling.profiler")


def _extract_top_profiler_ops(prof: profile, device: torch.device, top_k: int = 12) -> list[dict[str, Any]]:
    """Extract top time-consuming CPU and CUDA operators from torch.profiler."""
    avgs = prof.key_averages()
    has_cuda = device.type == "cuda"
    def _sort_key(evt: Any) -> float:
        if has_cuda:
            return float(
                getattr(evt, "self_device_time_total", 0.0)
                + getattr(evt, "self_cpu_time_total", 0.0)
            )
        return float(getattr(evt, "self_cpu_time_total", 0.0))

    ranked = sorted(avgs, key=_sort_key, reverse=True)[:top_k]
    rows: list[dict[str, Any]] = []
    for evt in ranked:
        dev_us = float(
            getattr(evt, "self_device_time_total", getattr(evt, "self_cuda_time_total", 0.0))
        )
        cpu_us = float(getattr(evt, "self_cpu_time_total", 0.0))
        rows.append(
            {
                "name": evt.key,
                "count": int(evt.count),
                "self_cpu_time_ms": round(cpu_us / 1000.0, 3),
                "self_device_time_ms": round(dev_us / 1000.0, 3),
                "total_cpu_time_ms": round(float(getattr(evt, "cpu_time_total", 0.0)) / 1000.0, 3),
            }
        )
    return rows


def _profile_single_engine_run(
    engine: RegionBatchEngine,
    workload: list[Any],
    device: torch.device,
    trace_path: Path | None = None,
) -> dict[str, Any]:
    """Capture a torch.profiler snapshot of one end-to-end region-batching execution."""
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    # Warmup outside profiler
    _ = engine.run(workload, strategy="cross_image")
    cuda_sync(device)

    with profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
    ) as prof:
        with record_function("region_inference_e2e"):
            res = engine.run(workload, strategy="cross_image")
        cuda_sync(device)

    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(str(trace_path))

    top_ops = _extract_top_profiler_ops(prof, device=device, top_k=12)
    pre_share = (res.preprocess_ms / res.total_ms * 100.0) if res.total_ms > 0 else 0.0
    inf_share = (res.inference_ms / res.total_ms * 100.0) if res.total_ms > 0 else 0.0

    return {
        "total_ms": res.total_ms,
        "preprocess_ms": res.preprocess_ms,
        "inference_ms": res.inference_ms,
        "preprocess_share_pct": round(pre_share, 2),
        "inference_share_pct": round(inf_share, 2),
        "peak_memory_mb": res.peak_memory_mb,
        "top_operators": top_ops,
    }


def run_experiment_e(
    cfg: ProfilingConfig,
    device: torch.device,
    data_dir: Path,
    output_dir: Path,
    seed: int = 42,
    pretrained: bool = True,
    allow_tf32: bool = False,
) -> dict[str, Any]:
    """Profile end-to-end multi-region inference, identify bottleneck, and verify optimization."""
    set_deterministic_seed(seed)
    tf32_state = configure_tf32(allow_tf32)
    rng = random.Random(seed)

    # Use real Imagenette photos if cached locally, else synthetic multi-size images
    if (data_dir / "imagenette2-320" / "val").exists():
        workload = build_imagenette_region_workload(
            data_dir=data_dir,
            num_images=cfg.num_images,
            regions_per_image=cfg.regions_per_image,
            seed=seed,
            download=False,
        )
        dataset_used = "imagenette_regions"
    else:
        workload = build_synthetic_region_workload(
            num_images=cfg.num_images,
            regions_per_image=cfg.regions_per_image,
            seed=seed,
        )
        dataset_used = "synthetic_regions"

    precision = cfg.precision
    if device.type == "cpu" and precision in {"fp16_amp", "fp16_cast"}:
        precision = "fp32"

    # Build three controlled pipeline variants:
    # 1) baseline_pil_cpu: standard PIL crop/resize on CPU + blocking H2D + NCHW
    # 2) opt_gpu_tensor_preprocess: upload each parent image once + GPU tensor crop/resize + pinned H2D
    # 3) opt_gpu_preprocess_channels_last: (2) + NHWC channels_last layout (GPU CNNs)
    loaded_base = load_model(cfg.model, pretrained=pretrained, device=device)
    model_meta = describe_model_metadata(loaded_base)

    variants: list[tuple[str, RegionBatchEngine]] = [
        (
            "baseline_pil_cpu",
            RegionBatchEngine(
                loaded_model=loaded_base,
                device=device,
                precision=precision,
                max_batch_size=cfg.max_batch_size,
                preprocessing_mode="pil_cpu",
                channels_last=False,
                pin_memory=False,
            ),
        ),
        (
            "opt_tensor_preprocess",
            RegionBatchEngine(
                loaded_model=loaded_base,
                device=device,
                precision=precision,
                max_batch_size=cfg.max_batch_size,
                preprocessing_mode="gpu_tensor",
                channels_last=False,
                pin_memory=(device.type == "cuda"),
            ),
        ),
    ]

    if device.type == "cuda" and loaded_base.spec.family in {"cnn", "lightweight_cnn"}:
        loaded_nhwc = load_model(cfg.model, pretrained=pretrained, device=device)
        variants.append(
            (
                "opt_tensor_preprocess_channels_last",
                RegionBatchEngine(
                    loaded_model=loaded_nhwc,
                    device=device,
                    precision=precision,
                    max_batch_size=cfg.max_batch_size,
                    preprocessing_mode="gpu_tensor",
                    channels_last=True,
                    pin_memory=True,
                ),
            )
        )

    # Step 1: Capture torch.profiler bottleneck traces for baseline and final variant
    traces_dir = output_dir / "traces"
    profiler_snapshots: dict[str, Any] = {}
    for v_name, engine in variants:
        trace_file = traces_dir / f"{v_name}.trace.json" if cfg.export_chrome_trace else None
        profiler_snapshots[v_name] = _profile_single_engine_run(
            engine=engine,
            workload=workload,
            device=device,
            trace_path=trace_file,
        )

    # Step 2: Controlled interleaved A/B benchmark across independent trials
    for _, engine in variants:
        for _ in range(max(1, cfg.warmup_trials)):
            _ = engine.run(workload, strategy="cross_image")

    trial_records: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in variants}
    last_outputs: dict[str, Any] = {}

    for trial_idx in range(cfg.num_trials):
        order = list(variants)
        rng.shuffle(order)
        for v_name, engine in order:
            reset_peak_memory(device)
            res = engine.run(workload, strategy="cross_image")
            last_outputs[v_name] = res
            rps = res.num_valid_regions / (res.total_ms / 1000.0) if res.total_ms > 0 else 0.0
            trial_records[v_name].append(
                {
                    "trial_index": trial_idx,
                    "total_ms": res.total_ms,
                    "preprocess_ms": res.preprocess_ms,
                    "inference_ms": res.inference_ms,
                    "regions_per_sec": rps,
                    "peak_memory_mb": res.peak_memory_mb,
                }
            )

    # Step 3: Statistical summaries, paired A/B difference CIs, and accuracy/parity trade-off check
    base_name = variants[0][0]
    base_totals = [t["total_ms"] for t in trial_records[base_name]]
    base_rps = [t["regions_per_sec"] for t in trial_records[base_name]]
    base_mem = float(np.max([t["peak_memory_mb"] for t in trial_records[base_name]]))
    base_res = last_outputs[base_name]

    variant_summaries: list[dict[str, Any]] = []
    for v_name, _ in variants:
        trials = trial_records[v_name]
        tot_s = summarize_samples([t["total_ms"] for t in trials], seed=seed)
        pre_s = summarize_samples([t["preprocess_ms"] for t in trials], seed=seed)
        inf_s = summarize_samples([t["inference_ms"] for t in trials], seed=seed)
        rps_s = summarize_samples([t["regions_per_sec"] for t in trials], seed=seed)
        peak_mem = float(np.max([t["peak_memory_mb"] for t in trials]))

        paired_lat = (
            paired_difference_ci(base_totals, [t["total_ms"] for t in trials], seed=seed)
            if v_name != base_name
            else None
        )
        paired_rps = (
            paired_difference_ci(base_rps, [t["regions_per_sec"] for t in trials], seed=seed)
            if v_name != base_name
            else None
        )
        parity = verify_region_parity(base_res, last_outputs[v_name])

        variant_summaries.append(
            {
                "variant": v_name,
                "num_trials": len(trials),
                "total_ms_mean": tot_s.mean,
                "total_ms_median": tot_s.median,
                "total_ms_std": tot_s.std,
                "total_ms_p95": tot_s.p95,
                "total_ms_ci95_low": tot_s.ci95_low,
                "total_ms_ci95_high": tot_s.ci95_high,
                "preprocess_ms_mean": pre_s.mean,
                "inference_ms_mean": inf_s.mean,
                "preprocess_share_pct": (pre_s.mean / tot_s.mean * 100.0) if tot_s.mean > 0 else 0.0,
                "regions_per_sec_mean": rps_s.mean,
                "regions_per_sec_ci95_low": rps_s.ci95_low,
                "regions_per_sec_ci95_high": rps_s.ci95_high,
                "speedup_vs_baseline": (
                    float(np.mean(base_totals)) / tot_s.mean if tot_s.mean > 0 else 1.0
                ),
                "peak_memory_mb": peak_mem,
                "memory_delta_mb_vs_baseline": peak_mem - base_mem,
                "paired_latency_diff_ms": paired_lat,
                "paired_throughput_diff_rps": paired_rps,
                "numerical_parity_vs_baseline": parity.to_dict(),
                "raw_trial_total_ms": [t["total_ms"] for t in trials],
                "raw_trial_preprocess_ms": [t["preprocess_ms"] for t in trials],
                "raw_trial_inference_ms": [t["inference_ms"] for t in trials],
            }
        )

    del loaded_base, variants
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    base_snap = profiler_snapshots[base_name]
    bottleneck_diagnosis = (
        f"In baseline PIL CPU crop/resize pipeline ({cfg.num_images} images x {cfg.regions_per_image} regions = "
        f"{cfg.num_images * cfg.regions_per_image} crops on {device}), preprocessing + host-to-device transfer "
        f"accounted for {base_snap['preprocess_share_pct']:.1f}% ({base_snap['preprocess_ms']:.2f} ms) of total "
        f"end-to-end latency ({base_snap['total_ms']:.2f} ms), vs {base_snap['inference_share_pct']:.1f}% "
        f"({base_snap['inference_ms']:.2f} ms) for model forward execution."
    )

    return {
        "experiment": "exp_e_profiling",
        "model": cfg.model,
        "model_meta": model_meta,
        "dataset": dataset_used,
        "device": str(device),
        "precision": precision,
        "tf32_state": tf32_state,
        "workload": {
            "num_images": cfg.num_images,
            "regions_per_image": cfg.regions_per_image,
            "total_regions": cfg.num_images * cfg.regions_per_image,
            "max_batch_size": cfg.max_batch_size,
        },
        "bottleneck_diagnosis": bottleneck_diagnosis,
        "profiler_snapshots": profiler_snapshots,
        "ab_comparison": variant_summaries,
    }
