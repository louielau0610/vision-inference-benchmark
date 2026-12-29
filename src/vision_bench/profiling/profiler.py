"""Experiment E: torch.profiler bottleneck analysis and 2x2 factorial parity/performance ablation."""

from __future__ import annotations

import copy
import gc
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, record_function

from vision_bench.batching.strategies import (
    RegionBatchEngine,
    compare_flip_sets,
    verify_region_parity_detailed,
)
from vision_bench.batching.validation import validate_workload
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
from vision_bench.models.registry import LoadedModel, describe_model_metadata, load_model
from vision_bench.provenance import fingerprint_strings

logger = get_logger("profiling.profiler")


def _extract_top_profiler_ops(
    prof: profile, device: torch.device, top_k: int = 12
) -> list[dict[str, Any]]:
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
    """Capture ONE isolated torch.profiler snapshot (strictly distinct from multi-trial timing)."""
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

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
    overhead_ms = max(0.0, res.total_ms - res.preprocess_ms - res.inference_ms)
    pre_share = (res.preprocess_ms / res.total_ms * 100.0) if res.total_ms > 0 else 0.0
    inf_share = (res.inference_ms / res.total_ms * 100.0) if res.total_ms > 0 else 0.0

    return {
        "measurement_type": "single_run_profiler_snapshot_with_instrumentation_overhead",
        "total_ms": res.total_ms,
        "preprocess_ms": res.preprocess_ms,
        "inference_ms": res.inference_ms,
        "remaining_overhead_ms": overhead_ms,
        "preprocess_share_pct": round(pre_share, 2),
        "inference_share_pct": round(inf_share, 2),
        "peak_memory_mb": res.peak_memory_mb,
        "peak_reserved_mb": res.peak_reserved_mb,
        "top_operators": top_ops,
    }


def _diagnose_preprocessing_tensor_divergence(
    loaded: LoadedModel,
    workload: list[Any],
    device: torch.device,
) -> dict[str, Any]:
    """Quantify exact preprocessed input tensor divergence between PIL CPU and GPU F.interpolate."""
    valid_regions, _ = validate_workload(workload)
    if not valid_regions:
        return {}

    images = [item.image for item in workload]
    out_size = loaded.spec.input_size
    mean = torch.tensor(loaded.spec.mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(loaded.spec.std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_scale = float(np.mean(loaded.spec.std) * 255.0)

    pil_list: list[torch.Tensor] = []
    gpu_aa_list: list[torch.Tensor] = []
    gpu_noaa_list: list[torch.Tensor] = []

    with torch.inference_mode():
        gpu_imgs: dict[int, torch.Tensor] = {}
        for idx in sorted({r.image_index for r in valid_regions}):
            rgb = images[idx].convert("RGB") if images[idx].mode != "RGB" else images[idx]
            arr = np.array(rgb, dtype=np.uint8, copy=True)
            gpu_imgs[idx] = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(
                device=device, dtype=torch.float32
            ) / 255.0

        for reg in valid_regions:
            crop_pil = images[reg.image_index].crop(reg.box_clamped)
            pil_list.append(loaded.preprocess_crop_pil(crop_pil))

            x1, y1, x2, y2 = reg.box_clamped
            crop_t = gpu_imgs[reg.image_index][:, :, y1:y2, x1:x2]
            r_aa = (
                F.interpolate(
                    crop_t, size=(out_size, out_size), mode="bilinear", align_corners=False, antialias=True
                )
                - mean
            ) / std
            r_noaa = (
                F.interpolate(
                    crop_t, size=(out_size, out_size), mode="bilinear", align_corners=False, antialias=False
                )
                - mean
            ) / std
            gpu_aa_list.append(r_aa.squeeze(0).cpu())
            gpu_noaa_list.append(r_noaa.squeeze(0).cpu())

    t_pil = torch.stack(pil_list, dim=0)
    t_aa = torch.stack(gpu_aa_list, dim=0)
    t_noaa = torch.stack(gpu_noaa_list, dim=0)

    def _stats(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
        d = (b - a).abs()
        return {
            "normalized_tensor_mae": float(d.mean().item()),
            "normalized_tensor_max_abs_diff": float(d.max().item()),
            "normalized_tensor_rmse": float(torch.sqrt(torch.mean((b - a) ** 2)).item()),
            "approx_uint8_pixel_mae": float(d.mean().item() * std_scale),
            "approx_uint8_pixel_max_diff": float(d.max().item() * std_scale),
        }

    return {
        "num_regions_compared": len(valid_regions),
        "pil_vs_gpu_bilinear_antialias": _stats(t_pil, t_aa),
        "pil_vs_gpu_bilinear_no_antialias": _stats(t_pil, t_noaa),
        "gpu_antialias_vs_no_antialias": _stats(t_aa, t_noaa),
        "attribution_note": (
            "PIL uses integer-quantized uint8 bilinear resampling with distinct boundary/rounding "
            "semantics compared to float32 PyTorch F.interpolate(mode='bilinear', antialias=True). "
            "Even with antialias=True, residual sub-pixel/rounding differences enter the network."
        ),
    }


def _clone_loaded_model(loaded: LoadedModel, device: torch.device) -> LoadedModel:
    """Create an independent model instance with identical weights for controlled memory-format cells."""
    cloned = copy.deepcopy(loaded.model).eval().to(device)
    for p in cloned.parameters():
        p.requires_grad_(False)
    return LoadedModel(
        spec=loaded.spec,
        model=cloned,
        pretrained=loaded.pretrained,
        weights_version=loaded.weights_version,
        num_parameters=loaded.num_parameters,
        categories=loaded.categories,
        preprocess_pil=loaded.preprocess_pil,
    )


def run_experiment_e(
    cfg: ProfilingConfig,
    device: torch.device,
    data_dir: Path,
    output_dir: Path,
    seed: int = 42,
    pretrained: bool = True,
    allow_tf32: bool = False,
) -> dict[str, Any]:
    """Run Experiment E: torch.profiler diagnosis + controlled 2x2 factorial parity & timing study."""
    set_deterministic_seed(seed)
    tf32_state = configure_tf32(allow_tf32)
    rng = random.Random(seed)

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

    valid_regions, _ = validate_workload(workload)
    bbox_by_index = {r.original_index: r.box_clamped for r in valid_regions}
    dataset_fp = fingerprint_strings(
        [f"{r.image_id}:{r.region_id}:{r.box_clamped}" for r in valid_regions]
    )

    precision = cfg.precision
    if device.type == "cpu" and precision in {"fp16_amp", "fp16_cast"}:
        precision = "fp32"

    loaded_base = load_model(cfg.model, pretrained=pretrained, device=device)
    model_meta = describe_model_metadata(loaded_base)

    # 2x2 Controlled Factorial Design:
    #   A  (pil_nchw):          PIL CPU preprocess + NCHW
    #   A2 (pil_channels_last): PIL CPU preprocess + Channels Last (CUDA CNNs)
    #   B  (gpu_nchw):          GPU Tensor preprocess (pinned H2D) + NCHW
    #   C  (gpu_channels_last): GPU Tensor preprocess (pinned H2D) + Channels Last (CUDA CNNs)
    cell_specs: list[tuple[str, str, str, RegionBatchEngine]] = [
        (
            "pil_nchw",
            "pil_cpu",
            "nchw",
            RegionBatchEngine(
                loaded_model=_clone_loaded_model(loaded_base, device),
                device=device,
                precision=precision,
                max_batch_size=cfg.max_batch_size,
                preprocessing_mode="pil_cpu",
                channels_last=False,
                pin_memory=False,
            ),
        ),
        (
            "gpu_nchw",
            "gpu_tensor",
            "nchw",
            RegionBatchEngine(
                loaded_model=_clone_loaded_model(loaded_base, device),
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
        cell_specs.insert(
            1,
            (
                "pil_channels_last",
                "pil_cpu",
                "channels_last",
                RegionBatchEngine(
                    loaded_model=_clone_loaded_model(loaded_base, device),
                    device=device,
                    precision=precision,
                    max_batch_size=cfg.max_batch_size,
                    preprocessing_mode="pil_cpu",
                    channels_last=True,
                    pin_memory=False,
                ),
            ),
        )
        cell_specs.append(
            (
                "gpu_channels_last",
                "gpu_tensor",
                "channels_last",
                RegionBatchEngine(
                    loaded_model=_clone_loaded_model(loaded_base, device),
                    device=device,
                    precision=precision,
                    max_batch_size=cfg.max_batch_size,
                    preprocessing_mode="gpu_tensor",
                    channels_last=True,
                    pin_memory=True,
                ),
            )
        )

    # Diagnostic 1: Direct input tensor divergence (PIL vs GPU interpolation/antialiasing)
    input_diagnostics = _diagnose_preprocessing_tensor_divergence(loaded_base, workload, device)

    # Diagnostic 2: Single-run torch.profiler snapshots (strictly separated from multi-trial timing!)
    traces_dir = output_dir / "traces"
    single_run_profiler_snapshots: dict[str, Any] = {}
    for cell_name, _, _, engine in cell_specs:
        trace_file = traces_dir / f"{cell_name}.trace.json" if cfg.export_chrome_trace else None
        single_run_profiler_snapshots[cell_name] = _profile_single_engine_run(
            engine=engine,
            workload=workload,
            device=device,
            trace_path=trace_file,
        )

    # Step 3: Multi-trial controlled interleaved benchmark (NO profiler overhead!)
    for _, _, _, engine in cell_specs:
        for _ in range(max(1, cfg.warmup_trials)):
            _ = engine.run(workload, strategy="cross_image")

    trial_records: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _, _ in cell_specs}
    final_outputs: dict[str, Any] = {}

    for trial_idx in range(cfg.num_trials):
        order = list(cell_specs)
        rng.shuffle(order)
        for cell_name, _, _, engine in order:
            reset_peak_memory(device)
            res = engine.run(workload, strategy="cross_image")
            final_outputs[cell_name] = res
            overhead_ms = max(0.0, res.total_ms - res.preprocess_ms - res.inference_ms)
            rps = res.num_valid_regions / (res.total_ms / 1000.0) if res.total_ms > 0 else 0.0
            trial_records[cell_name].append(
                {
                    "trial_index": trial_idx,
                    "total_ms": res.total_ms,
                    "preprocess_ms": res.preprocess_ms,
                    "inference_ms": res.inference_ms,
                    "remaining_overhead_ms": overhead_ms,
                    "regions_per_sec": rps,
                    "peak_memory_mb": res.peak_memory_mb,
                    "peak_reserved_mb": res.peak_reserved_mb,
                }
            )

    # Step 4: Complete pairwise numerical parity attribution across ALL pairs!
    pairwise_parity: dict[str, Any] = {}
    cell_names = [c[0] for c in cell_specs]
    audits_obj: dict[str, Any] = {}
    for i in range(len(cell_names)):
        for j in range(i + 1, len(cell_names)):
            ref_n, cand_n = cell_names[i], cell_names[j]
            audit = verify_region_parity_detailed(
                reference=final_outputs[ref_n],
                candidate=final_outputs[cand_n],
                reference_label=ref_n,
                candidate_label=cand_n,
                bbox_by_index=bbox_by_index,
            )
            key = f"{ref_n}_vs_{cand_n}"
            audits_obj[key] = audit
            pairwise_parity[key] = audit.to_dict()

    # Flip-set comparison explicitly checking A vs B against A vs C (fixes P0 attribution gap!)
    flip_set_comparisons: dict[str, Any] = {}
    if "pil_nchw_vs_gpu_nchw" in audits_obj and "pil_nchw_vs_gpu_channels_last" in audits_obj:
        flip_set_comparisons["A_vs_B__against__A_vs_C"] = compare_flip_sets(
            audits_obj["pil_nchw_vs_gpu_nchw"],
            audits_obj["pil_nchw_vs_gpu_channels_last"],
        )
    if "pil_nchw_vs_pil_channels_last" in audits_obj and "gpu_nchw_vs_gpu_channels_last" in audits_obj:
        flip_set_comparisons["memory_format_effect_pil_vs_gpu"] = compare_flip_sets(
            audits_obj["pil_nchw_vs_pil_channels_last"],
            audits_obj["gpu_nchw_vs_gpu_channels_last"],
        )

    # Step 4b: Measure isolated single-model peak memory per cell (avoiding 4-model co-residency inflation)
    cell_meta = [(c[0], c[1], c[2]) for c in cell_specs]
    del cell_specs
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    isolated_peak_mem: dict[str, tuple[float, float]] = {}
    for cell_name, pre_mode, mem_fmt in cell_meta:
        single_loaded = load_model(cfg.model, pretrained=pretrained, device=device)
        single_eng = RegionBatchEngine(
            loaded_model=single_loaded,
            device=device,
            precision=precision,
            max_batch_size=cfg.max_batch_size,
            preprocessing_mode=pre_mode,
            channels_last=(mem_fmt == "channels_last"),
            pin_memory=(pre_mode == "gpu_tensor" and device.type == "cuda"),
        )
        reset_peak_memory(device)
        probe_res = single_eng.run(workload, strategy="cross_image")
        isolated_peak_mem[cell_name] = (probe_res.peak_memory_mb, probe_res.peak_reserved_mb)
        del single_eng, single_loaded, probe_res
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Step 5: Summarize multi-trial benchmark results + paired bootstrap CIs
    base_name = "pil_nchw"
    base_totals = [t["total_ms"] for t in trial_records[base_name]]
    base_rps = [t["regions_per_sec"] for t in trial_records[base_name]]
    base_mem = float(isolated_peak_mem[base_name][0])

    multitrial_summaries: list[dict[str, Any]] = []
    flat_records: list[dict[str, Any]] = []

    for cell_name, pre_mode, mem_fmt in cell_meta:
        trials = trial_records[cell_name]
        tot_s = summarize_samples([t["total_ms"] for t in trials], seed=seed)
        pre_s = summarize_samples([t["preprocess_ms"] for t in trials], seed=seed)
        inf_s = summarize_samples([t["inference_ms"] for t in trials], seed=seed)
        ovh_s = summarize_samples([t["remaining_overhead_ms"] for t in trials], seed=seed)
        rps_s = summarize_samples([t["regions_per_sec"] for t in trials], seed=seed)
        peak_mem, peak_res = isolated_peak_mem[cell_name]
        coresident_peak_mem = float(np.max([t["peak_memory_mb"] for t in trials]))

        paired_vs_base_lat = (
            paired_difference_ci(base_totals, [t["total_ms"] for t in trials], seed=seed)
            if cell_name != base_name
            else None
        )
        paired_vs_base_rps = (
            paired_difference_ci(base_rps, [t["regions_per_sec"] for t in trials], seed=seed)
            if cell_name != base_name
            else None
        )
        paired_vs_gpu_nchw = (
            paired_difference_ci(
                [t["total_ms"] for t in trial_records["gpu_nchw"]],
                [t["total_ms"] for t in trials],
                seed=seed,
            )
            if cell_name == "gpu_channels_last" and "gpu_nchw" in trial_records
            else None
        )

        # Agreement vs baseline A (pil_nchw)
        if cell_name == base_name:
            agree_base = 1.0
            flips_base = 0
            mae_base = 0.0
            kl_base = 0.0
        else:
            aud = audits_obj[f"{base_name}_vs_{cell_name}"]
            agree_base = aud.top1_agreement
            flips_base = aud.top1_flip_count
            mae_base = aud.mean_abs_logit_diff
            kl_base = aud.kl_divergence_mean

        summary_row = {
            "variant": cell_name,
            "preprocessing": pre_mode,
            "memory_format": mem_fmt,
            "num_trials": len(trials),
            "total_ms_mean": tot_s.mean,
            "total_ms_median": tot_s.median,
            "total_ms_std": tot_s.std,
            "total_ms_p95": tot_s.p95,
            "total_ms_ci95_low": tot_s.ci95_low,
            "total_ms_ci95_high": tot_s.ci95_high,
            "preprocess_ms_mean": pre_s.mean,
            "inference_ms_mean": inf_s.mean,
            "remaining_overhead_ms_mean": ovh_s.mean,
            "preprocess_share_pct": (pre_s.mean / tot_s.mean * 100.0) if tot_s.mean > 0 else 0.0,
            "regions_per_sec_mean": rps_s.mean,
            "regions_per_sec_ci95_low": rps_s.ci95_low,
            "regions_per_sec_ci95_high": rps_s.ci95_high,
            "speedup_vs_baseline": (
                float(np.mean(base_totals)) / tot_s.mean if tot_s.mean > 0 else 1.0
            ),
            "peak_memory_mb": peak_mem,
            "peak_reserved_mb": peak_res,
            "peak_memory_coresident_mb": coresident_peak_mem,
            "memory_delta_mb_vs_baseline": peak_mem - base_mem,
            "paired_latency_diff_ms_vs_baseline": paired_vs_base_lat,
            "paired_throughput_diff_rps_vs_baseline": paired_vs_base_rps,
            "paired_latency_diff_ms_vs_gpu_nchw": paired_vs_gpu_nchw,
            "top1_agreement_vs_baseline": agree_base,
            "top1_flips_vs_baseline": flips_base,
            "logit_mae_vs_baseline": mae_base,
            "kl_div_vs_baseline": kl_base,
            "raw_trial_total_ms": [t["total_ms"] for t in trials],
            "raw_trial_preprocess_ms": [t["preprocess_ms"] for t in trials],
            "raw_trial_inference_ms": [t["inference_ms"] for t in trials],
            "raw_trial_overhead_ms": [t["remaining_overhead_ms"] for t in trials],
        }
        multitrial_summaries.append(summary_row)
        flat_records.append(
            {k: v for k, v in summary_row.items() if not k.startswith("raw_") and not isinstance(v, dict)}
        )

    # Construct evidence-backed attribution statement from actual pairwise measurements
    base_mt = multitrial_summaries[0]
    base_snap = single_run_profiler_snapshots[base_name]
    b_vs_c = audits_obj.get("gpu_nchw_vs_gpu_channels_last")
    a_vs_a2 = audits_obj.get("pil_nchw_vs_pil_channels_last")
    a_vs_b = audits_obj.get("pil_nchw_vs_gpu_nchw")

    attribution_lines = [
        f"Multi-trial benchmark ({cfg.num_trials} interleaved trials, no profiler overhead): "
        f"baseline pil_nchw averaged {base_mt['total_ms_mean']:.2f} ms "
        f"(preprocess {base_mt['preprocess_ms_mean']:.2f} ms [{base_mt['preprocess_share_pct']:.1f}%], "
        f"forward {base_mt['inference_ms_mean']:.2f} ms, remaining overhead {base_mt['remaining_overhead_ms_mean']:.2f} ms). "
        f"Separate single-run torch.profiler snapshot recorded {base_snap['total_ms']:.2f} ms "
        f"(preprocess {base_snap['preprocess_share_pct']:.1f}%).",
    ]
    if a_vs_b is not None:
        attribution_lines.append(
            f"Preprocessing effect (pil_nchw vs gpu_nchw): {a_vs_b.top1_flip_count}/{a_vs_b.num_evaluated_regions} "
            f"Top-1 flips (agreement={a_vs_b.top1_agreement * 100:.2f}%, logit_mae={a_vs_b.mean_abs_logit_diff:.5f}, "
            f"kl={a_vs_b.kl_divergence_mean:.6f})."
        )
    if b_vs_c is not None:
        attribution_lines.append(
            f"Direct channels_last effect under GPU preprocess (gpu_nchw vs gpu_channels_last): "
            f"{b_vs_c.top1_flip_count}/{b_vs_c.num_evaluated_regions} Top-1 flips "
            f"(agreement={b_vs_c.top1_agreement * 100:.2f}%, logit_mae={b_vs_c.mean_abs_logit_diff:.6f}, "
            f"max_abs={b_vs_c.max_abs_logit_diff:.6f}, kl={b_vs_c.kl_divergence_mean:.8f})."
        )
    if a_vs_a2 is not None:
        attribution_lines.append(
            f"Direct channels_last effect under PIL preprocess (pil_nchw vs pil_channels_last): "
            f"{a_vs_a2.top1_flip_count}/{a_vs_a2.num_evaluated_regions} Top-1 flips "
            f"(agreement={a_vs_a2.top1_agreement * 100:.2f}%, logit_mae={a_vs_a2.mean_abs_logit_diff:.6f}, "
            f"max_abs={a_vs_a2.max_abs_logit_diff:.6f})."
        )

    del loaded_base
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "experiment": "exp_e_profiling",
        "model": cfg.model,
        "model_meta": model_meta,
        "dataset": dataset_used,
        "dataset_fingerprint": dataset_fp,
        "device": str(device),
        "precision": precision,
        "tf32_state": tf32_state,
        "workload": {
            "num_images": cfg.num_images,
            "regions_per_image": cfg.regions_per_image,
            "total_regions": len(valid_regions),
            "max_batch_size": cfg.max_batch_size,
        },
        "bottleneck_diagnosis": " ".join(attribution_lines),
        "input_tensor_diagnostics": input_diagnostics,
        "single_run_profiler_snapshots": single_run_profiler_snapshots,
        "multitrial_benchmark_ablation": multitrial_summaries,
        # Keep alias for backwards compatibility with older report scripts
        "ab_comparison": multitrial_summaries,
        "pairwise_parity": pairwise_parity,
        "flip_set_comparisons": flip_set_comparisons,
        "records": flat_records,
    }
