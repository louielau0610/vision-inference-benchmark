"""Experiment G: GPU Telemetry, FP32 Baseline Stability, Timing Audit, Profiling, and Adaptive Re-evaluation."""

from __future__ import annotations

import argparse
import copy
import datetime
import gc
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from scipy import stats as scipy_stats

from vision_bench.adaptive.calibration import stratified_calibration_eval_split
from vision_bench.adaptive.engine import AdaptivePrecisionEngine
from vision_bench.benchmarks.exp_f_adaptive import _select_stratified_timing_subset
from vision_bench.config import BaselineStabilityConfig
from vision_bench.datasets.imagenette import (
    ImagenetteDataset,
    ensure_imagenette,
    verify_imagenette_mapping,
)
from vision_bench.datasets.synthetic import generate_synthetic_batch
from vision_bench.logging_utils import get_logger
from vision_bench.metrics.stability import (
    RegressionThresholds,
    aggregate_multisession_parity,
    analyze_execution_order_effect,
    block_bootstrap_paired_diff,
    block_bootstrap_paired_ratio_ci,
    evaluate_performance_stability,
    fit_exploratory_latency_regression,
    flag_outliers_and_sensitivity,
    summarize_stability_series,
    validate_adaptive_reeval_sessions,
)
from vision_bench.metrics.timing import (
    configure_tf32,
    cuda_sync,
    get_peak_memory_mb,
    reset_peak_memory,
    resolve_device,
    set_deterministic_seed,
)
from vision_bench.models.registry import LoadedModel, describe_model_metadata, load_model
from vision_bench.provenance import (
    ARRAY_FINGERPRINT_FORMAT_V2,
    fingerprint_ndarray,
    fingerprint_strings,
)
from vision_bench.telemetry import (
    TelemetryCollector,
    audit_telemetry_completeness,
    create_telemetry_backend,
    measure_telemetry_overhead,
)

logger = get_logger("benchmarks.exp_g")

CORE_FP32_CONDITIONS: list[str] = [
    "G0_standalone_fp32",
    "G1_amp_fp16_context",
    "G1_amp_bf16_context",
    "G2_cast_fp16_context",
    "G2_cast_bf16_context",
    "G3_residency_cast_copy",
    "G3_residency_inert_tensor",
]

HISTORICAL_VIT_CAL_FP = "b277fe3e6eb387b5"
HISTORICAL_VIT_EVAL_FP = "960833a24c33db1a"


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _model_param_bytes(model: nn.Module, dtype: torch.dtype = torch.float16) -> int:
    """Compute exact byte size of parameters + buffers when a module is cast to `dtype`."""
    elem_bytes = torch.tensor([], dtype=dtype).element_size()
    param_bytes = sum(p.numel() * elem_bytes for p in model.parameters())
    buf_bytes = sum(
        b.numel() * (elem_bytes if b.is_floating_point() else b.element_size())
        for b in model.buffers()
    )
    return int(param_bytes + buf_bytes)


def _snapshot_vram(device: torch.device, collector: TelemetryCollector | None = None) -> dict[str, Any]:
    """Capture PyTorch allocated/reserved/peak memory alongside NVML device-used/free memory."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        t_alloc = torch.cuda.memory_allocated(device) / (1024**2)
        t_res = torch.cuda.memory_reserved(device) / (1024**2)
        t_palloc = torch.cuda.max_memory_allocated(device) / (1024**2)
        t_pres = torch.cuda.max_memory_reserved(device) / (1024**2)
    else:
        t_alloc = t_res = t_palloc = t_pres = 0.0

    nvml_used: float | None = None
    nvml_free: float | None = None
    nvml_total: float | None = None
    if collector is not None:
        try:
            samp = collector.backend.poll()
            nvml_used = samp.vram_used_mb
            nvml_free = samp.vram_free_mb
            nvml_total = samp.vram_total_mb
        except Exception:
            pass

    return {
        "torch_allocated_mb": round(float(t_alloc), 4),
        "torch_reserved_mb": round(float(t_res), 4),
        "torch_peak_allocated_mb": round(float(t_palloc), 4),
        "torch_peak_reserved_mb": round(float(t_pres), 4),
        "nvml_device_used_mb": round(float(nvml_used), 4) if nvml_used is not None else None,
        "nvml_device_free_mb": round(float(nvml_free), 4) if nvml_free is not None else None,
        "nvml_device_total_mb": round(float(nvml_total), 4) if nvml_total is not None else None,
    }


def _verify_fp32_module_invariants(model: nn.Module) -> dict[str, Any]:
    """Confirm every parameter and floating buffer on the FP32 module is float32 and eval()."""
    non_fp32_params = [
        f"{n}:{p.dtype}" for n, p in model.named_parameters() if p.dtype != torch.float32
    ]
    non_fp32_float_bufs = [
        f"{n}:{b.dtype}"
        for n, b in model.named_buffers()
        if b.is_floating_point() and b.dtype != torch.float32
    ]
    return {
        "is_eval": not model.training,
        "all_params_fp32": len(non_fp32_params) == 0,
        "all_float_buffers_fp32": len(non_fp32_float_bufs) == 0,
        "non_fp32_params": non_fp32_params,
        "non_fp32_float_buffers": non_fp32_float_bufs,
    }


def _load_exp_f_timing_subset(
    loaded: LoadedModel,
    *,
    dataset: str,
    data_dir: Path,
    max_samples: int,
    calibration_fraction: float,
    timing_max_samples: int,
    seed: int,
) -> dict[str, Any]:
    """Reconstruct the EXACT Experiment F stratified split and 250-image timing subset.

    Memory-efficient: computes split fingerprints from filenames/labels and decodes ONLY
    the selected timing subset images (avoiding ~2.4 GiB host RAM allocation).
    """
    is_real = dataset.lower() == "imagenette"
    if is_real:
        root = ensure_imagenette(data_dir, download=True)
        verify_imagenette_mapping(loaded.categories)
        ds = ImagenetteDataset(
            root=root,
            transform=loaded.preprocess_pil,
            split="val",
            max_samples=max_samples,
            seed=seed,
        )
        sample_ids = [f"{s.wnid}/{s.path.name}" for s in ds.samples]
        labels_arr = np.array([s.imagenet1k_idx for s in ds.samples], dtype=np.int64)
        split = stratified_calibration_eval_split(
            labels=labels_arr,
            sample_ids=sample_ids,
            calibration_fraction=calibration_fraction,
            seed=seed,
        )
        timing_indices = _select_stratified_timing_subset(
            split.eval_indices, labels_arr, timing_max_samples, seed=seed
        )
        tensors: list[torch.Tensor] = []
        timing_ids: list[str] = []
        timing_labels: list[int] = []
        for idx in timing_indices:
            rec = ds.samples[idx]
            with Image.open(rec.path) as img:
                rgb = img.convert("RGB")
                tensors.append(loaded.preprocess_pil(rgb))
            timing_ids.append(sample_ids[idx])
            timing_labels.append(int(labels_arr[idx]))
        x_cpu = torch.stack(tensors, dim=0).contiguous()
        y_arr = np.asarray(timing_labels, dtype=np.int64)
    else:
        n_syn = max(24, max_samples)
        full_x = generate_synthetic_batch(
            n_syn, 3, loaded.spec.input_size, loaded.spec.input_size, seed=seed
        )
        sample_ids = [f"syn_{i:05d}" for i in range(n_syn)]
        labels_arr = np.array([i % 10 for i in range(n_syn)], dtype=np.int64)
        split = stratified_calibration_eval_split(
            labels=labels_arr,
            sample_ids=sample_ids,
            calibration_fraction=calibration_fraction,
            seed=seed,
        )
        timing_indices = _select_stratified_timing_subset(
            split.eval_indices, labels_arr, timing_max_samples, seed=seed
        )
        x_cpu = full_x[timing_indices].contiguous()
        timing_ids = [sample_ids[i] for i in timing_indices]
        y_arr = labels_arr[np.asarray(timing_indices, dtype=np.int64)]

    timing_fp = fingerprint_strings(timing_ids)
    return {
        "is_real_dataset": is_real,
        "dataset": dataset,
        "cal_fingerprint": split.cal_fingerprint,
        "eval_fingerprint": split.eval_fingerprint,
        "matches_historical_cal_fp": split.cal_fingerprint == HISTORICAL_VIT_CAL_FP,
        "matches_historical_eval_fp": split.eval_fingerprint == HISTORICAL_VIT_EVAL_FP,
        "num_cal": len(split.cal_indices),
        "num_eval": len(split.eval_indices),
        "timing_subset_fingerprint": timing_fp,
        "timing_subset_count": len(timing_ids),
        "timing_subset_sample_ids": timing_ids,
        "timing_tensors_cpu": x_cpu,
        "timing_labels": y_arr,
    }


def _partition_batches(x_cpu: torch.Tensor, batch_size: int, device: torch.device | None) -> list[torch.Tensor]:
    batches: list[torch.Tensor] = []
    for start in range(0, x_cpu.shape[0], batch_size):
        chunk = x_cpu[start : start + batch_size].contiguous()
        batches.append(chunk.to(device) if device is not None else chunk)
    if device is not None:
        cuda_sync(device)
    return batches


@torch.inference_mode()
def run_pass_three_timings(
    step_fn: Callable[[torch.Tensor], torch.Tensor],
    batches: list[torch.Tensor],
    device: torch.device,
    *,
    timing_mode: str = "T2_whole_pass_cuda_event",
    transfer_from_cpu: bool = False,
    clear_cache_before: bool = False,
    collect_logits: bool = False,
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Execute one full dataset pass under T1 (per-batch sync), T2 (whole-pass CUDA Event), or T3 (sync wall-clock).

    In T2 mode on CUDA, records non-blocking per-batch CUDA events with ONE sync at pass end so
    both exact whole-pass GPU time (T2), synchronized wall-clock (T3), and individual per-batch
    GPU times (including tail batch) are captured without introducing per-batch pipeline stalls!
    """
    if not batches:
        raise ValueError("batches cannot be empty")

    if clear_cache_before:
        reset_peak_memory(device)
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    total_samples = sum(int(b.shape[0]) for b in batches)
    batch_sizes = [int(b.shape[0]) for b in batches]
    logits_parts: list[np.ndarray] = []

    cuda_sync(device)
    start_mono = time.perf_counter()
    start_utc = _utc_now_iso()

    t1_per_batch_ms: list[float] | None = None
    t2_whole_pass_ms: float | None = None
    t2_per_batch_ms: list[float] | None = None
    t3_wall_ms: float = 0.0

    if timing_mode == "T1_per_batch_cuda_event":
        per_b: list[float] = []
        t_wall0 = time.perf_counter()
        for b in batches:
            if device.type == "cuda":
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                inp = b.to(device, non_blocking=False) if transfer_from_cpu else b
                out = step_fn(inp)
                e1.record()
                torch.cuda.synchronize(device)
                per_b.append(float(e0.elapsed_time(e1)))
            else:
                tb0 = time.perf_counter()
                out = step_fn(b)
                per_b.append((time.perf_counter() - tb0) * 1000.0)
            if collect_logits:
                logits_parts.append(out.detach().to(device="cpu", dtype=torch.float32).numpy())
        cuda_sync(device)
        t3_wall_ms = (time.perf_counter() - t_wall0) * 1000.0
        t1_per_batch_ms = per_b
        primary_ms = float(np.sum(per_b))
    elif timing_mode in {"T2_whole_pass_cuda_event", "T3_sync_wall_clock"}:
        if device.type == "cuda":
            boundary_events = [torch.cuda.Event(enable_timing=True) for _ in range(len(batches) + 1)]
            t_wall0 = time.perf_counter()
            boundary_events[0].record()
            gpu_outs: list[torch.Tensor] = []
            for idx, b in enumerate(batches):
                inp = b.to(device, non_blocking=False) if transfer_from_cpu else b
                out = step_fn(inp)
                boundary_events[idx + 1].record()
                if collect_logits:
                    gpu_outs.append(out)
            torch.cuda.synchronize(device)
            t3_wall_ms = (time.perf_counter() - t_wall0) * 1000.0
            t2_whole_pass_ms = float(boundary_events[0].elapsed_time(boundary_events[-1]))
            t2_per_batch_ms = [
                float(boundary_events[i].elapsed_time(boundary_events[i + 1]))
                for i in range(len(batches))
            ]
            if collect_logits:
                for out in gpu_outs:
                    logits_parts.append(out.detach().to(device="cpu", dtype=torch.float32).numpy())
            primary_ms = t2_whole_pass_ms if timing_mode == "T2_whole_pass_cuda_event" else t3_wall_ms
        else:
            per_b_cpu: list[float] = []
            t_wall0 = time.perf_counter()
            for b in batches:
                tb0 = time.perf_counter()
                out = step_fn(b)
                per_b_cpu.append((time.perf_counter() - tb0) * 1000.0)
                if collect_logits:
                    logits_parts.append(out.detach().to(device="cpu", dtype=torch.float32).numpy())
            t3_wall_ms = (time.perf_counter() - t_wall0) * 1000.0
            t2_per_batch_ms = per_b_cpu
            t2_whole_pass_ms = t3_wall_ms
            primary_ms = t3_wall_ms
    else:
        raise ValueError(f"Unknown timing_mode '{timing_mode}'")

    end_mono = time.perf_counter()
    end_utc = _utc_now_iso()
    peak_alloc_mb, peak_res_mb = get_peak_memory_mb(device)

    per_batch_list = t1_per_batch_ms if t1_per_batch_ms is not None else (t2_per_batch_ms or [])
    tail_batch_ms = float(per_batch_list[-1]) if per_batch_list else None
    host_overhead_ms = (
        float(t3_wall_ms - t2_whole_pass_ms) if t2_whole_pass_ms is not None else None
    )

    rec: dict[str, Any] = {
        "timing_mode": timing_mode,
        "transfer_from_cpu": transfer_from_cpu,
        "clear_cache_before": clear_cache_before,
        "start_mono": start_mono,
        "end_mono": end_mono,
        "start_utc": start_utc,
        "end_utc": end_utc,
        "num_samples": total_samples,
        "num_batches": len(batches),
        "batch_sizes": batch_sizes,
        "last_batch_size": batch_sizes[-1],
        "latency_ms": primary_ms,
        "t1_sum_per_batch_ms": float(np.sum(t1_per_batch_ms)) if t1_per_batch_ms is not None else None,
        "t2_whole_pass_cuda_event_ms": t2_whole_pass_ms,
        "t3_sync_wall_clock_ms": t3_wall_ms,
        "host_overhead_t3_minus_t2_ms": host_overhead_ms,
        "per_batch_ms": per_batch_list,
        "tail_batch_ms": tail_batch_ms,
        "throughput_ips": (total_samples / (primary_ms / 1000.0)) if primary_ms > 0 else 0.0,
        "peak_memory_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
    }
    logits = np.concatenate(logits_parts, axis=0) if collect_logits else None
    return rec, logits


class _FP32ConditionHandle:
    """Encapsulates one controlled FP32 reference condition (G0–G3) with clean cleanup."""

    def __init__(self, condition_name: str, loaded: LoadedModel, device: torch.device) -> None:
        self.condition_name = condition_name
        self.device = device
        self.engine: AdaptivePrecisionEngine | None = None
        self.model: nn.Module | None = None
        self.extra_resident: Any = None
        self.model_copy_overhead_mb: float = 0.0

        configure_tf32(False)
        mem0 = torch.cuda.memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0

        if condition_name == "G0_standalone_fp32":
            self.model = copy.deepcopy(loaded.model).eval().to(device=device, dtype=torch.float32)
            for p in self.model.parameters():
                p.requires_grad_(False)
            self._step_fn: Callable[[torch.Tensor], torch.Tensor] = lambda x: self.model(x)  # type: ignore[misc]
            self.fp32_module: nn.Module = self.model
        elif condition_name in {
            "G1_amp_fp16_context",
            "G1_amp_bf16_context",
            "G2_cast_fp16_context",
            "G2_cast_bf16_context",
        }:
            lp_map = {
                "G1_amp_fp16_context": "fp16_amp",
                "G1_amp_bf16_context": "bf16_amp",
                "G2_cast_fp16_context": "fp16_cast",
                "G2_cast_bf16_context": "bf16_cast",
            }
            self.engine = AdaptivePrecisionEngine(
                loaded_model=loaded,
                device=device,
                low_precision=lp_map[condition_name],
                signal="margin",
                threshold=0.02,
                policy_mode="fp32_only",
            )
            self._step_fn = lambda x: self.engine.infer_batch(x, measure_breakdown=False).logits  # type: ignore[union-attr]
            self.fp32_module = self.engine.fp32_model
            self.model_copy_overhead_mb = self.engine.model_copy_overhead_mb
        elif condition_name == "G3_residency_cast_copy":
            self.model = copy.deepcopy(loaded.model).eval().to(device=device, dtype=torch.float32)
            for p in self.model.parameters():
                p.requires_grad_(False)
            mem_fp32 = torch.cuda.memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
            cast_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
            self.extra_resident = copy.deepcopy(loaded.model).eval().to(device=device, dtype=cast_dtype)
            for p in self.extra_resident.parameters():
                p.requires_grad_(False)
            mem_after = torch.cuda.memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
            self.model_copy_overhead_mb = max(0.0, mem_after - mem_fp32)
            self._step_fn = lambda x: self.model(x)  # type: ignore[misc]
            self.fp32_module = self.model
        elif condition_name == "G3_residency_inert_tensor":
            self.model = copy.deepcopy(loaded.model).eval().to(device=device, dtype=torch.float32)
            for p in self.model.parameters():
                p.requires_grad_(False)
            mem_fp32 = torch.cuda.memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
            nbytes = _model_param_bytes(self.model, dtype=torch.float16)
            self.extra_resident = torch.empty(nbytes, dtype=torch.uint8, device=device)
            mem_after = torch.cuda.memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
            self.model_copy_overhead_mb = max(0.0, mem_after - mem_fp32)
            self._step_fn = lambda x: self.model(x)  # type: ignore[misc]
            self.fp32_module = self.model
        else:
            raise ValueError(f"Unknown FP32 condition '{condition_name}'")

        mem1 = torch.cuda.memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
        self.total_resident_mb = max(0.0, mem1 - mem0)
        self.invariants = _verify_fp32_module_invariants(self.fp32_module)

    def step(self, x: torch.Tensor) -> torch.Tensor:
        return self._step_fn(x)

    def cleanup(self) -> None:
        if self.engine is not None:
            self.engine.cleanup()
            self.engine = None
        self.model = None
        self.extra_resident = None
        self.fp32_module = None  # type: ignore[assignment]
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def _attach_telemetry(
    rec: dict[str, Any],
    collector: TelemetryCollector | None,
) -> dict[str, Any]:
    if collector is None:
        rec["telemetry"] = None
        return rec
    win = collector.slice_window(rec["start_mono"], rec["end_mono"])
    rec["telemetry"] = win.to_dict()
    return rec


def _finalize_telemetry(
    trials: list[dict[str, Any]],
    collector: TelemetryCollector | None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Stop collector first, then recompute trial windows only when stop completed cleanly."""
    if collector is None:
        for tr in trials:
            tr.setdefault("telemetry", None)
        return None, []
    summary_obj = collector.stop()
    summary = summary_obj.to_dict()
    if summary_obj.stop_timed_out or not collector.can_finalize:
        logger.warning(
            "Skipping trial telemetry finalization because collector stop did not complete cleanly (%s).",
            summary_obj.stop_status,
        )
        for tr in trials:
            tel = tr.get("telemetry")
            if isinstance(tel, dict):
                tel["coverage_ok"] = False
                tel["coverage_quality"] = "incomplete_stop_timeout"
    else:
        collector.finalize_trial_windows(trials)
    samples = [s.to_dict() for s in collector.samples]
    return summary, samples


def _make_collector(cfg: BaselineStabilityConfig, device: torch.device) -> TelemetryCollector | None:
    if not cfg.telemetry_enabled:
        return None
    backend_name = cfg.telemetry_backend
    if device.type != "cuda" and backend_name == "auto":
        return None
    try:
        backend = create_telemetry_backend(
            backend_name,
            device_index=device.index or 0,
            include_torch_cuda=(device.type == "cuda"),
        )
        return TelemetryCollector(backend=backend, interval_ms=cfg.telemetry_interval_ms)
    except Exception as exc:
        logger.warning("Telemetry backend '%s' unavailable: %s", backend_name, exc)
        return None


def _balanced_block_schedule(
    conditions: list[str],
    num_trials: int,
    seed: int,
) -> list[list[str]]:
    """Build a position-balanced randomized block schedule across trials.

    Uses cyclic Latin-square rotation combined with seeded block shuffling so every
    condition appears evenly across early, middle, and late positions.
    """
    rng = random.Random(seed)
    k = len(conditions)
    base_perm = list(conditions)
    rng.shuffle(base_perm)
    schedule: list[list[str]] = []
    for t in range(num_trials):
        shift = t % k
        rotated = base_perm[shift:] + base_perm[:shift]
        # Every full k-trial cycle reshuffles the base order so no fixed adjacency repeats forever
        if t > 0 and shift == 0:
            rng.shuffle(base_perm)
            rotated = list(base_perm)
        schedule.append(rotated)
    return schedule


def _run_core_session_inprocess(
    *,
    model_name: str,
    batch_size: int,
    conditions: list[str],
    num_trials: int,
    warmup_passes: int,
    session_id: str,
    session_seed: int,
    cfg: BaselineStabilityConfig,
    device: torch.device,
    data_dir: Path,
    pretrained: bool,
    timing_mode: str = "T2_whole_pass_cuda_event",
    clear_cache_before: bool = False,
) -> dict[str, Any]:
    """Run one randomized balanced-block session for core FP32 conditions with live telemetry."""
    set_deterministic_seed(session_seed)
    tf32_state = configure_tf32(False)

    loaded = load_model(model_name, pretrained=pretrained, device="cpu")
    model_meta = describe_model_metadata(loaded)
    subset = _load_exp_f_timing_subset(
        loaded,
        dataset=cfg.dataset,
        data_dir=data_dir,
        max_samples=cfg.max_samples,
        calibration_fraction=cfg.calibration_fraction,
        timing_max_samples=cfg.timing_max_samples,
        seed=42,  # Always preserve exact Experiment F split & timing subset!
    )
    batches_dev = _partition_batches(subset["timing_tensors_cpu"], batch_size, device)

    # Filter conditions unsupported on CPU (e.g. fp16_amp/fp16_cast require CUDA)
    active_conditions: list[str] = []
    skipped_conditions: dict[str, str] = {}
    for cond in conditions:
        if device.type != "cuda" and ("fp16" in cond):
            skipped_conditions[cond] = "FP16 precision context requires CUDA device."
            continue
        active_conditions.append(cond)

    handles: dict[str, _FP32ConditionHandle] = {}
    parity_checks: dict[str, dict[str, Any]] = {}
    condition_configs: dict[str, dict[str, Any]] = {}
    warmup_traces: dict[str, list[float]] = {}
    ref_logits: np.ndarray | None = None

    collector = _make_collector(cfg, device)
    session_t0 = time.perf_counter()
    if collector is not None:
        collector.start()

    trials: list[dict[str, Any]] = []
    try:
        # Build all active handles up front and run explicit warmup + numerical parity checks OUTSIDE timed trials
        for cond in active_conditions:
            h = _FP32ConditionHandle(cond, loaded, device)
            handles[cond] = h
            condition_configs[cond] = {
                "model": model_name,
                "weights_version": loaded.weights_version,
                "batch_size": batch_size,
                "num_samples": int(subset["timing_subset_count"]),
                "last_batch_size": int(batches_dev[-1].shape[0]),
                "timing_subset_fingerprint": subset["timing_subset_fingerprint"],
                "tf32_matmul_allowed": tf32_state["tf32_matmul_allowed"],
                "tf32_cudnn_allowed": tf32_state["tf32_cudnn_allowed"],
                "invariants": h.invariants,
                "model_copy_overhead_mb": h.model_copy_overhead_mb,
                "total_resident_mb": h.total_resident_mb,
            }
            w_ms: list[float] = []
            for _ in range(max(1, warmup_passes)):
                w_rec, _ = run_pass_three_timings(h.step, batches_dev, device, timing_mode=timing_mode)
                w_ms.append(float(w_rec["latency_ms"]))
            warmup_traces[cond] = w_ms

            # Parity verification strictly outside timed trials
            _, lg = run_pass_three_timings(
                h.step, batches_dev, device, timing_mode=timing_mode, collect_logits=True
            )
            assert lg is not None
            if ref_logits is None:
                ref_logits = lg
            diff = np.abs(lg - ref_logits)
            parity_checks[cond] = {
                "max_abs_logit_diff": float(np.max(diff)),
                "mean_abs_logit_diff": float(np.mean(diff)),
                "top1_agreement": float(
                    np.mean(np.argmax(lg, axis=1) == np.argmax(ref_logits, axis=1))
                ),
                "exact_bitwise_equal": bool(np.array_equal(lg, ref_logits)),
            }

        schedule = _balanced_block_schedule(active_conditions, num_trials=num_trials, seed=session_seed)
        exec_pos = 0
        for trial_idx, block_order in enumerate(schedule):
            for cond in block_order:
                h = handles[cond]
                rec, _ = run_pass_three_timings(
                    h.step,
                    batches_dev,
                    device,
                    timing_mode=timing_mode,
                    clear_cache_before=clear_cache_before,
                    collect_logits=False,
                )
                _attach_telemetry(rec, collector)
                rec["session_id"] = session_id
                rec["pid"] = os.getpid()
                rec["model"] = model_name
                rec["batch_size"] = batch_size
                rec["condition"] = cond
                rec["trial_index"] = trial_idx
                rec["execution_position"] = exec_pos
                rec["elapsed_s"] = rec["start_mono"] - session_t0
                trials.append(rec)
                exec_pos += 1
    finally:
        telemetry_summary, telemetry_samples = _finalize_telemetry(trials, collector)
        for h in handles.values():
            h.cleanup()
        del batches_dev, loaded
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "session_id": session_id,
        "pid": os.getpid(),
        "model": model_name,
        "model_meta": model_meta,
        "batch_size": batch_size,
        "tf32_state": tf32_state,
        "dataset_info": {
            "dataset": subset["dataset"],
            "is_real_dataset": subset["is_real_dataset"],
            "cal_fingerprint": subset["cal_fingerprint"],
            "eval_fingerprint": subset["eval_fingerprint"],
            "matches_historical_cal_fp": subset["matches_historical_cal_fp"],
            "matches_historical_eval_fp": subset["matches_historical_eval_fp"],
            "timing_subset_fingerprint": subset["timing_subset_fingerprint"],
            "timing_subset_count": subset["timing_subset_count"],
        },
        "active_conditions": active_conditions,
        "skipped_conditions": skipped_conditions,
        "condition_configs": condition_configs,
        "parity_checks": parity_checks,
        "warmup_traces_ms": warmup_traces,
        "trials": trials,
        "telemetry_summary": telemetry_summary,
        "telemetry_completeness": audit_telemetry_completeness(
            telemetry_summary, [tr.get("telemetry") for tr in trials]
        ).to_dict(),
        "telemetry_samples": telemetry_samples,
    }


def _run_adaptive_reeval_session_inprocess(
    *,
    model_name: str,
    batch_size: int,
    low_precision: str,
    margin_threshold: float,
    num_trials: int,
    warmup_passes: int,
    session_id: str,
    session_seed: int,
    cfg: BaselineStabilityConfig,
    device: torch.device,
    data_dir: Path,
    pretrained: bool,
    fp32_logits_out_path: str | None = None,
) -> dict[str, Any]:
    """Section 10: Controlled randomized-block re-evaluation of FP32 vs Static BF16 AMP vs Adaptive BF16 AMP."""
    set_deterministic_seed(session_seed)
    tf32_state = configure_tf32(False)

    loaded = load_model(model_name, pretrained=pretrained, device="cpu")
    model_meta = describe_model_metadata(loaded)
    weights_version = loaded.weights_version
    subset = _load_exp_f_timing_subset(
        loaded,
        dataset=cfg.dataset,
        data_dir=data_dir,
        max_samples=cfg.max_samples,
        calibration_fraction=cfg.calibration_fraction,
        timing_max_samples=cfg.timing_max_samples,
        seed=42,
    )
    if (
        cfg.expected_timing_subset_fingerprint
        and subset["is_real_dataset"]
        and subset["timing_subset_fingerprint"] != cfg.expected_timing_subset_fingerprint
    ):
        raise RuntimeError(
            f"Timing subset fingerprint mismatch: observed {subset['timing_subset_fingerprint']!r}, "
            f"expected {cfg.expected_timing_subset_fingerprint!r}."
        )
    batches_dev = _partition_batches(subset["timing_tensors_cpu"], batch_size, device)
    last_batch_size = int(batches_dev[-1].shape[0]) if batches_dev else batch_size
    labels = subset["timing_labels"]

    engine = AdaptivePrecisionEngine(
        loaded_model=loaded,
        device=device,
        low_precision=low_precision,
        signal="margin",
        threshold=margin_threshold,
        policy_mode="adaptive",
    )
    fp32_module_invariants = _verify_fp32_module_invariants(engine.fp32_model)

    policies: list[tuple[str, str, float]] = [
        ("strict_fp32", "fp32_only", 0.0),
        (f"static_{low_precision}", "static_low", 0.0),
        (f"adaptive_{low_precision}_margin_{margin_threshold:g}", "adaptive", margin_threshold),
    ]
    policy_names = [p[0] for p in policies]
    policy_map = {p[0]: (p[1], p[2]) for p in policies}

    collector = _make_collector(cfg, device)
    session_t0 = time.perf_counter()
    if collector is not None:
        collector.start()

    trials: list[dict[str, Any]] = []
    logits_by_policy: dict[str, np.ndarray] = {}
    fallback_stats_by_policy: dict[str, dict[str, Any]] = {}

    try:
        # Warmup + accuracy/agreement capture outside timed trials
        for p_name, p_mode, p_tau in policies:
            engine.set_policy(p_mode, "margin", p_tau)
            for _ in range(max(1, warmup_passes)):
                _ = engine.run_batches_timed(batches_dev, measure_breakdown=False, return_logits=False)
            tm_check, lg = engine.run_batches_timed(
                batches_dev, measure_breakdown=False, return_logits=True
            )
            assert lg is not None
            logits_by_policy[p_name] = lg
            fallback_stats_by_policy[p_name] = {
                "fallback_rate": tm_check.fallback_rate,
                "fallback_samples": tm_check.total_fallback_samples,
                "total_samples": tm_check.total_samples,
                "zero_fallback_batches": tm_check.zero_fallback_batches,
                "partial_fallback_batches": tm_check.partial_fallback_batches,
                "full_fallback_batches": tm_check.full_fallback_batches,
                "model_copy_overhead_mb": engine.model_copy_overhead_mb,
            }

        schedule = _balanced_block_schedule(policy_names, num_trials=num_trials, seed=session_seed)
        exec_pos = 0
        for trial_idx, block_order in enumerate(schedule):
            for p_name in block_order:
                p_mode, p_tau = policy_map[p_name]
                engine.set_policy(p_mode, "margin", p_tau)

                def _step(x: torch.Tensor) -> torch.Tensor:
                    return engine.infer_batch(x, measure_breakdown=False).logits

                rec, _ = run_pass_three_timings(
                    _step,
                    batches_dev,
                    device,
                    timing_mode="T2_whole_pass_cuda_event",
                    clear_cache_before=False,
                    collect_logits=False,
                )
                _attach_telemetry(rec, collector)
                rec["session_id"] = session_id
                rec["pid"] = os.getpid()
                rec["model"] = model_name
                rec["batch_size"] = batch_size
                rec["policy"] = p_name
                rec["trial_index"] = trial_idx
                rec["execution_position"] = exec_pos
                rec["elapsed_s"] = rec["start_mono"] - session_t0
                trials.append(rec)
                exec_pos += 1
    finally:
        telemetry_summary, telemetry_samples = _finalize_telemetry(trials, collector)
        engine.cleanup()
        del batches_dev, loaded
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    fp32_logits = logits_by_policy["strict_fp32"]
    if fp32_logits_out_path is not None:
        np.save(fp32_logits_out_path, fp32_logits)
    fp32_logits_fingerprint = fingerprint_ndarray(fp32_logits)
    fp32_preds = np.argmax(fp32_logits, axis=1)
    reliability_250: dict[str, dict[str, Any]] = {}
    for p_name, lg in logits_by_policy.items():
        preds = np.argmax(lg, axis=1)
        flips = int(np.sum(preds != fp32_preds))
        gt_acc = float(np.mean(preds == labels)) if subset["is_real_dataset"] else None
        reliability_250[p_name] = {
            "num_samples_timing_subset": int(len(preds)),
            "residual_top1_flips_vs_fp32": flips,
            "residual_disagreement_rate_vs_fp32": flips / len(preds),
            "ground_truth_top1_acc_timing_subset": gt_acc,
            **fallback_stats_by_policy[p_name],
        }

    return {
        "session_id": session_id,
        "pid": os.getpid(),
        "model": model_name,
        "weights_version": weights_version,
        "model_meta": model_meta,
        "batch_size": batch_size,
        "num_samples": int(subset["timing_subset_count"]),
        "last_batch_size": last_batch_size,
        "low_precision": low_precision,
        "margin_threshold": margin_threshold,
        "expected_trials_per_session": int(num_trials),
        "tf32_state": tf32_state,
        "fp32_module_invariants": fp32_module_invariants,
        "fp32_logits_fingerprint": fp32_logits_fingerprint,
        "fp32_logits_fingerprint_format": ARRAY_FINGERPRINT_FORMAT_V2,
        "timing_subset_fingerprint": subset["timing_subset_fingerprint"],
        "dataset_info": {
            "dataset": subset["dataset"],
            "is_real_dataset": subset["is_real_dataset"],
            "cal_fingerprint": subset["cal_fingerprint"],
            "eval_fingerprint": subset["eval_fingerprint"],
            "matches_historical_cal_fp": subset["matches_historical_cal_fp"],
            "matches_historical_eval_fp": subset["matches_historical_eval_fp"],
            "timing_subset_fingerprint": subset["timing_subset_fingerprint"],
            "timing_subset_count": subset["timing_subset_count"],
        },
        "reliability_250": reliability_250,
        "trials": trials,
        "telemetry_summary": telemetry_summary,
        "telemetry_completeness": audit_telemetry_completeness(
            telemetry_summary, [tr.get("telemetry") for tr in trials]
        ).to_dict(),
        "telemetry_samples": telemetry_samples,
    }


def _invoke_isolated_worker(task_payload: dict[str, Any]) -> dict[str, Any]:
    """Execute a session or single-condition task in a brand-new OS Python subprocess."""
    with tempfile.TemporaryDirectory(prefix="vision_bench_expg_") as tmp_dir:
        req_p = Path(tmp_dir) / "worker_req.json"
        res_p = Path(tmp_dir) / "worker_res.json"
        req_p.write_text(json.dumps(task_payload), encoding="utf-8")
        cmd = [
            sys.executable,
            "-m",
            "vision_bench.benchmarks.exp_g_stability",
            "--worker-req",
            str(req_p),
            "--worker-out",
            str(res_p),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Isolated Experiment G worker failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return json.loads(res_p.read_text(encoding="utf-8"))


def _run_timing_methodology_study(
    *,
    loaded: LoadedModel,
    subset: dict[str, Any],
    batch_size: int,
    num_trials: int,
    warmup_passes: int,
    device: torch.device,
    cfg: BaselineStabilityConfig,
    seed: int,
) -> dict[str, Any]:
    """Stage D: Compare T1 (per-batch sync), T1+empty_cache, T2 (whole-pass CUDA Event), T3 (wall), and H2D E2E."""
    configure_tf32(False)
    batches_dev = _partition_batches(subset["timing_tensors_cpu"], batch_size, device)
    batches_cpu = _partition_batches(subset["timing_tensors_cpu"], batch_size, None)
    handle = _FP32ConditionHandle("G0_standalone_fp32", loaded, device)

    specs: list[tuple[str, str, bool, bool]] = [
        ("T1_per_batch_sync", "T1_per_batch_cuda_event", False, False),
        ("T1_per_batch_sync_empty_cache", "T1_per_batch_cuda_event", False, True),
        ("T2_whole_pass_cuda_event", "T2_whole_pass_cuda_event", False, False),
        ("T3_sync_wall_clock", "T3_sync_wall_clock", False, False),
        ("H2D_end_to_end_T2", "T2_whole_pass_cuda_event", True, False),
    ]
    spec_names = [s[0] for s in specs]
    spec_map = {s[0]: s[1:] for s in specs}

    collector = _make_collector(cfg, device)
    if collector is not None:
        collector.start()

    trials: list[dict[str, Any]] = []
    warmup_first_call_ms: list[float] = []
    try:
        # Capture first-call / warmup trajectory explicitly
        for _ in range(max(2, warmup_passes)):
            w_rec, _ = run_pass_three_timings(
                handle.step, batches_dev, device, timing_mode="T2_whole_pass_cuda_event"
            )
            warmup_first_call_ms.append(float(w_rec["latency_ms"]))

        schedule = _balanced_block_schedule(spec_names, num_trials=num_trials, seed=seed + 303)
        pos = 0
        t0 = time.perf_counter()
        for t_idx, block in enumerate(schedule):
            for name in block:
                t_mode, from_cpu, clr_cache = spec_map[name]
                b_in = batches_cpu if from_cpu else batches_dev
                rec, _ = run_pass_three_timings(
                    handle.step,
                    b_in,
                    device,
                    timing_mode=t_mode,
                    transfer_from_cpu=from_cpu,
                    clear_cache_before=clr_cache,
                    collect_logits=False,
                )
                _attach_telemetry(rec, collector)
                rec["method_label"] = name
                rec["trial_index"] = t_idx
                rec["execution_position"] = pos
                rec["elapsed_s"] = rec["start_mono"] - t0
                trials.append(rec)
                pos += 1
    finally:
        telem_sum, telem_samples = _finalize_telemetry(trials, collector)
        handle.cleanup()
        del batches_dev, batches_cpu
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    by_method: dict[str, list[dict[str, Any]]] = {n: [] for n in spec_names}
    for tr in trials:
        by_method[tr["method_label"]].append(tr)

    summaries: dict[str, Any] = {}
    for name in spec_names:
        ms_vals = [r["latency_ms"] for r in by_method[name]]
        tail_vals = [r["tail_batch_ms"] for r in by_method[name] if r.get("tail_batch_ms") is not None]
        pooled_b = [x for r in by_method[name] for x in r.get("per_batch_ms", [])]
        summaries[name] = {
            "pass_latency": summarize_stability_series(ms_vals, seed=seed).to_dict(),
            "per_batch_latency": summarize_stability_series(pooled_b, seed=seed).to_dict() if pooled_b else None,
            "tail_batch_latency_ms_mean": float(np.mean(tail_vals)) if tail_vals else None,
            "throughput_ips_mean": float(np.mean([r["throughput_ips"] for r in by_method[name]])),
            "peak_memory_mb_max": float(np.max([r["peak_memory_mb"] for r in by_method[name]])),
            "peak_reserved_mb_max": float(np.max([r["peak_reserved_mb"] for r in by_method[name]])),
        }

    t1_vals = [r["latency_ms"] for r in by_method["T1_per_batch_sync"]]
    t1_ec_vals = [r["latency_ms"] for r in by_method["T1_per_batch_sync_empty_cache"]]
    t2_vals = [r["latency_ms"] for r in by_method["T2_whole_pass_cuda_event"]]
    t3_vals = [r["latency_ms"] for r in by_method["T3_sync_wall_clock"]]
    h2d_vals = [r["latency_ms"] for r in by_method["H2D_end_to_end_T2"]]

    # Explicitly separate same-pass (T3 - T2 on identical passes) from cross-trial T3 vs T2 schedule comparison!
    same_pass_deltas = [
        float(r["host_overhead_t3_minus_t2_ms"])
        for r in [*by_method["T2_whole_pass_cuda_event"], *by_method["T3_sync_wall_clock"]]
        if r.get("host_overhead_t3_minus_t2_ms") is not None
    ]
    same_pass_summary = (
        summarize_stability_series(same_pass_deltas, seed=seed).to_dict() if same_pass_deltas else None
    )

    # Full-sample empty_cache comparison + explicit post-hoc sensitivity excluding MAD-flagged blocks
    ec_outlier = flag_outliers_and_sensitivity(t1_ec_vals, seed=seed)
    ec_flagged = set(ec_outlier["flagged_indices"])
    t1_kept = [v for i, v in enumerate(t1_vals) if i not in ec_flagged]
    t1_ec_kept = [v for i, v in enumerate(t1_ec_vals) if i not in ec_flagged]
    ec_post_hoc_sens = (
        {
            "analysis_type": "post_hoc_sensitivity_excluding_flagged_matched_blocks",
            "flagged_trial_indices": sorted(ec_flagged),
            "note": (
                "Primary estimate retains all raw matched blocks. Post-hoc sensitivity excludes "
                "matched blocks flagged by the pre-declared MAD outlier rule to separate baseline "
                "allocator-reset overhead from transient hardware-state excursions."
            ),
            "paired_comparison": block_bootstrap_paired_diff({"s0": (t1_kept, t1_ec_kept)}, seed=seed),
        }
        if ec_flagged and len(t1_kept) >= 2
        else None
    )

    return {
        "warmup_first_call_ms": warmup_first_call_ms,
        "method_summaries": summaries,
        "sync_overhead_t1_minus_t2": block_bootstrap_paired_diff({"s0": (t2_vals, t1_vals)}, seed=seed),
        "empty_cache_overhead_t1ec_minus_t1": block_bootstrap_paired_diff({"s0": (t1_vals, t1_ec_vals)}, seed=seed),
        "empty_cache_post_hoc_sensitivity": ec_post_hoc_sens,
        "same_pass_wall_minus_cuda_event_ms": same_pass_summary,
        "cross_trial_t3_minus_t2_comparison": block_bootstrap_paired_diff({"s0": (t2_vals, t3_vals)}, seed=seed),
        "host_overhead_t3_minus_t2": same_pass_summary,
        "h2d_transfer_overhead_minus_prestaged": block_bootstrap_paired_diff({"s0": (t2_vals, h2d_vals)}, seed=seed),
        "trials": trials,
        "telemetry_summary": telem_sum,
        "telemetry_completeness": audit_telemetry_completeness(
            telem_sum, [tr.get("telemetry") for tr in trials]
        ).to_dict(),
        "telemetry_samples": telem_samples,
    }


def _run_workload_history_study(
    *,
    loaded: LoadedModel,
    subset: dict[str, Any],
    batch_size: int,
    history_trials: int,
    device: torch.device,
    cfg: BaselineStabilityConfig,
    seed: int,
) -> dict[str, Any]:
    """G4: Workload history (pure FP32, AMP->FP32, Cast->FP32) + forward vs. reverse Exp F order."""
    configure_tf32(False)
    batches_dev = _partition_batches(subset["timing_tensors_cpu"], batch_size, device)
    collector = _make_collector(cfg, device)
    t0 = time.perf_counter()
    if collector is not None:
        collector.start()

    history_results: dict[str, Any] = {}
    all_trials: list[dict[str, Any]] = []

    try:
        # 1) Pure FP32 consecutive sequence
        h_pure = _FP32ConditionHandle("G0_standalone_fp32", loaded, device)
        run_pass_three_timings(h_pure.step, batches_dev, device)
        pure_ms: list[float] = []
        for t in range(history_trials):
            rec, _ = run_pass_three_timings(h_pure.step, batches_dev, device)
            _attach_telemetry(rec, collector)
            rec.update({"substudy": "G4_pure_fp32_seq", "trial_index": t, "elapsed_s": rec["start_mono"] - t0})
            all_trials.append(rec)
            pure_ms.append(rec["latency_ms"])
        h_pure.cleanup()
        history_results["G4_pure_fp32_seq"] = summarize_stability_series(pure_ms, seed=seed).to_dict()

        # 2) AMP static_low -> immediately FP32 on same AdaptivePrecisionEngine (tests autocast weight-cache)
        amp_prec = "fp16_amp" if device.type == "cuda" else "bf16_amp"
        eng_amp = AdaptivePrecisionEngine(loaded, device, low_precision=amp_prec, policy_mode="static_low")
        amp_then_fp32_ms: list[float] = []
        for t in range(history_trials):
            eng_amp.set_policy("static_low")
            _ = eng_amp.run_batches_timed(batches_dev, measure_breakdown=False)
            eng_amp.set_policy("fp32_only")
            rec, _ = run_pass_three_timings(
                lambda x: eng_amp.infer_batch(x, measure_breakdown=False).logits,
                batches_dev,
                device,
            )
            _attach_telemetry(rec, collector)
            rec.update({"substudy": "G4_amp_then_fp32", "trial_index": t, "elapsed_s": rec["start_mono"] - t0})
            all_trials.append(rec)
            amp_then_fp32_ms.append(rec["latency_ms"])
        eng_amp.cleanup()
        history_results["G4_amp_then_fp32"] = summarize_stability_series(amp_then_fp32_ms, seed=seed).to_dict()

        # 3) Cast static_low -> immediately FP32 on same AdaptivePrecisionEngine
        cast_prec = "fp16_cast" if device.type == "cuda" else "bf16_cast"
        eng_cast = AdaptivePrecisionEngine(loaded, device, low_precision=cast_prec, policy_mode="static_low")
        cast_then_fp32_ms: list[float] = []
        for t in range(history_trials):
            eng_cast.set_policy("static_low")
            _ = eng_cast.run_batches_timed(batches_dev, measure_breakdown=False)
            eng_cast.set_policy("fp32_only")
            rec, _ = run_pass_three_timings(
                lambda x: eng_cast.infer_batch(x, measure_breakdown=False).logits,
                batches_dev,
                device,
            )
            _attach_telemetry(rec, collector)
            rec.update({"substudy": "G4_cast_then_fp32", "trial_index": t, "elapsed_s": rec["start_mono"] - t0})
            all_trials.append(rec)
            cast_then_fp32_ms.append(rec["latency_ms"])
        eng_cast.cleanup()
        history_results["G4_cast_then_fp32"] = summarize_stability_series(cast_then_fp32_ms, seed=seed).to_dict()

        # 4) Faithful Experiment F interleaved reproduction: Forward order vs. Reverse order
        modes_fwd = ["fp16_amp", "bf16_amp", "fp16_cast", "bf16_cast"] if device.type == "cuda" else ["bf16_amp", "bf16_cast"]
        for direction, mode_list in (
            ("G4_exp_f_interleaved_forward", modes_fwd),
            ("G4_exp_f_interleaved_reverse", list(reversed(modes_fwd))),
        ):
            dir_summary: dict[str, Any] = {}
            rng_dir = random.Random(seed)
            for lp in mode_list:
                eng = AdaptivePrecisionEngine(loaded, device, low_precision=lp, signal="margin", threshold=0.02)
                pols = [
                    ("fp32_only", "fp32_only", 0.0),
                    ("static_low", "static_low", 0.0),
                    ("adaptive_margin_0.02", "adaptive", 0.02),
                ]
                for _, pm, pt in pols:
                    eng.set_policy(pm, "margin", pt)
                    _ = eng.run_batches_timed(batches_dev, measure_breakdown=False)
                fp32_runs: list[float] = []
                low_runs: list[float] = []
                for t in range(history_trials):
                    order = list(pols)
                    rng_dir.shuffle(order)
                    for pn, pm, pt in order:
                        eng.set_policy(pm, "margin", pt)
                        rec, _ = run_pass_three_timings(
                            lambda x, _e=eng: _e.infer_batch(x, measure_breakdown=False).logits,
                            batches_dev,
                            device,
                            timing_mode="T1_per_batch_cuda_event",
                            clear_cache_before=True,  # Exact Exp F legacy protocol!
                        )
                        _attach_telemetry(rec, collector)
                        rec.update(
                            {
                                "substudy": direction,
                                "low_precision": lp,
                                "policy": pn,
                                "trial_index": t,
                                "elapsed_s": rec["start_mono"] - t0,
                            }
                        )
                        all_trials.append(rec)
                        if pn == "fp32_only":
                            fp32_runs.append(rec["latency_ms"])
                        elif pn == "static_low":
                            low_runs.append(rec["latency_ms"])
                eng.cleanup()
                dir_summary[lp] = {
                    "fp32_only": summarize_stability_series(fp32_runs, seed=seed).to_dict(),
                    "static_low": summarize_stability_series(low_runs, seed=seed).to_dict(),
                }
            history_results[direction] = dir_summary
    finally:
        telem_sum, telem_samples = _finalize_telemetry(all_trials, collector)
        del batches_dev
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "summaries": history_results,
        "trials": all_trials,
        "telemetry_summary": telem_sum,
        "telemetry_completeness": audit_telemetry_completeness(
            telem_sum, [tr.get("telemetry") for tr in all_trials]
        ).to_dict(),
        "telemetry_samples": telem_samples,
    }


def _classify_op_category(op_name: str) -> str:
    low = op_name.lower()
    if any(tok in low for tok in ("attention", "sdpa", "flash", "efficient_attention", "multi_head")):
        return "attention_sdpa"
    if any(tok in low for tok in ("gemm", "mm", "bmm", "addmm", "linear", "matmul", "cutlass", "cublas")):
        return "gemm_matmul"
    if "layer_norm" in low or "layernorm" in low:
        return "layernorm"
    if "softmax" in low:
        return "softmax"
    if any(tok in low for tok in ("copy", "to_copy", "cast", "memcpy", "contiguous")):
        return "cast_copy"
    return "other"


def _run_operator_profiling_study(
    *,
    loaded: LoadedModel,
    subset: dict[str, Any],
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Stage E: Strictly separate torch.profiler operator & kernel summary on representative conditions."""
    configure_tf32(False)
    sample_batch = subset["timing_tensors_cpu"][:batch_size].contiguous().to(device)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    targets: list[tuple[str, str]] = [
        ("G0_standalone_fp32", "fp32_only"),
        ("G1_amp_bf16_context", "fp32_only"),
        ("G2_cast_bf16_context", "fp32_only"),
        ("static_bf16_amp", "static_low"),
    ]
    if device.type != "cuda":
        targets = [t for t in targets if "fp16" not in t[0]]

    profiles: dict[str, Any] = {}
    for label, pmode in targets:
        if label == "static_bf16_amp":
            eng = AdaptivePrecisionEngine(loaded, device, low_precision="bf16_amp", policy_mode="static_low")

            def _eng_step(x: torch.Tensor, _e: AdaptivePrecisionEngine = eng) -> torch.Tensor:
                return _e.infer_batch(x, measure_breakdown=False).logits

            step_fn: Callable[[torch.Tensor], torch.Tensor] = _eng_step
            cleanup_fn: Callable[[], None] = eng.cleanup
        else:
            h = _FP32ConditionHandle(label, loaded, device)
            step_fn = h.step
            cleanup_fn = h.cleanup

        try:
            with torch.inference_mode():
                for _ in range(2):
                    _ = step_fn(sample_batch)
                cuda_sync(device)

                with torch.profiler.profile(
                    activities=activities,
                    record_shapes=True,
                    profile_memory=True,
                ) as prof:
                    _ = step_fn(sample_batch)
                    cuda_sync(device)

            key_avgs = prof.key_averages(group_by_input_shape=False)
            ops_rows: list[dict[str, Any]] = []
            category_ms: dict[str, float] = {}
            category_calls: dict[str, int] = {}
            total_device_ms = 0.0
            total_cpu_ms = 0.0
            total_calls = 0

            for evt in key_avgs:
                dev_us = float(
                    getattr(evt, "self_device_time_total", getattr(evt, "self_cuda_time_total", 0.0))
                )
                cpu_us = float(getattr(evt, "self_cpu_time_total", 0.0))
                dev_ms = dev_us / 1000.0
                cpu_ms = cpu_us / 1000.0
                calls = int(evt.count)
                cat = _classify_op_category(evt.key)
                category_ms[cat] = category_ms.get(cat, 0.0) + (dev_ms if device.type == "cuda" else cpu_ms)
                category_calls[cat] = category_calls.get(cat, 0) + calls
                total_device_ms += dev_ms
                total_cpu_ms += cpu_ms
                total_calls += calls
                ops_rows.append(
                    {
                        "name": str(evt.key),
                        "category": cat,
                        "count": calls,
                        "self_cuda_time_ms": round(dev_ms, 4),
                        "self_cpu_time_ms": round(cpu_ms, 4),
                        "self_cuda_memory_mb": round(
                            float(getattr(evt, "self_device_memory_usage", getattr(evt, "self_cuda_memory_usage", 0.0)))
                            / (1024**2),
                            3,
                        ),
                    }
                )

            sort_key = "self_cuda_time_ms" if device.type == "cuda" else "self_cpu_time_ms"
            ops_rows.sort(key=lambda r: r[sort_key], reverse=True)
            top_ops = ops_rows[:15]
            sdpa_ops = [r["name"] for r in ops_rows if r["category"] == "attention_sdpa"]

            profiles[label] = {
                "policy_mode": pmode,
                "batch_shape": list(sample_batch.shape),
                "total_self_cuda_ms": round(total_device_ms, 3),
                "total_self_cpu_ms": round(total_cpu_ms, 3),
                "total_op_calls": total_calls,
                "category_time_ms": {k: round(v, 3) for k, v in sorted(category_ms.items())},
                "category_calls": dict(sorted(category_calls.items())),
                "attention_sdpa_ops": sorted(set(sdpa_ops)),
                "top_operators": top_ops,
            }
        finally:
            cleanup_fn()

    # Direct FP32 operator-path equivalence check across G0, G1, G2
    fp32_keys = [k for k in ("G0_standalone_fp32", "G1_amp_bf16_context", "G2_cast_bf16_context") if k in profiles]
    op_sets = {k: {r["name"] for r in profiles[k]["top_operators"][:10]} for k in fp32_keys}
    attn_sets = {k: set(profiles[k]["attention_sdpa_ops"]) for k in fp32_keys}
    fp32_identical_attention = len({frozenset(s) for s in attn_sets.values()}) <= 1
    fp32_top10_jaccard: dict[str, float] = {}
    if "G0_standalone_fp32" in op_sets:
        base_set = op_sets["G0_standalone_fp32"]
        for k in fp32_keys:
            if k == "G0_standalone_fp32":
                continue
            union = base_set | op_sets[k]
            fp32_top10_jaccard[f"G0_vs_{k}"] = (len(base_set & op_sets[k]) / len(union)) if union else 1.0

    return {
        "disclaimer": (
            "Profiler runs were executed separately from timed trials; profiler-instrumented "
            "timings are diagnostic only and are excluded from official speedup estimates."
        ),
        "device": str(device),
        "fp32_identical_attention_backend": fp32_identical_attention,
        "fp32_top10_operator_jaccard": fp32_top10_jaccard,
        "profiles": profiles,
    }


def _aggregate_multisession_core(
    sessions: list[dict[str, Any]],
    *,
    reference_condition: str = "G0_standalone_fp32",
    thresholds: RegressionThresholds,
    seed: int,
    is_gpu_run: bool,
) -> dict[str, Any]:
    """Aggregate Stage F statistics and Stage G regression checks across sessions."""
    all_trials = [tr for s in sessions for tr in s["trials"]]
    conditions = sorted({tr["condition"] for tr in all_trials})
    ref_cond = reference_condition if reference_condition in conditions else (conditions[0] if conditions else reference_condition)

    condition_summaries: dict[str, dict[str, Any]] = {}
    outlier_analyses: dict[str, dict[str, Any]] = {}
    for cond in conditions:
        vals = [float(tr["latency_ms"]) for tr in all_trials if tr["condition"] == cond]
        condition_summaries[cond] = summarize_stability_series(vals, seed=seed).to_dict()
        outlier_analyses[cond] = flag_outliers_and_sensitivity(vals, seed=seed)

    # Stratified within-session paired bootstrap vs reference_condition
    paired_comparisons: dict[str, dict[str, Any]] = {}
    for cond in conditions:
        if cond == ref_cond:
            continue
        sess_pairs: dict[str, tuple[list[float], list[float]]] = {}
        for s in sessions:
            sid = s["session_id"]
            r_map = {tr["trial_index"]: float(tr["latency_ms"]) for tr in s["trials"] if tr["condition"] == ref_cond}
            c_map = {tr["trial_index"]: float(tr["latency_ms"]) for tr in s["trials"] if tr["condition"] == cond}
            common = sorted(set(r_map.keys()) & set(c_map.keys()))
            if common:
                sess_pairs[sid] = ([r_map[i] for i in common], [c_map[i] for i in common])
        if sess_pairs:
            paired_comparisons[cond] = block_bootstrap_paired_diff(sess_pairs, seed=seed)

    # Order effect and exploratory multi-factor regression
    reg_rows: list[dict[str, Any]] = []
    clocks_all: list[float] = []
    covered_trials = 0
    has_any_telemetry = False
    for tr in all_trials:
        tel = tr.get("telemetry")
        if tel is not None:
            has_any_telemetry = True
            if tel.get("coverage_ok"):
                covered_trials += 1
            if tel.get("sm_clock_mhz_mean") is not None:
                clocks_all.append(float(tel["sm_clock_mhz_mean"]))
        reg_rows.append(
            {
                "condition": tr["condition"],
                "session_id": tr["session_id"],
                "latency_ms": tr["latency_ms"],
                "execution_position": tr["execution_position"],
                "elapsed_s": tr["elapsed_s"],
                "sm_clock_mhz": tel.get("sm_clock_mhz_mean") if tel else None,
                "temperature_c": tel.get("temperature_c_mean") if tel else None,
                "power_draw_w": tel.get("power_draw_w_mean") if tel else None,
            }
        )

    order_effect = analyze_execution_order_effect(reg_rows)
    exploratory_reg = fit_exploratory_latency_regression(reg_rows, reference_condition=ref_cond)
    coverage_ratio = (covered_trials / len(all_trials)) if (has_any_telemetry and all_trials) else None

    # Validate EVERY session's configs, declared condition coverage, trial pairing, and parity!
    session_condition_configs = {
        s["session_id"]: s.get("condition_configs", {}) for s in sessions
    }
    session_declared_conditions = {
        s["session_id"]: s.get("active_conditions", list(s.get("condition_configs", {}).keys()))
        for s in sessions
    }
    session_trials = {s["session_id"]: s.get("trials", []) for s in sessions}
    session_parity_checks = {s["session_id"]: s.get("parity_checks", {}) for s in sessions}

    merged_parity, _ = aggregate_multisession_parity(
        session_parity_checks,
        expected_conditions=conditions,
    )
    first_configs = session_condition_configs.get(sessions[0]["session_id"], {}) if sessions else {}

    regression_audit = evaluate_performance_stability(
        condition_summaries=condition_summaries,
        reference_condition=ref_cond,
        paired_comparisons=paired_comparisons,
        condition_configs=first_configs,
        parity_checks=merged_parity,
        telemetry_coverage_ratio=coverage_ratio,
        clock_observations_mhz=clocks_all if clocks_all else None,
        thresholds=thresholds,
        is_gpu_hardware_run=is_gpu_run,
        session_condition_configs=session_condition_configs,
        session_declared_conditions=session_declared_conditions,
        session_trials=session_trials,
        session_parity_checks=session_parity_checks,
    )

    return {
        "reference_condition": ref_cond,
        "num_sessions": len(sessions),
        "total_trials": len(all_trials),
        "condition_summaries": condition_summaries,
        "outlier_sensitivity": outlier_analyses,
        "paired_comparisons": paired_comparisons,
        "execution_order_effect": order_effect,
        "exploratory_regression": exploratory_reg,
        "parity_checks": merged_parity,
        "regression_audit": regression_audit,
    }


def _aggregate_adaptive_reevaluation(
    rm_sessions: list[dict[str, Any]],
    *,
    model_name: str,
    batch_size: int,
    low_precision: str,
    margin_threshold: float,
    expected_num_sessions: int | None = None,
    expected_trials_per_session: int | None = None,
    require_strict_fp32: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Validate cross-session comparability and aggregate controlled adaptive re-evaluation.

    Enforces strict FP32 protocol (`tf32_matmul_allowed == False` and `tf32_cudnn_allowed == False`),
    exact expected session count, and exact per-policy `range(expected_trials_per_session)` coverage
    while strictly separating configuration/pairing comparability (`comparability_valid`) from
    observed reliability consistency (`reliability_consistency`). When `comparability_valid`
    is False, pooled policy summaries, speedups, confidence intervals, and paired statistics
    are suppressed (`None`) and forbidden from being emitted as valid formal results.
    """
    comp_audit = validate_adaptive_reeval_sessions(
        rm_sessions,
        expected_model=model_name,
        expected_batch_size=batch_size,
        expected_low_precision=low_precision,
        expected_margin_threshold=margin_threshold,
        expected_num_sessions=expected_num_sessions,
        expected_trials_per_session=expected_trials_per_session,
        require_strict_fp32=require_strict_fp32,
    )
    comparability_valid = bool(comp_audit["comparability_valid"])
    rel_consistency = comp_audit["reliability_consistency"]

    per_sess_rel: dict[str, Any] = {}
    per_sess_fp: dict[str, Any] = {}
    per_sess_tf32: dict[str, Any] = {}
    rm_trials: list[dict[str, Any]] = []
    for idx, s in enumerate(rm_sessions):
        if not isinstance(s, dict):
            continue
        raw_sid = s.get("session_id")
        key = str(raw_sid) if isinstance(raw_sid, str) and raw_sid.strip() else f"session_index_{idx}"
        if key in per_sess_fp:
            key = f"{key}__dup{idx}"
        per_sess_rel[key] = s.get("reliability_250")
        per_sess_fp[key] = s.get("timing_subset_fingerprint")
        per_sess_tf32[key] = s.get("tf32_state")
        if isinstance(s.get("trials"), list):
            rm_trials.extend(s["trials"])

    first_valid_fp = next(
        (v for v in per_sess_fp.values() if isinstance(v, str) and v.strip()),
        None,
    )
    first_valid_rel = next(
        (v for v in per_sess_rel.values() if isinstance(v, dict) and v),
        None,
    )

    static_key = f"static_{low_precision}"
    adapt_key = f"adaptive_{low_precision}_margin_{float(margin_threshold):g}"

    # Per-session individual summaries (always reported alongside pooled results when valid)
    per_session_summaries: list[dict[str, Any]] = []
    for s in rm_sessions:
        if not isinstance(s, dict):
            continue
        s_trials = s.get("trials") or []
        s_pols: dict[str, dict[str, Any]] = {}
        for pn in ("strict_fp32", static_key, adapt_key):
            p_vals = [float(tr["latency_ms"]) for tr in s_trials if tr.get("policy") == pn]
            if p_vals:
                s_pols[pn] = summarize_stability_series(p_vals, seed=seed).to_dict()
        fp32_m_s = s_pols.get("strict_fp32", {}).get("mean")
        stat_m_s = s_pols.get(static_key, {}).get("mean")
        adap_m_s = s_pols.get(adapt_key, {}).get("mean")
        tels = [tr.get("telemetry") for tr in s_trials if isinstance(tr.get("telemetry"), dict)]
        temps = [float(t["temperature_c_mean"]) for t in tels if t.get("temperature_c_mean") is not None]
        temp_maxs = [float(t["temperature_c_max"]) for t in tels if t.get("temperature_c_max") is not None]
        clks = [float(t["sm_clock_mhz_mean"]) for t in tels if t.get("sm_clock_mhz_mean") is not None]
        pwrs = [float(t["power_draw_w_mean"]) for t in tels if t.get("power_draw_w_mean") is not None]
        throttle_reasons = sorted(
            {
                str(r)
                for t in tels
                for r in (t.get("clock_event_reasons_observed") or [])
            }
        )
        per_session_summaries.append(
            {
                "session_id": s.get("session_id"),
                "pid": s.get("pid"),
                "timing_subset_fingerprint": s.get("timing_subset_fingerprint"),
                "tf32_state": s.get("tf32_state"),
                "policy_summaries": s_pols,
                "static_speedup_vs_fp32": (fp32_m_s / stat_m_s) if (fp32_m_s and stat_m_s) else None,
                "adaptive_speedup_vs_fp32": (fp32_m_s / adap_m_s) if (fp32_m_s and adap_m_s) else None,
                "adaptive_overhead_vs_static_pct": (
                    ((adap_m_s - stat_m_s) / stat_m_s * 100.0) if (adap_m_s and stat_m_s) else None
                ),
                "reliability_250": s.get("reliability_250"),
                "telemetry_overview": {
                    "temp_c_mean": round(float(np.mean(temps)), 2) if temps else None,
                    "temp_c_max": round(float(np.max(temp_maxs)), 2) if temp_maxs else None,
                    "sm_clock_mhz_mean": round(float(np.mean(clks)), 1) if clks else None,
                    "sm_clock_mhz_min": round(float(np.min(clks)), 1) if clks else None,
                    "power_w_mean": round(float(np.mean(pwrs)), 2) if pwrs else None,
                    "clock_event_reasons": throttle_reasons,
                    "telemetry_completeness": s.get("telemetry_completeness"),
                },
            }
        )

    base_payload: dict[str, Any] = {
        "model": model_name,
        "batch_size": batch_size,
        "low_precision": low_precision,
        "margin_threshold": margin_threshold,
        "num_sessions": len(rm_sessions),
        "expected_num_sessions": expected_num_sessions,
        "expected_trials_per_session": expected_trials_per_session,
        "timing_subset_fingerprint": first_valid_fp,
        "per_session_fingerprints": per_sess_fp,
        "per_session_tf32_state": per_sess_tf32,
        "per_session_summaries": per_session_summaries,
        "comparability_valid": comparability_valid,
        "comparability_status": comp_audit["status"],
        "comparability_audit": comp_audit,
        "comparability_discrepancies": comp_audit["discrepancies"],
        "reliability_consistency": rel_consistency,
        "cross_session_reliability_consistent": rel_consistency["consistent"],
        "scope_note": (
            "Online latency, fallback rate, and ground-truth Top-1 accuracy here reflect "
            "the 250-image held-out timing subset; full held-out offline reliability "
            "(n=2,747) remains in historical Experiment F and is never merged with n=250."
        ),
        "reliability_250": first_valid_rel,
        "per_session_reliability_250": per_sess_rel,
    }

    if not comparability_valid:
        return {
            **base_payload,
            "pooled_estimates_status": "suppressed_non_comparable",
            "pooled_estimates_suppression_reason": (
                "Cross-session configuration comparability or per-policy trial pairing validation "
                "failed; pooled policy summaries, speedups, confidence intervals, and paired "
                "statistics are suppressed and must not be reported as valid formal results."
            ),
            "policy_summaries": None,
            "static_speedup_vs_matched_fp32": None,
            "static_speedup_ci95": None,
            "adaptive_speedup_vs_matched_fp32": None,
            "adaptive_speedup_ci95": None,
            "speedup_ci_estimator": None,
            "adaptive_overhead_vs_static_ms": None,
            "adaptive_overhead_vs_static_pct": None,
            "paired_static_vs_fp32": None,
            "paired_adaptive_vs_fp32": None,
            "paired_adaptive_vs_static": None,
            "per_session_trials": rm_trials,
            "sessions": rm_sessions,
        }

    pol_names = sorted({tr["policy"] for tr in rm_trials})
    pol_summaries = {
        pn: summarize_stability_series(
            [float(tr["latency_ms"]) for tr in rm_trials if tr["policy"] == pn], seed=seed
        ).to_dict()
        for pn in pol_names
    }
    fp32_mean = pol_summaries["strict_fp32"]["mean"]
    static_mean = pol_summaries[static_key]["mean"]
    adapt_mean = pol_summaries[adapt_key]["mean"]

    def _sess_pairs(ref_p: str, cand_p: str) -> dict[str, tuple[list[float], list[float]]]:
        out_p: dict[str, tuple[list[float], list[float]]] = {}
        for s in rm_sessions:
            rmap = {tr["trial_index"]: float(tr["latency_ms"]) for tr in s["trials"] if tr["policy"] == ref_p}
            cmap = {tr["trial_index"]: float(tr["latency_ms"]) for tr in s["trials"] if tr["policy"] == cand_p}
            common = sorted(set(rmap.keys()) & set(cmap.keys()))
            if common:
                out_p[s["session_id"]] = ([rmap[i] for i in common], [cmap[i] for i in common])
        return out_p

    static_sp_ci = block_bootstrap_paired_ratio_ci(
        _sess_pairs("strict_fp32", static_key), invert_for_speedup=True, seed=seed
    )
    adapt_sp_ci = block_bootstrap_paired_ratio_ci(
        _sess_pairs("strict_fp32", adapt_key), invert_for_speedup=True, seed=seed
    )

    return {
        **base_payload,
        "pooled_estimates_status": "valid",
        "policy_summaries": pol_summaries,
        "static_speedup_vs_matched_fp32": (fp32_mean / static_mean) if static_mean > 0 else 1.0,
        "static_speedup_ci95": [static_sp_ci["ci95_low"], static_sp_ci["ci95_high"]],
        "adaptive_speedup_vs_matched_fp32": (fp32_mean / adapt_mean) if adapt_mean > 0 else 1.0,
        "adaptive_speedup_ci95": [adapt_sp_ci["ci95_low"], adapt_sp_ci["ci95_high"]],
        "speedup_ci_estimator": adapt_sp_ci["estimator"],
        "adaptive_overhead_vs_static_ms": adapt_mean - static_mean,
        "adaptive_overhead_vs_static_pct": ((adapt_mean - static_mean) / static_mean * 100.0) if static_mean > 0 else 0.0,
        "paired_static_vs_fp32": block_bootstrap_paired_diff(_sess_pairs("strict_fp32", static_key), seed=seed),
        "paired_adaptive_vs_fp32": block_bootstrap_paired_diff(_sess_pairs("strict_fp32", adapt_key), seed=seed),
        "paired_adaptive_vs_static": block_bootstrap_paired_diff(_sess_pairs(static_key, adapt_key), seed=seed),
        "per_session_trials": rm_trials,
        "sessions": rm_sessions,
    }


def run_experiment_g(
    cfg: BaselineStabilityConfig,
    device: torch.device,
    data_dir: Path,
    seed: int = 42,
    pretrained: bool = True,
) -> dict[str, Any]:
    """Orchestrate Experiment G: Telemetry overhead, controlled FP32 stability, timing, profiling, and adaptive re-eval."""
    set_deterministic_seed(seed)
    tf32_state = configure_tf32(False)
    is_gpu_run = device.type == "cuda"
    thresholds = RegressionThresholds(
        fp32_drift_warn_pct=cfg.fp32_drift_warn_pct,
        fp32_drift_fail_pct=cfg.fp32_drift_fail_pct,
        max_trial_cv_warn_pct=cfg.max_trial_cv_warn_pct,
        max_trial_cv_fail_pct=cfg.max_trial_cv_fail_pct,
        max_cross_session_spread_warn_pct=cfg.max_cross_session_spread_warn_pct,
        max_cross_session_spread_fail_pct=cfg.max_cross_session_spread_fail_pct,
        min_telemetry_coverage_warn=cfg.min_telemetry_coverage_warn,
        min_telemetry_coverage_fail=cfg.min_telemetry_coverage_fail,
        max_clock_drop_warn_pct=cfg.max_clock_drop_warn_pct,
        max_clock_drop_fail_pct=cfg.max_clock_drop_fail_pct,
        min_trials_per_condition=cfg.min_trials_per_condition,
    )

    t_exp_start = time.perf_counter()
    logger.info(
        "Starting Experiment G (mode=%s, primary=%s B=%d, sessions=%d, trials/sess=%d, device=%s)",
        cfg.mode,
        cfg.primary_model,
        cfg.primary_batch_size,
        cfg.num_sessions,
        cfg.trials_per_session,
        device,
    )

    if cfg.mode == "adaptive_reeval_only":
        use_subprocesses = cfg.run_process_isolation
        reeval_models = [cfg.primary_model, *cfg.control_models]
        adaptive_reeval_only: dict[str, Any] = {}
        stability_audits: dict[str, Any] = {}
        flat_reeval_records: list[dict[str, Any]] = []
        first_dataset_info: dict[str, Any] = {}

        for rm in reeval_models:
            rm_sessions: list[dict[str, Any]] = []
            session_fp32_parity: dict[str, dict[str, dict[str, Any]]] = {}
            with tempfile.TemporaryDirectory(prefix=f"vision_bench_reeval_{rm}_") as tmp_logits_dir:
                logits_paths: dict[str, Path] = {}
                for s_idx in range(cfg.num_sessions):
                    sid = f"reeval_{rm}_s{s_idx}"
                    s_seed = seed + 900 + 50 * s_idx
                    lp_out = Path(tmp_logits_dir) / f"{sid}_fp32_logits.npy"
                    logits_paths[sid] = lp_out
                    logger.info(
                        "Running adaptive re-evaluation %s B=%d %s (subprocess=%s)...",
                        rm,
                        cfg.primary_batch_size,
                        sid,
                        use_subprocesses,
                    )
                    if use_subprocesses:
                        sr = _invoke_isolated_worker(
                            {
                                "task": "adaptive_reeval",
                                "model_name": rm,
                                "batch_size": cfg.primary_batch_size,
                                "low_precision": cfg.adaptive_low_precision,
                                "margin_threshold": cfg.adaptive_margin_threshold,
                                "num_trials": cfg.trials_per_session,
                                "warmup_passes": cfg.warmup_passes,
                                "session_id": sid,
                                "session_seed": s_seed,
                                "cfg": cfg.__dict__,
                                "device": str(device),
                                "data_dir": str(data_dir),
                                "pretrained": pretrained,
                                "fp32_logits_out_path": str(lp_out),
                            }
                        )
                    else:
                        sr = _run_adaptive_reeval_session_inprocess(
                            model_name=rm,
                            batch_size=cfg.primary_batch_size,
                            low_precision=cfg.adaptive_low_precision,
                            margin_threshold=cfg.adaptive_margin_threshold,
                            num_trials=cfg.trials_per_session,
                            warmup_passes=cfg.warmup_passes,
                            session_id=sid,
                            session_seed=s_seed,
                            cfg=cfg,
                            device=device,
                            data_dir=data_dir,
                            pretrained=pretrained,
                            fp32_logits_out_path=str(lp_out),
                        )
                    rm_sessions.append(sr)
                    if not first_dataset_info and isinstance(sr.get("dataset_info"), dict):
                        first_dataset_info = sr["dataset_info"]

                # Verify cross-process strict_fp32 numerical parity against session 0
                ref_sid = rm_sessions[0]["session_id"] if rm_sessions else None
                ref_arr = (
                    np.load(logits_paths[ref_sid])
                    if ref_sid and logits_paths[ref_sid].exists()
                    else None
                )
                if ref_arr is not None:
                    ref_preds = np.argmax(ref_arr, axis=1)
                    for s in rm_sessions:
                        sid = s["session_id"]
                        arr_p = logits_paths.get(sid)
                        if arr_p is not None and arr_p.exists():
                            cand_arr = np.load(arr_p)
                            diff = np.abs(cand_arr - ref_arr)
                            cand_preds = np.argmax(cand_arr, axis=1)
                            session_fp32_parity[sid] = {
                                "strict_fp32": {
                                    "max_abs_logit_diff": float(np.max(diff)),
                                    "mean_abs_logit_diff": float(np.mean(diff)),
                                    "top1_agreement": float(np.mean(cand_preds == ref_preds)),
                                    "exact_bitwise_equal": bool(np.array_equal(cand_arr, ref_arr)),
                                }
                            }

            agg = _aggregate_adaptive_reevaluation(
                rm_sessions,
                model_name=rm,
                batch_size=cfg.primary_batch_size,
                low_precision=cfg.adaptive_low_precision,
                margin_threshold=cfg.adaptive_margin_threshold,
                expected_num_sessions=cfg.num_sessions,
                expected_trials_per_session=cfg.trials_per_session,
                require_strict_fp32=True,
                seed=seed,
            )

            # Reuse existing evaluate_performance_stability() on strict_fp32 trials across sessions
            # to audit configuration consistency, cross-process FP32 parity, cross-session stability,
            # trial variance, telemetry coverage, and clock drops!
            fp32_trials_all = [
                {**tr, "condition": "strict_fp32"}
                for s in rm_sessions
                for tr in s.get("trials", [])
                if tr.get("policy") == "strict_fp32"
            ]
            fp32_vals = [float(tr["latency_ms"]) for tr in fp32_trials_all]
            fp32_cond_sum = (
                {"strict_fp32": summarize_stability_series(fp32_vals, seed=seed).to_dict()}
                if fp32_vals
                else {}
            )
            all_tr_rm = [tr for s in rm_sessions for tr in s.get("trials", [])]
            clocks_rm = [
                float(tr["telemetry"]["sm_clock_mhz_mean"])
                for tr in all_tr_rm
                if isinstance(tr.get("telemetry"), dict) and tr["telemetry"].get("sm_clock_mhz_mean") is not None
            ]
            cov_tels = [tr.get("telemetry") for tr in all_tr_rm if tr.get("telemetry") is not None]
            cov_ratio_rm = (
                sum(1 for t in cov_tels if t.get("coverage_ok")) / len(cov_tels)
                if cov_tels
                else None
            )
            sess_cfg_fp32 = {
                s["session_id"]: {
                    "strict_fp32": {
                        "model": s["model"],
                        "weights_version": s.get("weights_version")
                        or (s.get("model_meta") or {}).get("weights_version"),
                        "batch_size": s["batch_size"],
                        "num_samples": s.get("num_samples")
                        or (s.get("dataset_info") or {}).get("timing_subset_count"),
                        "last_batch_size": s.get("last_batch_size"),
                        "timing_subset_fingerprint": s["timing_subset_fingerprint"],
                        "tf32_matmul_allowed": s["tf32_state"]["tf32_matmul_allowed"],
                        "tf32_cudnn_allowed": s["tf32_state"]["tf32_cudnn_allowed"],
                        "invariants": s.get("fp32_module_invariants"),
                    }
                }
                for s in rm_sessions
            }
            sess_tr_fp32 = {
                s["session_id"]: [
                    {**tr, "condition": "strict_fp32"}
                    for tr in s.get("trials", [])
                    if tr.get("policy") == "strict_fp32"
                ]
                for s in rm_sessions
            }
            merged_fp32_parity, _ = aggregate_multisession_parity(
                session_fp32_parity,
                expected_conditions=["strict_fp32"],
            )
            stab_audit = evaluate_performance_stability(
                condition_summaries=fp32_cond_sum,
                reference_condition="strict_fp32",
                paired_comparisons={},
                condition_configs=sess_cfg_fp32[rm_sessions[0]["session_id"]] if rm_sessions else {},
                parity_checks=merged_fp32_parity,
                telemetry_coverage_ratio=cov_ratio_rm,
                clock_observations_mhz=clocks_rm if clocks_rm else None,
                thresholds=thresholds,
                is_gpu_hardware_run=is_gpu_run,
                session_condition_configs=sess_cfg_fp32,
                session_declared_conditions={s["session_id"]: ["strict_fp32"] for s in rm_sessions},
                session_trials=sess_tr_fp32,
                session_parity_checks=session_fp32_parity if session_fp32_parity else None,
            )
            agg["cross_session_fp32_parity"] = merged_fp32_parity.get("strict_fp32")
            agg["fp32_stability_audit"] = stab_audit
            stability_audits[rm] = stab_audit
            adaptive_reeval_only[rm] = agg

            # Emit flat CSV rows for each session and policy + pooled summary
            for ps in agg.get("per_session_summaries", []):
                for pol_k, pol_s in (ps.get("policy_summaries") or {}).items():
                    flat_reeval_records.append(
                        {
                            "experiment": "exp_g_baseline_stability",
                            "scope": f"adaptive_reeval_{ps['session_id']}",
                            "model": rm,
                            "batch_size": cfg.primary_batch_size,
                            "condition": pol_k,
                            "pid": ps.get("pid"),
                            "n_samples": pol_s["n_samples"],
                            "mean_ms": pol_s["mean"],
                            "median_ms": pol_s["median"],
                            "std_ms": pol_s["std"],
                            "cv_pct": pol_s["cv_pct"],
                            "iqr_ms": pol_s["iqr"],
                            "p95_ms": pol_s["p95"],
                            "ci95_low_ms": pol_s["ci95_low"],
                            "ci95_high_ms": pol_s["ci95_high"],
                            "comparability_valid": agg["comparability_valid"],
                            "fp32_stability_status": stab_audit.get("overall_status"),
                        }
                    )
            if agg.get("comparability_valid") and isinstance(agg.get("policy_summaries"), dict):
                for pol_k, pol_s in agg["policy_summaries"].items():
                    flat_reeval_records.append(
                        {
                            "experiment": "exp_g_baseline_stability",
                            "scope": "adaptive_reeval_pooled",
                            "model": rm,
                            "batch_size": cfg.primary_batch_size,
                            "condition": pol_k,
                            "pid": "pooled_3_sessions",
                            "n_samples": pol_s["n_samples"],
                            "mean_ms": pol_s["mean"],
                            "median_ms": pol_s["median"],
                            "std_ms": pol_s["std"],
                            "cv_pct": pol_s["cv_pct"],
                            "iqr_ms": pol_s["iqr"],
                            "p95_ms": pol_s["p95"],
                            "ci95_low_ms": pol_s["ci95_low"],
                            "ci95_high_ms": pol_s["ci95_high"],
                            "comparability_valid": True,
                            "fp32_stability_status": stab_audit.get("overall_status"),
                        }
                    )

        total_wall_s = time.perf_counter() - t_exp_start
        return {
            "experiment": "exp_g_baseline_stability",
            "mode": cfg.mode,
            "device": str(device),
            "total_duration_s": round(total_wall_s, 2),
            "tf32_state": tf32_state,
            "dataset": cfg.dataset,
            "dataset_fingerprint": first_dataset_info.get("timing_subset_fingerprint"),
            "dataset_info": first_dataset_info,
            "primary_model": cfg.primary_model,
            "primary_batch_size": cfg.primary_batch_size,
            "telemetry_overhead": None,
            "primary_analysis": {},
            "primary_sessions": [],
            "process_isolation": None,
            "control_analyses": {},
            "control_sessions": {},
            "extended_batch_sizes": {},
            "timing_methodology": None,
            "workload_history": None,
            "operator_profiling": None,
            "adaptive_reevaluation": adaptive_reeval_only,
            "adaptive_stability_audits": stability_audits,
            "records": flat_reeval_records,
        }

    # 1) Measure telemetry overhead (Stage B) via randomized paired test
    telemetry_overhead_report: dict[str, Any] | None = None
    if cfg.telemetry_enabled and (is_gpu_run or cfg.telemetry_backend == "mock"):
        loaded_ov = load_model(cfg.primary_model, pretrained=pretrained, device="cpu")
        subset_ov = _load_exp_f_timing_subset(
            loaded_ov,
            dataset=cfg.dataset,
            data_dir=data_dir,
            max_samples=cfg.max_samples,
            calibration_fraction=cfg.calibration_fraction,
            timing_max_samples=cfg.timing_max_samples,
            seed=42,
        )
        batches_ov = _partition_batches(subset_ov["timing_tensors_cpu"], cfg.primary_batch_size, device)
        h_ov = _FP32ConditionHandle("G0_standalone_fp32", loaded_ov, device)
        try:
            def _ov_pass() -> None:
                with torch.inference_mode():
                    for b in batches_ov:
                        _ = h_ov.step(b)

            ov_res = measure_telemetry_overhead(
                workload_fn=_ov_pass,
                backend_factory=lambda: create_telemetry_backend(
                    cfg.telemetry_backend,
                    device_index=device.index or 0,
                    include_torch_cuda=is_gpu_run,
                ),
                device=device,
                interval_ms=cfg.telemetry_interval_ms,
                num_pairs=cfg.telemetry_overhead_pairs,
                warmup_iters=max(1, cfg.warmup_passes),
                seed=seed + 17,
            )
            telemetry_overhead_report = ov_res.to_dict()
            logger.info(
                "Telemetry overhead (%s, %.0fms): %+.3f%% (95%% CI [%s, %s]) at %.1f Hz",
                ov_res.backend_name,
                cfg.telemetry_interval_ms,
                ov_res.relative_overhead_pct,
                f"{ov_res.relative_overhead_ci95_low_pct:+.3f}%" if ov_res.relative_overhead_ci95_low_pct is not None else "N/A",
                f"{ov_res.relative_overhead_ci95_high_pct:+.3f}%" if ov_res.relative_overhead_ci95_high_pct is not None else "N/A",
                ov_res.effective_sampling_hz,
            )
        finally:
            h_ov.cleanup()
            del batches_ov, loaded_ov
            gc.collect()
            if is_gpu_run:
                torch.cuda.empty_cache()

    # 2) Primary Model (ViT-B/16, B=32) across S independent process-isolated sessions!
    primary_sessions: list[dict[str, Any]] = []
    use_subprocesses = cfg.run_process_isolation and (cfg.num_sessions >= 2 or cfg.mode == "main")
    for s_idx in range(cfg.num_sessions):
        sid = f"session_{s_idx}"
        s_seed = seed + 100 * s_idx
        logger.info("Running primary %s B=%d %s (subprocess=%s)...", cfg.primary_model, cfg.primary_batch_size, sid, use_subprocesses)
        if use_subprocesses:
            sess_res = _invoke_isolated_worker(
                {
                    "task": "core_session",
                    "model_name": cfg.primary_model,
                    "batch_size": cfg.primary_batch_size,
                    "conditions": CORE_FP32_CONDITIONS,
                    "num_trials": cfg.trials_per_session,
                    "warmup_passes": cfg.warmup_passes,
                    "session_id": sid,
                    "session_seed": s_seed,
                    "cfg": cfg.__dict__,
                    "device": str(device),
                    "data_dir": str(data_dir),
                    "pretrained": pretrained,
                }
            )
        else:
            sess_res = _run_core_session_inprocess(
                model_name=cfg.primary_model,
                batch_size=cfg.primary_batch_size,
                conditions=CORE_FP32_CONDITIONS,
                num_trials=cfg.trials_per_session,
                warmup_passes=cfg.warmup_passes,
                session_id=sid,
                session_seed=s_seed,
                cfg=cfg,
                device=device,
                data_dir=data_dir,
                pretrained=pretrained,
            )
        primary_sessions.append(sess_res)

    primary_analysis = _aggregate_multisession_core(
        primary_sessions,
        reference_condition="G0_standalone_fp32",
        thresholds=thresholds,
        seed=seed,
        is_gpu_run=is_gpu_run,
    )

    # 3) G5 Strict Single-Condition Process Isolation (one condition per fresh OS process!)
    process_isolation_results: dict[str, Any] | None = None
    if cfg.run_process_isolation:
        iso_conds = (
            ["G0_standalone_fp32", "G1_amp_bf16_context", "G2_cast_bf16_context"]
            if is_gpu_run
            else ["G0_standalone_fp32", "G1_amp_bf16_context", "G2_cast_bf16_context"]
        )
        iso_sessions: list[dict[str, Any]] = []
        iso_by_cond: dict[str, list[float]] = {c: [] for c in iso_conds}
        for s_idx in range(min(3, max(1, cfg.num_sessions))):
            for c_idx, cond in enumerate(iso_conds):
                res_iso = _invoke_isolated_worker(
                    {
                        "task": "core_session",
                        "model_name": cfg.primary_model,
                        "batch_size": cfg.primary_batch_size,
                        "conditions": [cond],
                        "num_trials": cfg.process_isolation_trials,
                        "warmup_passes": cfg.warmup_passes,
                        "session_id": f"isolated_s{s_idx}_{cond}",
                        "session_seed": seed + 500 + 10 * s_idx + c_idx,
                        "cfg": cfg.__dict__,
                        "device": str(device),
                        "data_dir": str(data_dir),
                        "pretrained": pretrained,
                    }
                )
                iso_sessions.append(res_iso)
                iso_by_cond[cond].extend([float(tr["latency_ms"]) for tr in res_iso["trials"]])
        process_isolation_results = {
            "conditions": iso_conds,
            "condition_summaries": {
                c: summarize_stability_series(vals, seed=seed).to_dict()
                for c, vals in iso_by_cond.items()
                if vals
            },
            "pids": [s["pid"] for s in iso_sessions],
            "trials": [tr for s in iso_sessions for tr in s["trials"]],
            "sessions": iso_sessions,
        }

    # 4) Control Models (ResNet-50, B=32) across S sessions
    control_analyses: dict[str, Any] = {}
    control_sessions_all: dict[str, list[dict[str, Any]]] = {}
    for ctrl_model in cfg.control_models:
        c_sessions: list[dict[str, Any]] = []
        ctrl_conds = ["G0_standalone_fp32", "G1_amp_fp16_context", "G1_amp_bf16_context", "G2_cast_fp16_context", "G2_cast_bf16_context"]
        for s_idx in range(cfg.num_sessions):
            sid = f"ctrl_{ctrl_model}_s{s_idx}"
            s_seed = seed + 200 + 100 * s_idx
            if use_subprocesses:
                sr = _invoke_isolated_worker(
                    {
                        "task": "core_session",
                        "model_name": ctrl_model,
                        "batch_size": cfg.primary_batch_size,
                        "conditions": ctrl_conds,
                        "num_trials": cfg.trials_per_session,
                        "warmup_passes": cfg.warmup_passes,
                        "session_id": sid,
                        "session_seed": s_seed,
                        "cfg": cfg.__dict__,
                        "device": str(device),
                        "data_dir": str(data_dir),
                        "pretrained": pretrained,
                    }
                )
            else:
                sr = _run_core_session_inprocess(
                    model_name=ctrl_model,
                    batch_size=cfg.primary_batch_size,
                    conditions=ctrl_conds,
                    num_trials=cfg.trials_per_session,
                    warmup_passes=cfg.warmup_passes,
                    session_id=sid,
                    session_seed=s_seed,
                    cfg=cfg,
                    device=device,
                    data_dir=data_dir,
                    pretrained=pretrained,
                )
            c_sessions.append(sr)
        control_sessions_all[ctrl_model] = c_sessions
        control_analyses[ctrl_model] = _aggregate_multisession_core(
            c_sessions,
            reference_condition="G0_standalone_fp32",
            thresholds=thresholds,
            seed=seed,
            is_gpu_run=is_gpu_run,
        )

    # 5) Extended Batch Sizes (ViT-B/16, B in {8, 16, 64})
    extended_bs_results: dict[str, Any] = {}
    if cfg.extended_batch_sizes:
        ext_conds = ["G0_standalone_fp32", "G1_amp_bf16_context", "G2_cast_bf16_context"]
        for bs in cfg.extended_batch_sizes:
            sr_bs = _run_core_session_inprocess(
                model_name=cfg.primary_model,
                batch_size=int(bs),
                conditions=ext_conds,
                num_trials=cfg.extended_trials,
                warmup_passes=cfg.warmup_passes,
                session_id=f"ext_b{bs}",
                session_seed=seed + 700 + int(bs),
                cfg=cfg,
                device=device,
                data_dir=data_dir,
                pretrained=pretrained,
            )
            extended_bs_results[f"B{bs}"] = {
                "batch_size": int(bs),
                "analysis": _aggregate_multisession_core(
                    [sr_bs],
                    reference_condition="G0_standalone_fp32",
                    thresholds=thresholds,
                    seed=seed,
                    is_gpu_run=is_gpu_run,
                ),
                "trials": sr_bs["trials"],
            }

    # Load primary model once for Timing Study (Stage D), Workload History (G4), and Profiling (Stage E)
    loaded_primary = load_model(cfg.primary_model, pretrained=pretrained, device="cpu")
    subset_primary = _load_exp_f_timing_subset(
        loaded_primary,
        dataset=cfg.dataset,
        data_dir=data_dir,
        max_samples=cfg.max_samples,
        calibration_fraction=cfg.calibration_fraction,
        timing_max_samples=cfg.timing_max_samples,
        seed=42,
    )

    timing_study: dict[str, Any] | None = None
    if cfg.run_timing_comparison:
        logger.info("Running Stage D timing methodology comparison (T1/T2/T3/H2D)...")
        timing_study = _run_timing_methodology_study(
            loaded=loaded_primary,
            subset=subset_primary,
            batch_size=cfg.primary_batch_size,
            num_trials=max(3, cfg.trials_per_session),
            warmup_passes=cfg.warmup_passes,
            device=device,
            cfg=cfg,
            seed=seed,
        )

    workload_history: dict[str, Any] | None = None
    if cfg.run_workload_history:
        logger.info("Running G4 workload history & forward/reverse Exp F order study...")
        workload_history = _run_workload_history_study(
            loaded=loaded_primary,
            subset=subset_primary,
            batch_size=cfg.primary_batch_size,
            history_trials=cfg.history_trials,
            device=device,
            cfg=cfg,
            seed=seed,
        )

    operator_profiling: dict[str, Any] | None = None
    if cfg.run_operator_profiling:
        logger.info("Running Stage E operator-level torch.profiler analysis...")
        operator_profiling = _run_operator_profiling_study(
            loaded=loaded_primary,
            subset=subset_primary,
            batch_size=cfg.primary_batch_size,
            device=device,
        )

    del loaded_primary, subset_primary
    gc.collect()
    if is_gpu_run:
        torch.cuda.empty_cache()

    # 6) Section 10: Controlled Re-evaluation of Adaptive Precision (ViT-B/16 & ResNet-50, BF16 AMP, tau=0.02)
    adaptive_reeval: dict[str, Any] = {}
    if cfg.run_adaptive_reevaluation:
        reeval_models = [cfg.primary_model, *cfg.control_models]
        for rm in reeval_models:
            rm_sessions: list[dict[str, Any]] = []
            for s_idx in range(cfg.num_sessions):
                sid = f"reeval_{rm}_s{s_idx}"
                s_seed = seed + 900 + 50 * s_idx
                if use_subprocesses:
                    sr = _invoke_isolated_worker(
                        {
                            "task": "adaptive_reeval",
                            "model_name": rm,
                            "batch_size": cfg.primary_batch_size,
                            "low_precision": cfg.adaptive_low_precision,
                            "margin_threshold": cfg.adaptive_margin_threshold,
                            "num_trials": cfg.trials_per_session,
                            "warmup_passes": cfg.warmup_passes,
                            "session_id": sid,
                            "session_seed": s_seed,
                            "cfg": cfg.__dict__,
                            "device": str(device),
                            "data_dir": str(data_dir),
                            "pretrained": pretrained,
                        }
                    )
                else:
                    sr = _run_adaptive_reeval_session_inprocess(
                        model_name=rm,
                        batch_size=cfg.primary_batch_size,
                        low_precision=cfg.adaptive_low_precision,
                        margin_threshold=cfg.adaptive_margin_threshold,
                        num_trials=cfg.trials_per_session,
                        warmup_passes=cfg.warmup_passes,
                        session_id=sid,
                        session_seed=s_seed,
                        cfg=cfg,
                        device=device,
                        data_dir=data_dir,
                        pretrained=pretrained,
                    )
                rm_sessions.append(sr)

            adaptive_reeval[rm] = _aggregate_adaptive_reevaluation(
                rm_sessions,
                model_name=rm,
                batch_size=cfg.primary_batch_size,
                low_precision=cfg.adaptive_low_precision,
                margin_threshold=cfg.adaptive_margin_threshold,
                expected_num_sessions=cfg.num_sessions,
                expected_trials_per_session=cfg.trials_per_session,
                require_strict_fp32=True,
                seed=seed,
            )

    # Build flat summary records for CSV export via runner.py
    flat_records: list[dict[str, Any]] = []
    for cond, summ in primary_analysis["condition_summaries"].items():
        pcomp = primary_analysis["paired_comparisons"].get(cond)
        flat_records.append(
            {
                "experiment": "exp_g_baseline_stability",
                "scope": "primary",
                "model": cfg.primary_model,
                "batch_size": cfg.primary_batch_size,
                "condition": cond,
                "n_samples": summ["n_samples"],
                "mean_ms": summ["mean"],
                "median_ms": summ["median"],
                "std_ms": summ["std"],
                "cv_pct": summ["cv_pct"],
                "iqr_ms": summ["iqr"],
                "p95_ms": summ["p95"],
                "ci95_low_ms": summ["ci95_low"],
                "ci95_high_ms": summ["ci95_high"],
                "rel_diff_vs_g0_pct": pcomp["pooled_relative_diff_pct"] if pcomp else 0.0,
                "stat_sig_95": pcomp["statistically_significant_95"] if pcomp else False,
            }
        )
    for cm, canal in control_analyses.items():
        for cond, summ in canal["condition_summaries"].items():
            pcomp = canal["paired_comparisons"].get(cond)
            flat_records.append(
                {
                    "experiment": "exp_g_baseline_stability",
                    "scope": "control",
                    "model": cm,
                    "batch_size": cfg.primary_batch_size,
                    "condition": cond,
                    "n_samples": summ["n_samples"],
                    "mean_ms": summ["mean"],
                    "median_ms": summ["median"],
                    "std_ms": summ["std"],
                    "cv_pct": summ["cv_pct"],
                    "iqr_ms": summ["iqr"],
                    "p95_ms": summ["p95"],
                    "ci95_low_ms": summ["ci95_low"],
                    "ci95_high_ms": summ["ci95_high"],
                    "rel_diff_vs_g0_pct": pcomp["pooled_relative_diff_pct"] if pcomp else 0.0,
                    "stat_sig_95": pcomp["statistically_significant_95"] if pcomp else False,
                }
            )

    total_wall_s = time.perf_counter() - t_exp_start
    dataset_info = primary_sessions[0]["dataset_info"]
    return {
        "experiment": "exp_g_baseline_stability",
        "mode": cfg.mode,
        "device": str(device),
        "total_duration_s": round(total_wall_s, 2),
        "tf32_state": tf32_state,
        "dataset": cfg.dataset,
        "dataset_fingerprint": dataset_info["timing_subset_fingerprint"],
        "dataset_info": dataset_info,
        "primary_model": cfg.primary_model,
        "primary_batch_size": cfg.primary_batch_size,
        "telemetry_overhead": telemetry_overhead_report,
        "primary_analysis": primary_analysis,
        "primary_sessions": primary_sessions,
        "process_isolation": process_isolation_results,
        "control_analyses": control_analyses,
        "control_sessions": control_sessions_all,
        "extended_batch_sizes": extended_bs_results,
        "timing_methodology": timing_study,
        "workload_history": workload_history,
        "operator_profiling": operator_profiling,
        "adaptive_reevaluation": adaptive_reeval,
        "records": flat_records,
    }


# =============================================================================
# Experiment G6 — Isolated-Process GPU Memory Residency Ablation
# =============================================================================

G6_RESIDENCY_CONDITIONS_BASE: list[str] = [
    "R0_standalone_fp32",
    "R1_fp32_plus_fp16_model_copy",
    "R2_fp32_plus_inert_tensor",
]
G6_RESIDENCY_CONDITION_R3 = "R3_cast_fp16_engine_context"


def _run_g6_isolated_condition_inprocess(
    *,
    condition_name: str,
    model_name: str,
    batch_size: int,
    num_trials: int,
    warmup_passes: int,
    block_id: str,
    position_in_block: int,
    session_seed: int,
    cfg: BaselineStabilityConfig,
    device: torch.device,
    data_dir: Path,
    pretrained: bool,
    logits_out_path: str | None = None,
) -> dict[str, Any]:
    """Execute ONE residency condition in an isolated process with zero co-resident sibling models.

    Records six VRAM lifecycle checkpoints (allocated, reserved, and NVML device-used MB):
    before_any_gpu_alloc -> after_inputs_staged -> after_fp32_model_load ->
    after_extra_residency -> after_warmup -> during_timed_trials_peak.
    """
    set_deterministic_seed(session_seed)
    tf32_state = configure_tf32(False)

    collector = _make_collector(cfg, device)
    session_t0 = time.perf_counter()
    if collector is not None:
        collector.start()

    mem_lifecycle: dict[str, dict[str, Any]] = {}
    fp32_model: nn.Module | None = None
    extra_resident: Any = None
    engine: AdaptivePrecisionEngine | None = None
    loaded: LoadedModel | None = None
    batches_dev: list[torch.Tensor] = []
    trials: list[dict[str, Any]] = []
    warmup_ms: list[float] = []
    extra_target_bytes: int = 0
    extra_allocated_delta_mb: float = 0.0
    extra_reserved_delta_mb: float = 0.0

    try:
        # Checkpoint 1: Bare GPU before staging inputs or loading any model
        mem_lifecycle["before_any_gpu_alloc"] = _snapshot_vram(device, collector)

        # Load model and exact Experiment F 250-image timing subset on CPU first
        loaded = load_model(model_name, pretrained=pretrained, device="cpu")
        model_meta = describe_model_metadata(loaded)
        weights_version = loaded.weights_version
        subset = _load_exp_f_timing_subset(
            loaded,
            dataset=cfg.dataset,
            data_dir=data_dir,
            max_samples=cfg.max_samples,
            calibration_fraction=cfg.calibration_fraction,
            timing_max_samples=cfg.timing_max_samples,
            seed=42,
        )
        if (
            cfg.expected_timing_subset_fingerprint
            and subset["is_real_dataset"]
            and subset["timing_subset_fingerprint"] != cfg.expected_timing_subset_fingerprint
        ):
            raise RuntimeError(
                f"Timing subset fingerprint mismatch: observed {subset['timing_subset_fingerprint']!r}, "
                f"expected {cfg.expected_timing_subset_fingerprint!r}."
            )

        # Checkpoint 2: Stage input batches on target device
        batches_dev = _partition_batches(subset["timing_tensors_cpu"], batch_size, device)
        mem_lifecycle["after_inputs_staged"] = _snapshot_vram(device, collector)

        # Exact byte size of an FP16 copy of this model (parameters + buffers)
        extra_target_bytes = _model_param_bytes(loaded.model, dtype=torch.float16)
        cast_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16

        # Checkpoint 3 & 4: Load FP32 model, then (if applicable) allocate isolated extra residency
        if condition_name in {
            "R0_standalone_fp32",
            "R1_fp32_plus_fp16_model_copy",
            "R2_fp32_plus_inert_tensor",
        }:
            fp32_model = copy.deepcopy(loaded.model).eval().to(device=device, dtype=torch.float32)
            for p in fp32_model.parameters():
                p.requires_grad_(False)
            mem_lifecycle["after_fp32_model_load"] = _snapshot_vram(device, collector)

            if condition_name == "R1_fp32_plus_fp16_model_copy":
                extra_resident = copy.deepcopy(loaded.model).eval().to(device=device, dtype=cast_dtype)
                for p in extra_resident.parameters():
                    p.requires_grad_(False)
            elif condition_name == "R2_fp32_plus_inert_tensor":
                extra_resident = torch.empty(extra_target_bytes, dtype=torch.uint8, device=device)

            # Drop CPU template model immediately so nothing extra stays resident
            del loaded
            loaded = None
            gc.collect()
            mem_lifecycle["after_extra_residency"] = _snapshot_vram(device, collector)
            extra_allocated_delta_mb = max(
                0.0,
                mem_lifecycle["after_extra_residency"]["torch_allocated_mb"]
                - mem_lifecycle["after_fp32_model_load"]["torch_allocated_mb"],
            )
            extra_reserved_delta_mb = max(
                0.0,
                mem_lifecycle["after_extra_residency"]["torch_reserved_mb"]
                - mem_lifecycle["after_fp32_model_load"]["torch_reserved_mb"],
            )

            # Identical FP32 forward callable shared by R0, R1, and R2
            def _step_fn(x: torch.Tensor, _m: nn.Module = fp32_model) -> torch.Tensor:
                return _m(x)

            invariants = _verify_fp32_module_invariants(fp32_model)

        elif condition_name == G6_RESIDENCY_CONDITION_R3:
            lp_mode = "fp16_cast" if device.type == "cuda" else "bf16_cast"
            # Measure standalone FP32 reference point before building Cast engine (engine loads FP32 + Cast copy together)
            mem_lifecycle["after_fp32_model_load"] = _snapshot_vram(device, collector)
            engine = AdaptivePrecisionEngine(
                loaded_model=loaded,
                device=device,
                low_precision=lp_mode,
                signal="margin",
                threshold=0.02,
                policy_mode="fp32_only",
            )
            del loaded
            loaded = None
            gc.collect()
            mem_lifecycle["after_extra_residency"] = _snapshot_vram(device, collector)
            extra_allocated_delta_mb = float(engine.model_copy_overhead_mb)
            extra_reserved_delta_mb = max(
                0.0,
                mem_lifecycle["after_extra_residency"]["torch_reserved_mb"]
                - mem_lifecycle["after_inputs_staged"]["torch_reserved_mb"],
            )

            def _step_fn(x: torch.Tensor, _e: AdaptivePrecisionEngine = engine) -> torch.Tensor:
                return _e.infer_batch(x, measure_breakdown=False).logits

            invariants = _verify_fp32_module_invariants(engine.fp32_model)
        else:
            raise ValueError(f"Unknown Experiment G6 condition '{condition_name}'")

        # Checkpoint 5: Warmup passes (>= 2) + numerical parity capture strictly OUTSIDE timed trials
        for _ in range(max(2, warmup_passes)):
            w_rec, _ = run_pass_three_timings(
                _step_fn, batches_dev, device, timing_mode="T2_whole_pass_cuda_event"
            )
            warmup_ms.append(float(w_rec["latency_ms"]))
        _, parity_logits = run_pass_three_timings(
            _step_fn,
            batches_dev,
            device,
            timing_mode="T2_whole_pass_cuda_event",
            collect_logits=True,
        )
        assert parity_logits is not None
        if logits_out_path is not None:
            np.save(logits_out_path, parity_logits)
        logits_sha256 = fingerprint_ndarray(parity_logits)
        logits_shape = list(parity_logits.shape)
        logits_dtype = str(parity_logits.dtype)
        mem_lifecycle["after_warmup"] = _snapshot_vram(device, collector)

        # Timed measurement trials (whole-pass CUDA Event T2 + synchronized wall-clock T3)
        session_id = f"g6_{block_id}_{condition_name}"
        for trial_idx in range(num_trials):
            rec, _ = run_pass_three_timings(
                _step_fn,
                batches_dev,
                device,
                timing_mode="T2_whole_pass_cuda_event",
                clear_cache_before=False,
                collect_logits=False,
            )
            _attach_telemetry(rec, collector)
            rec["session_id"] = session_id
            rec["block_id"] = block_id
            rec["position_in_block"] = position_in_block
            rec["pid"] = os.getpid()
            rec["model"] = model_name
            rec["batch_size"] = batch_size
            rec["condition"] = condition_name
            rec["trial_index"] = trial_idx
            rec["execution_position"] = trial_idx
            rec["elapsed_s"] = rec["start_mono"] - session_t0
            trials.append(rec)
    finally:
        telemetry_summary, telemetry_samples = _finalize_telemetry(trials, collector)
        # Checkpoint 6: Peak memory observed during timed trials (PyTorch + finalized post-stop NVML windows)
        peak_alloc_timed = max((float(tr["peak_memory_mb"]) for tr in trials), default=0.0)
        peak_res_timed = max((float(tr["peak_reserved_mb"]) for tr in trials), default=0.0)
        nvml_used_vals = [
            float(tr["telemetry"]["vram_used_mb_max"])
            for tr in trials
            if tr.get("telemetry") and tr["telemetry"].get("vram_used_mb_max") is not None
        ]
        nvml_free_vals = [
            float(tr["telemetry"]["vram_free_mb_min"])
            for tr in trials
            if tr.get("telemetry") and tr["telemetry"].get("vram_free_mb_min") is not None
        ]
        mem_lifecycle["during_timed_trials_peak"] = {
            "torch_peak_allocated_mb": round(peak_alloc_timed, 4),
            "torch_peak_reserved_mb": round(peak_res_timed, 4),
            "nvml_device_used_mb_max": round(max(nvml_used_vals), 4) if nvml_used_vals else None,
            "nvml_device_free_mb_min": round(min(nvml_free_vals), 4) if nvml_free_vals else None,
        }
        if engine is not None:
            engine.cleanup()
        del fp32_model, extra_resident, batches_dev, loaded
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    lat_vals = [float(tr["latency_ms"]) for tr in trials]
    cond_config = {
        "model": model_name,
        "weights_version": weights_version,
        "batch_size": batch_size,
        "num_samples": int(subset["timing_subset_count"]),
        "last_batch_size": int(trials[0]["last_batch_size"]) if trials else batch_size,
        "timing_subset_fingerprint": subset["timing_subset_fingerprint"],
        "tf32_matmul_allowed": tf32_state["tf32_matmul_allowed"],
        "tf32_cudnn_allowed": tf32_state["tf32_cudnn_allowed"],
        "invariants": invariants,
        "extra_target_bytes": extra_target_bytes,
        "extra_target_mb": round(extra_target_bytes / (1024**2), 4),
        "extra_allocated_delta_mb": round(extra_allocated_delta_mb, 4),
        "extra_reserved_delta_mb": round(extra_reserved_delta_mb, 4),
    }

    return {
        "session_id": f"g6_{block_id}_{condition_name}",
        "block_id": block_id,
        "position_in_block": position_in_block,
        "condition": condition_name,
        "pid": os.getpid(),
        "model": model_name,
        "model_meta": model_meta,
        "batch_size": batch_size,
        "tf32_state": tf32_state,
        "dataset_info": {
            "dataset": subset["dataset"],
            "is_real_dataset": subset["is_real_dataset"],
            "cal_fingerprint": subset["cal_fingerprint"],
            "eval_fingerprint": subset["eval_fingerprint"],
            "matches_historical_cal_fp": subset["matches_historical_cal_fp"],
            "matches_historical_eval_fp": subset["matches_historical_eval_fp"],
            "timing_subset_fingerprint": subset["timing_subset_fingerprint"],
            "timing_subset_count": subset["timing_subset_count"],
        },
        "condition_config": cond_config,
        "memory_lifecycle": mem_lifecycle,
        "warmup_ms": warmup_ms,
        "process_trial_summary": summarize_stability_series(lat_vals, seed=session_seed).to_dict(),
        "logits_fingerprint": logits_sha256,
        "logits_fingerprint_format": ARRAY_FINGERPRINT_FORMAT_V2,
        "logits_shape": logits_shape,
        "logits_dtype": logits_dtype,
        "trials": trials,
        "telemetry_summary": telemetry_summary,
        "telemetry_completeness": audit_telemetry_completeness(
            telemetry_summary, [tr.get("telemetry") for tr in trials]
        ).to_dict(),
        "telemetry_samples": telemetry_samples,
    }


def _summarize_g6_paired_blocks(
    ref_means: list[float],
    cand_means: list[float],
    block_ids: list[str],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare two G6 conditions using independent isolated processes / paired blocks as unit of analysis."""
    ref_arr = np.asarray(ref_means, dtype=np.float64)
    cand_arr = np.asarray(cand_means, dtype=np.float64)
    diffs = cand_arr - ref_arr
    n = int(diffs.size)
    mean_diff = float(np.mean(diffs))
    ref_mean = float(np.mean(ref_arr))
    cand_mean = float(np.mean(cand_arr))
    rel_pct = ((cand_mean / ref_mean) - 1.0) * 100.0 if ref_mean > 1e-12 else 0.0
    sd_diff = float(np.std(diffs, ddof=1)) if n > 1 else 0.0

    t_ci_low: float | None = None
    t_ci_high: float | None = None
    p_value: float | None = None
    if n >= 2 and sd_diff > 1e-12:
        se = sd_diff / np.sqrt(n)
        t_crit = float(scipy_stats.t.ppf(0.975, df=n - 1))
        t_ci_low = float(mean_diff - t_crit * se)
        t_ci_high = float(mean_diff + t_crit * se)
        p_value = float(scipy_stats.ttest_1samp(diffs, 0.0).pvalue)
    elif n >= 2:
        t_ci_low = mean_diff
        t_ci_high = mean_diff
        p_value = 1.0 if abs(mean_diff) <= 1e-12 else 0.0

    return {
        "independent_unit": "isolated_process_block_pair",
        "num_blocks": n,
        "degrees_of_freedom": max(0, n - 1),
        "ref_process_mean_ms": ref_mean,
        "cand_process_mean_ms": cand_mean,
        "paired_diff_mean_ms": mean_diff,
        "paired_diff_std_ms": sd_diff,
        "relative_diff_pct": rel_pct,
        "paired_t_ci95_low_ms": t_ci_low,
        "paired_t_ci95_high_ms": t_ci_high,
        "paired_t_pvalue": p_value,
        "statistically_significant_95": bool(
            t_ci_low is not None and t_ci_high is not None and ((t_ci_low > 0.0) or (t_ci_high < 0.0))
        ),
        "per_block": {
            bid: {
                "ref_ms": float(r),
                "cand_ms": float(c),
                "diff_ms": float(c - r),
                "relative_diff_pct": float(((c / r) - 1.0) * 100.0) if r > 1e-12 else 0.0,
            }
            for bid, r, c in zip(block_ids, ref_arr, cand_arr, strict=True)
        },
        "sample_size_caveat": (
            f"Only n={n} independent balanced process blocks (df={max(0, n - 1)}); "
            "confidence intervals are intentionally wide and reflect limited process-level power. "
            "Within-process trials are NOT treated as independent processes."
        ),
    }


def run_experiment_g6_residency_ablation(
    cfg: BaselineStabilityConfig,
    device: torch.device,
    data_dir: Path,
    seed: int = 42,
    pretrained: bool = True,
) -> dict[str, Any]:
    """Experiment G6: Isolated-process GPU memory residency ablation (R0, R1, R2, optional R3)."""
    set_deterministic_seed(seed)
    tf32_state = configure_tf32(False)
    is_gpu_run = device.type == "cuda"
    t_start = time.perf_counter()

    conditions = list(G6_RESIDENCY_CONDITIONS_BASE)
    if cfg.residency_include_r3_cast_context:
        conditions.append(G6_RESIDENCY_CONDITION_R3)

    num_blocks = max(1, int(cfg.residency_ablation_blocks))
    trials_per_proc = max(1, int(cfg.residency_trials_per_process))
    schedule = _balanced_block_schedule(conditions, num_trials=num_blocks, seed=seed + 606)

    logger.info(
        "Starting Experiment G6 Isolated Residency Ablation (model=%s B=%d, blocks=%d, trials/proc=%d, "
        "conditions=%s, subprocess=%s, device=%s)",
        cfg.primary_model,
        cfg.primary_batch_size,
        num_blocks,
        trials_per_proc,
        conditions,
        cfg.residency_use_subprocesses,
        device,
    )

    process_runs: list[dict[str, Any]] = []
    logits_store: dict[tuple[str, str], np.ndarray] = {}

    with tempfile.TemporaryDirectory(prefix="vision_bench_g6_logits_") as logits_tmp:
        logits_dir = Path(logits_tmp)
        for b_idx, block_order in enumerate(schedule):
            block_id = f"block_{b_idx}"
            for pos_idx, cond in enumerate(block_order):
                lg_path = logits_dir / f"{block_id}_{cond}.npy"
                s_seed = seed + 1000 + 100 * b_idx + pos_idx
                logger.info(
                    "G6 %s pos=%d/%d: launching %s (subprocess=%s)...",
                    block_id,
                    pos_idx + 1,
                    len(block_order),
                    cond,
                    cfg.residency_use_subprocesses,
                )
                if cfg.residency_use_subprocesses:
                    run_out = _invoke_isolated_worker(
                        {
                            "task": "g6_residency_condition",
                            "condition_name": cond,
                            "model_name": cfg.primary_model,
                            "batch_size": cfg.primary_batch_size,
                            "num_trials": trials_per_proc,
                            "warmup_passes": max(2, cfg.warmup_passes),
                            "block_id": block_id,
                            "position_in_block": pos_idx,
                            "session_seed": s_seed,
                            "cfg": cfg.__dict__,
                            "device": str(device),
                            "data_dir": str(data_dir),
                            "pretrained": pretrained,
                            "logits_out_path": str(lg_path),
                        }
                    )
                else:
                    run_out = _run_g6_isolated_condition_inprocess(
                        condition_name=cond,
                        model_name=cfg.primary_model,
                        batch_size=cfg.primary_batch_size,
                        num_trials=trials_per_proc,
                        warmup_passes=max(2, cfg.warmup_passes),
                        block_id=block_id,
                        position_in_block=pos_idx,
                        session_seed=s_seed,
                        cfg=cfg,
                        device=device,
                        data_dir=data_dir,
                        pretrained=pretrained,
                        logits_out_path=str(lg_path),
                    )
                process_runs.append(run_out)
                if lg_path.exists():
                    logits_store[(block_id, cond)] = np.load(lg_path)

    # Cross-process numerical parity vs block_0 R0_standalone_fp32 (and within-block R0)
    ref_global_logits = logits_store.get(("block_0", "R0_standalone_fp32"))
    session_parity_by_block: dict[str, dict[str, dict[str, Any]]] = {}
    for run in process_runs:
        bid = run["block_id"]
        cond = run["condition"]
        lg = logits_store.get((bid, cond))
        ref_b = logits_store.get((bid, "R0_standalone_fp32"), ref_global_logits)
        if lg is not None and ref_b is not None:
            diff = np.abs(lg - ref_b)
            pchk = {
                "max_abs_logit_diff": float(np.max(diff)),
                "mean_abs_logit_diff": float(np.mean(diff)),
                "top1_agreement": float(np.mean(np.argmax(lg, axis=1) == np.argmax(ref_b, axis=1))),
                "exact_bitwise_equal": bool(np.array_equal(lg, ref_b)),
                "matches_global_block0_r0": bool(
                    ref_global_logits is not None and np.array_equal(lg, ref_global_logits)
                ),
            }
        else:
            pchk = {
                "max_abs_logit_diff": None,
                "mean_abs_logit_diff": None,
                "top1_agreement": None,
                "exact_bitwise_equal": False,
                "matches_global_block0_r0": False,
            }
        run["parity_vs_r0"] = pchk
        session_parity_by_block.setdefault(bid, {})[cond] = pchk

    parity_summary, _ = aggregate_multisession_parity(
        session_parity_by_block, expected_conditions=conditions
    )

    # Organize runs by block and condition
    block_ids = [f"block_{i}" for i in range(num_blocks)]
    by_cond: dict[str, list[dict[str, Any]]] = {c: [] for c in conditions}
    by_block_cond: dict[tuple[str, str], dict[str, Any]] = {}
    for run in process_runs:
        by_cond[run["condition"]].append(run)
        by_block_cond[(run["block_id"], run["condition"])] = run

    # Process-level summaries (primary independent unit) & memory lifecycle summaries
    process_level_summaries: dict[str, dict[str, Any]] = {}
    memory_lifecycle_summary: dict[str, dict[str, Any]] = {}
    for cond in conditions:
        runs_c = sorted(by_cond[cond], key=lambda r: r["block_id"])
        proc_means = [float(r["process_trial_summary"]["mean"]) for r in runs_c]
        within_vars = [
            float(r["process_trial_summary"]["std"]) ** 2
            for r in runs_c
            if r["process_trial_summary"]["n_samples"] > 1
        ]
        all_trials_c = [float(tr["latency_ms"]) for r in runs_c for tr in r["trials"]]
        process_level_summaries[cond] = {
            "num_processes": len(runs_c),
            "pids": [r["pid"] for r in runs_c],
            "per_process_means_ms": proc_means,
            "per_process_stds_ms": [float(r["process_trial_summary"]["std"]) for r in runs_c],
            "process_mean_ms": float(np.mean(proc_means)),
            "between_process_std_ms": float(np.std(proc_means, ddof=1)) if len(proc_means) > 1 else 0.0,
            "within_process_std_ms": float(np.sqrt(np.mean(within_vars))) if within_vars else 0.0,
            "pooled_trials_descriptive": summarize_stability_series(all_trials_c, seed=seed).to_dict(),
            "unit_warning": (
                f"Primary unit is n={len(runs_c)} isolated processes. Pooled n={len(all_trials_c)} "
                "trials are hierarchical (5 correlated trials/process) and must not be treated as independent processes."
            ),
        }

        def _stage_mean(stage: str, key: str, _runs: list[dict[str, Any]] = runs_c) -> float | None:
            vals = [
                float(r["memory_lifecycle"][stage][key])
                for r in _runs
                if stage in r["memory_lifecycle"] and r["memory_lifecycle"][stage].get(key) is not None
            ]
            return round(float(np.mean(vals)), 4) if vals else None

        nvml_peaks = [
            float(r["memory_lifecycle"]["during_timed_trials_peak"]["nvml_device_used_mb_max"])
            for r in runs_c
            if r["memory_lifecycle"]["during_timed_trials_peak"].get("nvml_device_used_mb_max") is not None
        ]
        memory_lifecycle_summary[cond] = {
            "before_any_gpu_alloc_allocated_mb_mean": _stage_mean("before_any_gpu_alloc", "torch_allocated_mb"),
            "after_inputs_staged_allocated_mb_mean": _stage_mean("after_inputs_staged", "torch_allocated_mb"),
            "after_fp32_model_load_allocated_mb_mean": _stage_mean("after_fp32_model_load", "torch_allocated_mb"),
            "after_extra_residency_allocated_mb_mean": _stage_mean("after_extra_residency", "torch_allocated_mb"),
            "after_extra_residency_reserved_mb_mean": _stage_mean("after_extra_residency", "torch_reserved_mb"),
            "after_warmup_allocated_mb_mean": _stage_mean("after_warmup", "torch_allocated_mb"),
            "during_timed_peak_allocated_mb_mean": _stage_mean("during_timed_trials_peak", "torch_peak_allocated_mb"),
            "during_timed_peak_reserved_mb_mean": _stage_mean("during_timed_trials_peak", "torch_peak_reserved_mb"),
            "during_timed_nvml_used_mb_mean": round(float(np.mean(nvml_peaks)), 4) if nvml_peaks else None,
            "during_timed_nvml_used_mb_max": round(float(max(nvml_peaks)), 4) if nvml_peaks else None,
            "extra_allocated_delta_mb_mean": round(
                float(np.mean([r["condition_config"]["extra_allocated_delta_mb"] for r in runs_c])), 4
            ),
            "extra_reserved_delta_mb_mean": round(
                float(np.mean([r["condition_config"]["extra_reserved_delta_mb"] for r in runs_c])), 4
            ),
            "extra_target_mb": runs_c[0]["condition_config"]["extra_target_mb"],
        }

    # Explicit R1 vs R2 actual VRAM matching diagnostic (including allocator block rounding!)
    r1_m = memory_lifecycle_summary.get("R1_fp32_plus_fp16_model_copy", {})
    r2_m = memory_lifecycle_summary.get("R2_fp32_plus_inert_tensor", {})
    r1_alloc = r1_m.get("extra_allocated_delta_mb_mean") or 0.0
    r2_alloc = r2_m.get("extra_allocated_delta_mb_mean") or 0.0
    r1_res = r1_m.get("during_timed_peak_reserved_mb_mean") or 0.0
    r2_res = r2_m.get("during_timed_peak_reserved_mb_mean") or 0.0
    residency_vram_matching = {
        "target_fp16_model_bytes": process_runs[0]["condition_config"]["extra_target_bytes"],
        "target_fp16_model_mb": process_runs[0]["condition_config"]["extra_target_mb"],
        "r1_extra_allocated_mb_mean": r1_alloc,
        "r2_extra_allocated_mb_mean": r2_alloc,
        "r2_minus_r1_allocated_mb": round(r2_alloc - r1_alloc, 4),
        "r1_peak_reserved_mb_mean": r1_res,
        "r2_peak_reserved_mb_mean": r2_res,
        "r2_minus_r1_peak_reserved_mb": round(r2_res - r1_res, 4),
        "allocator_rounding_note": (
            "R1 allocates many individual parameter/buffer tensors (each rounded up to CUDA caching "
            "allocator 512-byte alignment granules), whereas R2 allocates a single contiguous uint8 "
            "tensor of identical raw element byte count; any residual MB difference reflects PyTorch "
            "CUDA caching allocator block rounding and pool fragmentation."
        ),
    }

    # Paired block-level comparisons (primary independent unit = isolated process per block)
    block_paired_comparisons: dict[str, dict[str, Any]] = {}
    for label, ref_c, cand_c in [
        ("R1_vs_R0", "R0_standalone_fp32", "R1_fp32_plus_fp16_model_copy"),
        ("R2_vs_R0", "R0_standalone_fp32", "R2_fp32_plus_inert_tensor"),
        ("R3_vs_R0", "R0_standalone_fp32", G6_RESIDENCY_CONDITION_R3),
        ("R1_vs_R2", "R2_fp32_plus_inert_tensor", "R1_fp32_plus_fp16_model_copy"),
    ]:
        if ref_c in by_cond and cand_c in by_cond:
            r_means = [float(by_block_cond[(bid, ref_c)]["process_trial_summary"]["mean"]) for bid in block_ids]
            c_means = [float(by_block_cond[(bid, cand_c)]["process_trial_summary"]["mean"]) for bid in block_ids]
            block_paired_comparisons[label] = _summarize_g6_paired_blocks(
                r_means, c_means, block_ids, seed=seed
            )

    # Full Stage G cross-block consistency & regression audit
    session_configs_by_block: dict[str, dict[str, dict[str, Any]]] = {}
    session_declared_by_block: dict[str, list[str]] = {}
    session_trials_by_block: dict[str, list[dict[str, Any]]] = {}
    all_g6_trials: list[dict[str, Any]] = []
    clocks_all: list[float] = []
    covered_trials = 0
    has_any_tel = False

    for bid in block_ids:
        session_configs_by_block[bid] = {}
        session_declared_by_block[bid] = list(conditions)
        session_trials_by_block[bid] = []
        for cond in conditions:
            run = by_block_cond[(bid, cond)]
            session_configs_by_block[bid][cond] = run["condition_config"]
            session_trials_by_block[bid].extend(run["trials"])
            for tr in run["trials"]:
                all_g6_trials.append(tr)
                tel = tr.get("telemetry")
                if tel is not None:
                    has_any_tel = True
                    if tel.get("coverage_ok"):
                        covered_trials += 1
                    if tel.get("sm_clock_mhz_mean") is not None:
                        clocks_all.append(float(tel["sm_clock_mhz_mean"]))

    # Stratified trial-level paired comparisons (for regression_audit compatibility)
    stratified_paired: dict[str, dict[str, Any]] = {}
    for cond in conditions:
        if cond == "R0_standalone_fp32":
            continue
        sp: dict[str, tuple[list[float], list[float]]] = {}
        for bid in block_ids:
            r_vals = [float(tr["latency_ms"]) for tr in by_block_cond[(bid, "R0_standalone_fp32")]["trials"]]
            c_vals = [float(tr["latency_ms"]) for tr in by_block_cond[(bid, cond)]["trials"]]
            sp[bid] = (r_vals, c_vals)
        stratified_paired[cond] = block_bootstrap_paired_diff(sp, seed=seed)

    g6_thresholds = RegressionThresholds(
        fp32_drift_warn_pct=cfg.fp32_drift_warn_pct,
        fp32_drift_fail_pct=cfg.fp32_drift_fail_pct,
        max_trial_cv_warn_pct=cfg.max_trial_cv_warn_pct,
        max_trial_cv_fail_pct=cfg.max_trial_cv_fail_pct,
        max_cross_session_spread_warn_pct=cfg.max_cross_session_spread_warn_pct,
        max_cross_session_spread_fail_pct=cfg.max_cross_session_spread_fail_pct,
        min_telemetry_coverage_warn=cfg.min_telemetry_coverage_warn,
        min_telemetry_coverage_fail=cfg.min_telemetry_coverage_fail,
        max_clock_drop_warn_pct=cfg.max_clock_drop_warn_pct,
        max_clock_drop_fail_pct=cfg.max_clock_drop_fail_pct,
        min_trials_per_condition=min(cfg.min_trials_per_condition, num_blocks * trials_per_proc),
    )
    regression_audit = evaluate_performance_stability(
        condition_summaries={
            c: process_level_summaries[c]["pooled_trials_descriptive"] for c in conditions
        },
        reference_condition="R0_standalone_fp32",
        paired_comparisons=stratified_paired,
        condition_configs=session_configs_by_block[block_ids[0]],
        parity_checks=parity_summary,
        telemetry_coverage_ratio=(covered_trials / len(all_g6_trials)) if (has_any_tel and all_g6_trials) else None,
        clock_observations_mhz=clocks_all if clocks_all else None,
        thresholds=g6_thresholds,
        is_gpu_hardware_run=is_gpu_run,
        session_condition_configs=session_configs_by_block,
        session_declared_conditions=session_declared_by_block,
        session_trials=session_trials_by_block,
        session_parity_checks=session_parity_by_block,
    )

    flat_records: list[dict[str, Any]] = []
    for cond in conditions:
        ps = process_level_summaries[cond]
        ms = memory_lifecycle_summary[cond]
        bp_key = {"R1_fp32_plus_fp16_model_copy": "R1_vs_R0", "R2_fp32_plus_inert_tensor": "R2_vs_R0", G6_RESIDENCY_CONDITION_R3: "R3_vs_R0"}.get(cond)
        bp = block_paired_comparisons.get(bp_key) if bp_key else None
        flat_records.append(
            {
                "experiment": "exp_g6_isolated_residency",
                "model": cfg.primary_model,
                "batch_size": cfg.primary_batch_size,
                "condition": cond,
                "num_processes": ps["num_processes"],
                "trials_per_process": trials_per_proc,
                "process_mean_ms": ps["process_mean_ms"],
                "between_process_std_ms": ps["between_process_std_ms"],
                "within_process_std_ms": ps["within_process_std_ms"],
                "rel_diff_vs_r0_pct": bp["relative_diff_pct"] if bp else 0.0,
                "paired_t_pvalue_vs_r0": bp["paired_t_pvalue"] if bp else None,
                "after_fp32_allocated_mb": ms["after_fp32_model_load_allocated_mb_mean"],
                "after_residency_allocated_mb": ms["after_extra_residency_allocated_mb_mean"],
                "peak_allocated_mb": ms["during_timed_peak_allocated_mb_mean"],
                "peak_reserved_mb": ms["during_timed_peak_reserved_mb_mean"],
                "nvml_used_mb_max": ms["during_timed_nvml_used_mb_max"],
                "max_abs_logit_diff": parity_summary[cond]["max_abs_logit_diff"],
                "exact_bitwise_equal": parity_summary[cond]["exact_bitwise_equal"],
            }
        )

    dataset_info = process_runs[0]["dataset_info"]
    return {
        "experiment": "exp_g6_isolated_residency",
        "mode": "residency_ablation",
        "device": str(device),
        "total_duration_s": round(time.perf_counter() - t_start, 2),
        "tf32_state": tf32_state,
        "model": cfg.primary_model,
        "batch_size": cfg.primary_batch_size,
        "dataset": cfg.dataset,
        "dataset_fingerprint": dataset_info["timing_subset_fingerprint"],
        "timing_subset_fingerprint": dataset_info["timing_subset_fingerprint"],
        "dataset_info": dataset_info,
        "conditions": conditions,
        "num_blocks": num_blocks,
        "trials_per_process": trials_per_proc,
        "warmup_passes": max(2, cfg.warmup_passes),
        "block_schedule": schedule,
        "pids": [r["pid"] for r in process_runs],
        "unique_pid_count": len({r["pid"] for r in process_runs}),
        "process_level_summaries": process_level_summaries,
        "memory_lifecycle_summary": memory_lifecycle_summary,
        "residency_vram_matching": residency_vram_matching,
        "block_paired_comparisons": block_paired_comparisons,
        "stratified_trial_comparisons": stratified_paired,
        "parity_summary": parity_summary,
        "regression_audit": regression_audit,
        "process_runs": process_runs,
        "records": flat_records,
    }


def _worker_cli() -> int:
    parser = argparse.ArgumentParser(description="Isolated Experiment G subprocess worker.")
    parser.add_argument("--worker-req", required=True, type=str)
    parser.add_argument("--worker-out", required=True, type=str)
    args = parser.parse_args()

    req = json.loads(Path(args.worker_req).read_text(encoding="utf-8"))
    cfg = BaselineStabilityConfig(**req["cfg"])
    device = resolve_device(req["device"])
    data_dir = Path(req["data_dir"])

    if req["task"] == "core_session":
        out = _run_core_session_inprocess(
            model_name=req["model_name"],
            batch_size=int(req["batch_size"]),
            conditions=list(req["conditions"]),
            num_trials=int(req["num_trials"]),
            warmup_passes=int(req["warmup_passes"]),
            session_id=str(req["session_id"]),
            session_seed=int(req["session_seed"]),
            cfg=cfg,
            device=device,
            data_dir=data_dir,
            pretrained=bool(req["pretrained"]),
        )
    elif req["task"] == "adaptive_reeval":
        out = _run_adaptive_reeval_session_inprocess(
            model_name=req["model_name"],
            batch_size=int(req["batch_size"]),
            low_precision=str(req["low_precision"]),
            margin_threshold=float(req["margin_threshold"]),
            num_trials=int(req["num_trials"]),
            warmup_passes=int(req["warmup_passes"]),
            session_id=str(req["session_id"]),
            session_seed=int(req["session_seed"]),
            cfg=cfg,
            device=device,
            data_dir=data_dir,
            pretrained=bool(req["pretrained"]),
            fp32_logits_out_path=req.get("fp32_logits_out_path"),
        )
    elif req["task"] == "g6_residency_condition":
        out = _run_g6_isolated_condition_inprocess(
            condition_name=str(req["condition_name"]),
            model_name=str(req["model_name"]),
            batch_size=int(req["batch_size"]),
            num_trials=int(req["num_trials"]),
            warmup_passes=int(req["warmup_passes"]),
            block_id=str(req["block_id"]),
            position_in_block=int(req["position_in_block"]),
            session_seed=int(req["session_seed"]),
            cfg=cfg,
            device=device,
            data_dir=data_dir,
            pretrained=bool(req["pretrained"]),
            logits_out_path=req.get("logits_out_path"),
        )
    else:
        raise ValueError(f"Unknown worker task: {req['task']}")

    Path(args.worker_out).write_text(json.dumps(out), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(_worker_cli())
