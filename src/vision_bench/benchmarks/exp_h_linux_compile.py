"""Experiment H: Linux Container & Native Triton torch.compile Validation.

Evaluates PyTorch Eager (strict FP32 and BF16 AMP) against native Linux TorchInductor /
Triton `torch.compile` (`mode="default"` and `mode="reduce-overhead"` with CUDAGraph trees)
with explicit separation of cold compile overhead vs. steady-state throughput, paired
ratio-of-means 95% CIs, numerical comparisons, and full raw 100 ms NVML telemetry.
"""

from __future__ import annotations

import copy
import gc
import platform
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from vision_bench.benchmarks.exp_g_stability import (
    _attach_telemetry,
    _balanced_block_schedule,
    _finalize_telemetry,
    _load_exp_f_timing_subset,
    _partition_batches,
    run_pass_three_timings,
)
from vision_bench.config import LinuxCompileConfig
from vision_bench.env_info import _detect_container_runtime, _safe_version
from vision_bench.logging_utils import get_logger
from vision_bench.metrics.stability import (
    paired_ratio_of_means_ci,
    summarize_stability_series,
)
from vision_bench.metrics.timing import configure_tf32, cuda_sync, set_deterministic_seed
from vision_bench.models.registry import LoadedModel, describe_model_metadata, load_model
from vision_bench.provenance import fingerprint_strings
from vision_bench.telemetry import (
    TelemetryCollector,
    audit_telemetry_completeness,
    create_telemetry_backend,
)

logger = get_logger("benchmarks.exp_h")


def _make_h_collector(cfg: LinuxCompileConfig, device: torch.device) -> TelemetryCollector | None:
    if not cfg.telemetry_enabled:
        return None
    if device.type != "cuda" and cfg.telemetry_backend == "auto":
        return None
    try:
        backend = create_telemetry_backend(
            cfg.telemetry_backend,
            device_index=device.index or 0,
            include_torch_cuda=(device.type == "cuda"),
        )
        return TelemetryCollector(backend=backend, interval_ms=cfg.telemetry_interval_ms)
    except Exception as exc:
        logger.warning("Experiment H telemetry backend '%s' unavailable: %s", cfg.telemetry_backend, exc)
        return None


def _build_mode_runner(
    mode: str,
    loaded: LoadedModel,
    device: torch.device,
) -> tuple[Callable[[torch.Tensor], torch.Tensor], Callable[[], None]]:
    """Build an isolated model and forward callable for one Experiment H mode."""
    model: nn.Module = copy.deepcopy(loaded.model).eval().to(device=device, dtype=torch.float32)
    for p in model.parameters():
        p.requires_grad_(False)

    if mode == "eager_fp32":
        def _step_fp32(x: torch.Tensor, _m: nn.Module = model) -> torch.Tensor:
            if device.type == "cuda":
                with torch.amp.autocast(device_type="cuda", enabled=False):
                    return _m(x)
            return _m(x)

        return _step_fp32, lambda: None

    if mode == "eager_bf16_amp":
        amp_dev = "cuda" if device.type == "cuda" else "cpu"

        def _step_bf16(x: torch.Tensor, _m: nn.Module = model) -> torch.Tensor:
            with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16, enabled=True):
                return _m(x)

        return _step_bf16, lambda: None

    if mode in {"compile_default_bf16_amp", "compile_reduce_overhead_bf16_amp"}:
        if not hasattr(torch, "compile"):
            raise RuntimeError("torch.compile is unavailable in this PyTorch build")
        compile_mode = "default" if mode == "compile_default_bf16_amp" else "reduce-overhead"
        if device.type != "cuda" and compile_mode == "reduce-overhead":
            # reduce-overhead uses CUDA Graphs which require a CUDA device
            raise RuntimeError("torch.compile(mode='reduce-overhead') requires CUDA for CUDAGraph trees")
        # IMPORTANT: Do NOT call torch._dynamo.reset() per-mode inside a block, because
        # resetting dynamo wipes previously compiled sibling modes before randomized trials!
        compiled_model = torch.compile(model, backend="inductor", mode=compile_mode)
        amp_dev = "cuda" if device.type == "cuda" else "cpu"
        use_mark_begin = (
            device.type == "cuda"
            and compile_mode == "reduce-overhead"
            and hasattr(torch, "compiler")
            and hasattr(torch.compiler, "cudagraph_mark_step_begin")
        )

        def _step_compiled(
            x: torch.Tensor,
            _cm: Any = compiled_model,
            _mark: bool = use_mark_begin,
        ) -> torch.Tensor:
            if _mark:
                torch.compiler.cudagraph_mark_step_begin()
            with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16, enabled=True):
                out = _cm(x)
            # Clone output under reduce-overhead so CUDAGraph static output buffer is never aliased
            return out.clone() if _mark else out

        return _step_compiled, lambda: None

    raise ValueError(f"Unknown Experiment H mode: {mode!r}")


def run_experiment_h(
    cfg: LinuxCompileConfig,
    device: torch.device,
    data_dir: Path,
    seed: int = 42,
    pretrained: bool = True,
) -> dict[str, Any]:
    """Run Experiment H: Linux Container & Native Triton torch.compile Validation."""
    set_deterministic_seed(seed)
    tf32_state = configure_tf32(False)
    t_exp_start = time.perf_counter()

    runtime = _detect_container_runtime()
    in_container = runtime["in_container"]
    container_runtime = runtime["runtime_indicator"]
    subset_fp = None
    if cfg.dataset not in {"imagenette", "synthetic"}:
        raise ValueError(f"Unsupported Experiment H dataset: {cfg.dataset}")
    if cfg.num_trials < 1 or not cfg.models or not cfg.batch_sizes or len(set(cfg.modes)) != len(cfg.modes):
        raise ValueError("Experiment H requires models, batches, positive trials and distinct modes.")
    if tf32_state["tf32_matmul_allowed"] or tf32_state["tf32_cudnn_allowed"]:
        raise RuntimeError("Experiment H requires TF32 to be disabled.")
    triton_ver = _safe_version("triton")

    logger.info(
        "Starting Experiment H (models=%s, batch_sizes=%s, modes=%s, device=%s, container=%s[%s], triton=%s)",
        cfg.models,
        cfg.batch_sizes,
        cfg.modes,
        device,
        in_container,
        container_runtime or "host",
        triton_ver or "none",
    )

    block_results: list[dict[str, Any]] = []
    flat_records: list[dict[str, Any]] = []
    telemetry_sessions: list[dict[str, Any]] = []

    for model_name in cfg.models:
        loaded = load_model(model_name, pretrained=pretrained, device="cpu")
        model_meta = describe_model_metadata(loaded)
        full_subset = _load_exp_f_timing_subset(
            loaded,
            dataset=cfg.dataset,
            data_dir=data_dir,
            max_samples=cfg.max_samples,
            calibration_fraction=cfg.calibration_fraction,
            timing_max_samples=cfg.timing_max_samples,
            seed=seed,
        )
        actual_fp = full_subset["timing_subset_fingerprint"]
        if subset_fp is not None and subset_fp != actual_fp:
            raise RuntimeError("Experiment H models used different timing subsets.")
        subset_fp = actual_fp
        if (
            cfg.expected_timing_subset_fingerprint
            and full_subset["timing_subset_fingerprint"] != cfg.expected_timing_subset_fingerprint
        ):
            raise RuntimeError(
                f"Timing subset fingerprint mismatch: observed {full_subset['timing_subset_fingerprint']!r}, "
                f"expected {cfg.expected_timing_subset_fingerprint!r}."
            )

        for bs in cfg.batch_sizes:
            bs_int = int(bs)
            if bs_int == 1 and cfg.timing_max_samples_b1 < full_subset["timing_subset_count"]:
                n_use = int(cfg.timing_max_samples_b1)
                x_use = full_subset["timing_tensors_cpu"][:n_use].contiguous()
                y_use = full_subset["timing_labels"][:n_use]
            else:
                n_use = int(full_subset["timing_subset_count"])
                x_use = full_subset["timing_tensors_cpu"]
                y_use = full_subset["timing_labels"]

            # Retain the final partial batch. Batch size one uses a shorter prefix.
            batches_dev = _partition_batches(x_use, bs_int, device)
            block_key = f"{model_name}_B{bs_int}"
            logger.info(
                "Experiment H block=%s (n=%d, batches=%d, last_batch=%d)...",
                block_key,
                n_use,
                len(batches_dev),
                int(batches_dev[-1].shape[0]),
            )

            collector = _make_h_collector(cfg, device)
            block_t0 = time.perf_counter()
            if collector is not None:
                collector.start()

            active_modes: list[str] = []
            unsupported_modes: dict[str, str] = {}
            cold_compile_s: dict[str, float] = {}
            runners: dict[str, tuple[Callable[[torch.Tensor], torch.Tensor], Callable[[], None]]] = {}
            logits_by_mode: dict[str, np.ndarray] = {}
            trials: list[dict[str, Any]] = []

            try:
                # Reset Dynamo once per (model, batch_size) block BEFORE compiling any mode
                if hasattr(torch, "_dynamo"):
                    torch._dynamo.reset()

                # 1. Initialize, measure cold compile + first-inference time, warmup, and capture parity logits
                for mode in cfg.modes:
                    try:
                        step_fn, cleanup_fn = _build_mode_runner(mode, loaded, device)
                        cuda_sync(device)
                        t_cold0 = time.perf_counter()
                        w0_rec, _ = run_pass_three_timings(
                            step_fn, batches_dev, device, timing_mode="T2_whole_pass_cuda_event"
                        )
                        cuda_sync(device)
                        cold_s = time.perf_counter() - t_cold0

                        for _ in range(max(1, cfg.warmup_passes)):
                            _ = run_pass_three_timings(
                                step_fn, batches_dev, device, timing_mode="T2_whole_pass_cuda_event"
                            )
                        _, lg = run_pass_three_timings(
                            step_fn,
                            batches_dev,
                            device,
                            timing_mode="T2_whole_pass_cuda_event",
                            collect_logits=True,
                        )
                        assert lg is not None
                        runners[mode] = (step_fn, cleanup_fn)
                        active_modes.append(mode)
                        cold_compile_s[mode] = round(float(cold_s), 4)
                        logits_by_mode[mode] = lg
                        logger.info(
                            "  mode=%s ready: cold_first_pass=%.3fs (first_pass_gpu=%.1fms)",
                            mode,
                            cold_s,
                            float(w0_rec["latency_ms"]),
                        )
                    except Exception as exc:
                        msg = f"{type(exc).__name__}: {exc}"
                        unsupported_modes[mode] = msg
                        logger.warning("  mode=%s unsupported/skipped (no silent fallback): %s", mode, msg)

                # 2. Balanced randomized-block steady-state measurement across all active modes
                if not active_modes or (device.type == "cuda" and unsupported_modes):
                    raise RuntimeError(f"Experiment H could not run the requested modes: {unsupported_modes}")
                if active_modes:
                    schedule = _balanced_block_schedule(
                        active_modes, num_trials=cfg.num_trials, seed=seed + 31 * bs_int
                    )
                    pos = 0
                    for t_idx, order in enumerate(schedule):
                        for mode in order:
                            step_fn, _ = runners[mode]
                            rec, _ = run_pass_three_timings(
                                step_fn,
                                batches_dev,
                                device,
                                timing_mode="T2_whole_pass_cuda_event",
                                clear_cache_before=False,
                                collect_logits=False,
                            )
                            _attach_telemetry(rec, collector)
                            rec["block_key"] = block_key
                            rec["model"] = model_name
                            rec["batch_size"] = bs_int
                            rec["mode"] = mode
                            rec["trial_index"] = t_idx
                            rec["execution_position"] = pos
                            rec["elapsed_s"] = rec["start_mono"] - block_t0
                            trials.append(rec)
                            pos += 1
            finally:
                telem_sum, telem_samples = _finalize_telemetry(trials, collector)
                for _, cleanup_fn in runners.values():
                    cleanup_fn()
                runners.clear()
                if hasattr(torch, "_dynamo"):
                    torch._dynamo.reset()
                del batches_dev
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            comp_audit = audit_telemetry_completeness(
                telem_sum, [tr.get("telemetry") for tr in trials]
            ).to_dict()
            telemetry_sessions.append(
                {
                    "session_id": block_key,
                    "model": model_name,
                    "batch_size": bs_int,
                    "telemetry_summary": telem_sum,
                    "telemetry_completeness": comp_audit,
                    "samples": telem_samples,
                }
            )

            # 3. Compute steady-state summaries, consistent ratio-of-means speedup CIs, and parity
            mode_summaries: dict[str, dict[str, Any]] = {}
            by_mode_lat: dict[str, list[float]] = {}
            for mode in active_modes:
                m_trials = sorted(
                    (tr for tr in trials if tr["mode"] == mode),
                    key=lambda r: int(r["trial_index"]),
                )
                lats = [float(tr["latency_ms"]) for tr in m_trials]
                by_mode_lat[mode] = lats
                summ = summarize_stability_series(lats, seed=seed).to_dict()
                summ["cold_first_pass_s"] = cold_compile_s[mode]
                summ["throughput_ips_mean"] = (n_use / (summ["mean"] / 1000.0)) if summ["mean"] > 0 else 0.0
                summ["peak_memory_mb_max"] = max((float(tr["peak_memory_mb"]) for tr in m_trials), default=0.0)
                summ["peak_reserved_mb_max"] = max((float(tr["peak_reserved_mb"]) for tr in m_trials), default=0.0)
                mode_summaries[mode] = summ

            # Same-pass T3 - T2 across all trials in this block
            sp_deltas = [
                float(tr["host_overhead_t3_minus_t2_ms"])
                for tr in trials
                if tr.get("host_overhead_t3_minus_t2_ms") is not None
            ]
            same_pass_t3_t2 = (
                summarize_stability_series(sp_deltas, seed=seed).to_dict() if sp_deltas else None
            )

            # Parity vs eager_fp32 AND vs eager_bf16_amp
            fp32_lg = logits_by_mode.get("eager_fp32")
            bf16_lg = logits_by_mode.get("eager_bf16_amp")
            parity: dict[str, dict[str, Any]] = {}
            for mode, lg in logits_by_mode.items():
                preds = np.argmax(lg, axis=1)
                gt_acc = float(np.mean(preds == y_use)) if full_subset["is_real_dataset"] else None
                entry_p: dict[str, Any] = {
                    "num_samples": int(len(preds)),
                    "ground_truth_top1_acc": gt_acc,
                }
                if fp32_lg is not None:
                    diff_f = np.abs(lg - fp32_lg)
                    fp32_preds = np.argmax(fp32_lg, axis=1)
                    flips_f = int(np.sum(preds != fp32_preds))
                    entry_p.update(
                        {
                            "vs_eager_fp32_max_abs_logit_diff": float(np.max(diff_f)),
                            "vs_eager_fp32_mean_abs_logit_diff": float(np.mean(diff_f)),
                            "vs_eager_fp32_top1_flips": flips_f,
                            "vs_eager_fp32_top1_agreement": float(1.0 - flips_f / len(preds)),
                        }
                    )
                if bf16_lg is not None:
                    diff_b = np.abs(lg - bf16_lg)
                    bf16_preds = np.argmax(bf16_lg, axis=1)
                    flips_b = int(np.sum(preds != bf16_preds))
                    entry_p.update(
                        {
                            "vs_eager_bf16_max_abs_logit_diff": float(np.max(diff_b)),
                            "vs_eager_bf16_mean_abs_logit_diff": float(np.mean(diff_b)),
                            "vs_eager_bf16_top1_flips": flips_b,
                            "vs_eager_bf16_top1_agreement": float(1.0 - flips_b / len(preds)),
                        }
                    )
                parity[mode] = entry_p

            # Paired ratio-of-means speedup CIs vs eager_fp32 and vs eager_bf16_amp
            speedups_vs_fp32: dict[str, dict[str, Any]] = {}
            speedups_vs_bf16: dict[str, dict[str, Any]] = {}
            break_even_passes: dict[str, float | None] = {}
            fp32_lats = by_mode_lat.get("eager_fp32")
            bf16_lats = by_mode_lat.get("eager_bf16_amp")
            for mode in active_modes:
                cand_lats = by_mode_lat[mode]
                if fp32_lats is not None and len(fp32_lats) == len(cand_lats):
                    speedups_vs_fp32[mode] = paired_ratio_of_means_ci(
                        fp32_lats, cand_lats, invert_for_speedup=True, seed=seed
                    )
                if bf16_lats is not None and len(bf16_lats) == len(cand_lats):
                    speedups_vs_bf16[mode] = paired_ratio_of_means_ci(
                        bf16_lats, cand_lats, invert_for_speedup=True, seed=seed
                    )
                    # Break-even number of passes to amortize cold compile overhead vs eager_bf16_amp
                    saved_ms = float(np.mean(bf16_lats)) - float(np.mean(cand_lats))
                    extra_cold_ms = max(
                        0.0,
                        (cold_compile_s[mode] - cold_compile_s.get("eager_bf16_amp", 0.0)) * 1000.0,
                    )
                    break_even_passes[mode] = (
                        round(extra_cold_ms / saved_ms, 1) if (saved_ms > 0.1 and extra_cold_ms > 0) else None
                    )

            block_results.append(
                {
                    "block_key": block_key,
                    "model": model_name,
                    "model_meta": model_meta,
                    "batch_size": bs_int,
                    "num_samples": n_use,
                    "timing_subset_fingerprint": fingerprint_strings(full_subset["timing_subset_sample_ids"][:n_use]),
                    "active_modes": active_modes,
                    "unsupported_modes": unsupported_modes,
                    "mode_summaries": mode_summaries,
                    "speedups_vs_eager_fp32": speedups_vs_fp32,
                    "speedups_vs_eager_bf16": speedups_vs_bf16,
                    "break_even_passes_vs_eager_bf16": break_even_passes,
                    "parity": parity,
                    "same_pass_wall_minus_cuda_event_ms": same_pass_t3_t2,
                    "telemetry_summary": telem_sum,
                    "telemetry_completeness": comp_audit,
                    "trials": trials,
                }
            )

            for mode in active_modes:
                ms = mode_summaries[mode]
                sp_f = speedups_vs_fp32.get(mode, {})
                sp_b = speedups_vs_bf16.get(mode, {})
                pm = parity.get(mode, {})
                flat_records.append(
                    {
                        "experiment": "exp_h_linux_compile",
                        "model": model_name,
                        "batch_size": bs_int,
                        "num_samples": n_use,
                        "mode": mode,
                        "n_trials": ms["n_samples"],
                        "cold_first_pass_s": ms["cold_first_pass_s"],
                        "mean_ms": ms["mean"],
                        "median_ms": ms["median"],
                        "std_ms": ms["std"],
                        "cv_pct": ms["cv_pct"],
                        "p95_ms": ms["p95"],
                        "throughput_ips": ms["throughput_ips_mean"],
                        "speedup_vs_eager_fp32": sp_f.get("point_estimate"),
                        "speedup_vs_eager_fp32_ci95_low": sp_f.get("ci95_low"),
                        "speedup_vs_eager_fp32_ci95_high": sp_f.get("ci95_high"),
                        "speedup_vs_eager_bf16": sp_b.get("point_estimate"),
                        "speedup_vs_eager_bf16_ci95_low": sp_b.get("ci95_low"),
                        "speedup_vs_eager_bf16_ci95_high": sp_b.get("ci95_high"),
                        "break_even_passes": break_even_passes.get(mode),
                        "peak_memory_mb": ms["peak_memory_mb_max"],
                        "vs_fp32_top1_flips": pm.get("vs_eager_fp32_top1_flips"),
                        "vs_bf16_max_logit_diff": pm.get("vs_eager_bf16_max_abs_logit_diff"),
                    }
                )

        del loaded, full_subset
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "experiment": "exp_h_linux_compile",
        "device": str(device),
        "os_platform": platform.platform(),
        "in_container": in_container,
        "container_runtime": container_runtime,
        "pytorch_version": torch.__version__,
        "triton_version": triton_ver,
        "tf32_state": tf32_state,
        "dataset": cfg.dataset,
        "dataset_fingerprint": subset_fp,
        "total_duration_s": round(time.perf_counter() - t_exp_start, 2),
        "blocks": block_results,
        "records": flat_records,
        "telemetry_sessions": telemetry_sessions,
    }
