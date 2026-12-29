"""Experiment A: Batch Size Scaling, Saturation Analysis, and OOM Detection."""

from __future__ import annotations

import gc
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vision_bench.backends.base import BackendUnavailableError
from vision_bench.backends.pytorch_eager import PyTorchEagerBackend
from vision_bench.config import BatchScalingConfig
from vision_bench.datasets.synthetic import SyntheticDatasetMeta, generate_synthetic_batch
from vision_bench.logging_utils import get_logger
from vision_bench.metrics.stats import summarize_samples
from vision_bench.metrics.timing import (
    configure_tf32,
    cuda_sync,
    reset_peak_memory,
    set_deterministic_seed,
    time_inference_trial,
)
from vision_bench.models.registry import describe_model_metadata, load_model

logger = get_logger("benchmarks.exp_a")


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return "out of memory" in str(exc).lower()


def _detect_saturation(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Identify peak throughput batch size and onset of diminishing returns (<10% gain per 2x batch)."""
    ok = [r for r in records if r["status"] == "ok"]
    if not ok:
        return {"peak_batch_size": None, "saturation_batch_size": None, "note": "no_valid_runs"}

    ok.sort(key=lambda r: r["batch_size"])
    peak = max(ok, key=lambda r: r["throughput_mean_ips"])
    saturation_bs = peak["batch_size"]
    for i in range(1, len(ok)):
        prev_ips = ok[i - 1]["throughput_mean_ips"]
        curr_ips = ok[i]["throughput_mean_ips"]
        if prev_ips > 0:
            marginal_gain = (curr_ips - prev_ips) / prev_ips
            if marginal_gain < 0.10:
                saturation_bs = ok[i - 1]["batch_size"]
                break

    return {
        "peak_batch_size": peak["batch_size"],
        "peak_throughput_ips": peak["throughput_mean_ips"],
        "saturation_batch_size": saturation_bs,
        "criterion": "first batch size where doubling yields <10% throughput gain",
    }


def run_experiment_a(
    cfg: BatchScalingConfig,
    device: torch.device,
    seed: int = 42,
    pretrained: bool = True,
    allow_tf32: bool = False,
    randomize_order: bool = True,
    cache_dir: Path = Path("cache"),
) -> dict[str, Any]:
    """Run Experiment A: Batch Size Scaling across models, batch sizes, and precisions."""
    set_deterministic_seed(seed)
    tf32_state = configure_tf32(allow_tf32)
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    saturation_summary: dict[str, Any] = {}

    for model_name in cfg.models:
        loaded = load_model(model_name, pretrained=pretrained, device="cpu")
        model_meta = describe_model_metadata(loaded)

        for precision in cfg.precisions:
            backend = PyTorchEagerBackend()
            supported, reason = backend.check_support(device, precision)
            if not supported:
                logger.warning(
                    "Exp A skipping model=%s precision=%s: %s", model_name, precision, reason
                )
                for bs in cfg.batch_sizes:
                    records.append(
                        {
                            "experiment": "exp_a_batch_scaling",
                            "model": model_name,
                            "model_family": loaded.spec.family,
                            "precision": precision,
                            "batch_size": bs,
                            "device": str(device),
                            "status": "unsupported",
                            "reason": reason,
                        }
                    )
                continue

            # Prepare backend once for this (model, precision)
            try:
                sample_1 = generate_synthetic_batch(1, 3, cfg.input_size, cfg.input_size, seed=seed)
                prep_info = backend.prepare(
                    loaded_model=loaded,
                    sample_input=sample_1,
                    device=device,
                    precision=precision,
                    cache_dir=cache_dir,
                )
            except BackendUnavailableError as exc:
                logger.warning("Exp A prepare failed for %s/%s: %s", model_name, precision, exc)
                continue

            # Randomized trial schedule: interleave batch sizes across independent trials
            # to mitigate GPU thermal throttling / clock drift bias.
            trial_buckets: dict[int, list[dict[str, Any]]] = {bs: [] for bs in cfg.batch_sizes}
            e2e_buckets: dict[int, list[float]] = {bs: [] for bs in cfg.batch_sizes}
            oom_batch_sizes: dict[int, str] = {}

            for trial_idx in range(cfg.num_trials):
                order = list(cfg.batch_sizes)
                if randomize_order:
                    rng.shuffle(order)

                for bs in order:
                    if bs in oom_batch_sizes:
                        continue
                    try:
                        reset_peak_memory(device)
                        x_cpu = generate_synthetic_batch(
                            bs,
                            3,
                            cfg.input_size,
                            cfg.input_size,
                            seed=seed + trial_idx * 997 + bs,
                            pin_memory=(device.type == "cuda"),
                        )
                        x_dev = x_cpu.to(device)
                        cuda_sync(device)

                        trial = time_inference_trial(
                            fn=lambda _b=backend, _x=x_dev: _b.infer_device(_x),
                            warmup_iters=cfg.warmup_iters if trial_idx == 0 else max(2, cfg.warmup_iters // 3),
                            timed_iters=cfg.timed_iters,
                            device=device,
                            trial_index=trial_idx,
                        )
                        trial_buckets[bs].append(
                            {
                                "trial_index": trial_idx,
                                "mean_ms": trial.mean_ms,
                                "median_ms": trial.median_ms,
                                "std_ms": trial.std_ms,
                                "latencies_ms": trial.latencies_ms,
                                "throughput_ips": bs / (trial.mean_ms / 1000.0),
                                "peak_memory_mb": trial.peak_memory_mb,
                                "peak_reserved_mb": trial.peak_reserved_mb,
                            }
                        )

                        if cfg.include_e2e_transfer and device.type == "cuda":
                            e2e_trial = time_inference_trial(
                                fn=lambda _b=backend, _xc=x_cpu, _d=device: _b.infer_device(
                                    _xc.to(_d, non_blocking=True)
                                ),
                                warmup_iters=2,
                                timed_iters=max(5, cfg.timed_iters // 3),
                                device=device,
                                trial_index=trial_idx,
                            )
                            e2e_buckets[bs].append(e2e_trial.mean_ms)

                        del x_dev, x_cpu
                    except RuntimeError as exc:
                        if _is_oom(exc):
                            logger.warning(
                                "Exp A OOM detected: model=%s precision=%s batch_size=%d",
                                model_name,
                                precision,
                                bs,
                            )
                            oom_batch_sizes[bs] = str(exc).splitlines()[0]
                            gc.collect()
                            if device.type == "cuda":
                                torch.cuda.empty_cache()
                        else:
                            raise

            # Aggregate statistics per batch size
            group_records: list[dict[str, Any]] = []
            b1_throughput: float | None = None

            for bs in sorted(cfg.batch_sizes):
                if bs in oom_batch_sizes:
                    rec = {
                        "experiment": "exp_a_batch_scaling",
                        "model": model_name,
                        "model_family": loaded.spec.family,
                        "precision": precision,
                        "batch_size": bs,
                        "device": str(device),
                        "status": "oom",
                        "reason": oom_batch_sizes[bs],
                    }
                    records.append(rec)
                    group_records.append(rec)
                    continue

                trials = trial_buckets[bs]
                if not trials:
                    continue

                # Independent trial means (statistically independent repeats)
                trial_means_ms = [t["mean_ms"] for t in trials]
                trial_ips = [t["throughput_ips"] for t in trials]
                # Pooled per-iteration latencies (explicitly distinguished from trial-level repeats)
                pooled_iter_ms = [v for t in trials for v in t["latencies_ms"]]

                lat_trial_sum = summarize_samples(trial_means_ms, seed=seed)
                lat_iter_sum = summarize_samples(pooled_iter_ms, seed=seed)
                ips_sum = summarize_samples(trial_ips, seed=seed)
                peak_alloc = float(np.max([t["peak_memory_mb"] for t in trials]))
                peak_res = float(np.max([t["peak_reserved_mb"] for t in trials]))

                if bs == 1:
                    b1_throughput = ips_sum.mean

                e2e_mean = float(np.mean(e2e_buckets[bs])) if e2e_buckets[bs] else None
                amortized_ms = lat_trial_sum.mean / bs

                rec = {
                    "experiment": "exp_a_batch_scaling",
                    "model": model_name,
                    "model_family": loaded.spec.family,
                    "model_meta": model_meta,
                    "precision": precision,
                    "precision_mode": prep_info.precision_mode,
                    "batch_size": bs,
                    "device": str(device),
                    "status": "ok",
                    "num_trials": len(trials),
                    "timed_iters_per_trial": cfg.timed_iters,
                    "latency_ms_mean": lat_trial_sum.mean,
                    "latency_ms_median": lat_trial_sum.median,
                    "latency_ms_std": lat_trial_sum.std,
                    "latency_ms_ci95_low": lat_trial_sum.ci95_low,
                    "latency_ms_ci95_high": lat_trial_sum.ci95_high,
                    "latency_iter_p95_ms": lat_iter_sum.p95,
                    "latency_iter_p99_ms": lat_iter_sum.p99,
                    "latency_iter_n": lat_iter_sum.n_samples,
                    "quantile_warning": lat_iter_sum.quantile_warning,
                    "amortized_ms_per_image": amortized_ms,
                    "e2e_latency_ms_mean": e2e_mean,
                    "throughput_mean_ips": ips_sum.mean,
                    "throughput_median_ips": ips_sum.median,
                    "throughput_std_ips": ips_sum.std,
                    "throughput_ci95_low": ips_sum.ci95_low,
                    "throughput_ci95_high": ips_sum.ci95_high,
                    "peak_memory_mb": peak_alloc,
                    "peak_reserved_mb": peak_res,
                    "speedup_vs_b1": None,
                    "raw_trial_means_ms": trial_means_ms,
                    "raw_trial_ips": trial_ips,
                }
                records.append(rec)
                group_records.append(rec)

            # Populate relative speedup vs batch size 1
            if b1_throughput and b1_throughput > 0:
                for rec in group_records:
                    if rec["status"] == "ok":
                        rec["speedup_vs_b1"] = rec["throughput_mean_ips"] / b1_throughput

            saturation_summary[f"{model_name}__{precision}"] = _detect_saturation(group_records)
            backend.cleanup()

        del loaded
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "experiment": "exp_a_batch_scaling",
        "dataset_provenance": SyntheticDatasetMeta(seed=seed).__dict__,
        "tf32_state": tf32_state,
        "randomize_order": randomize_order,
        "saturation_analysis": saturation_summary,
        "records": records,
    }
