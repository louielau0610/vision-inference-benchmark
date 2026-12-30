"""Randomized paired measurement of GPU telemetry collection overhead."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from vision_bench.metrics.stats import paired_difference_ci
from vision_bench.metrics.timing import cuda_sync
from vision_bench.telemetry.backends import TelemetryBackend
from vision_bench.telemetry.collector import TelemetryCollector
from vision_bench.telemetry.schema import TelemetryOverheadReport


def measure_telemetry_overhead(
    workload_fn: Callable[[], Any],
    backend_factory: Callable[[], TelemetryBackend],
    device: torch.device,
    *,
    interval_ms: float = 100.0,
    num_pairs: int = 10,
    warmup_iters: int = 2,
    seed: int = 42,
) -> TelemetryOverheadReport:
    """Run a randomized paired A/B test comparing telemetry enabled vs. disabled.

    Never assumes telemetry overhead is negligible; reports paired latency delta,
    relative percentage overhead, and percentile bootstrap 95% confidence intervals.
    """
    if num_pairs < 1:
        raise ValueError(f"num_pairs must be >= 1, got {num_pairs}")

    rng = random.Random(seed)
    for _ in range(max(0, warmup_iters)):
        workload_fn()
    cuda_sync(device)

    disabled_ms: list[float] = []
    enabled_ms: list[float] = []
    pair_order: list[list[str]] = []
    total_samples = 0
    total_duration_s = 0.0
    backend_name = "unknown"

    def _time_pass() -> float:
        cuda_sync(device)
        t0 = time.perf_counter()
        workload_fn()
        cuda_sync(device)
        return (time.perf_counter() - t0) * 1000.0

    for _ in range(num_pairs):
        order = ["disabled", "enabled"]
        rng.shuffle(order)
        pair_order.append(order)

        pair_vals: dict[str, float] = {}
        for mode in order:
            if mode == "disabled":
                pair_vals["disabled"] = _time_pass()
            else:
                backend = backend_factory()
                backend_name = backend.name
                collector = TelemetryCollector(backend=backend, interval_ms=interval_ms)
                with collector:
                    pair_vals["enabled"] = _time_pass()
                summary = collector.summarize_session()
                total_samples += summary.num_samples
                total_duration_s += summary.duration_s

        disabled_ms.append(pair_vals["disabled"])
        enabled_ms.append(pair_vals["enabled"])

    dis_arr = np.asarray(disabled_ms, dtype=np.float64)
    ena_arr = np.asarray(enabled_ms, dtype=np.float64)
    paired = paired_difference_ci(disabled_ms, enabled_ms, seed=seed)

    # Consistent ratio-of-means estimator for both point estimate and paired bootstrap CI:
    # point = (mean(enabled) / mean(disabled) - 1) * 100%, resampling (enabled_i, disabled_i) jointly.
    dis_mean = float(np.mean(dis_arr))
    ena_mean = float(np.mean(ena_arr))
    rel_mean = ((ena_mean / dis_mean) - 1.0) * 100.0 if dis_mean > 1e-12 else 0.0
    if len(dis_arr) >= 2 and dis_mean > 1e-12:
        boot_rng = np.random.default_rng(seed)
        n_resamples = 2000
        boot_idx = boot_rng.integers(0, len(dis_arr), size=(n_resamples, len(dis_arr)))
        dis_boot_means = np.mean(dis_arr[boot_idx], axis=1)
        ena_boot_means = np.mean(ena_arr[boot_idx], axis=1)
        boot_rel_pct = ((ena_boot_means / np.maximum(dis_boot_means, 1e-12)) - 1.0) * 100.0
        rel_ci_low: float | None = float(np.quantile(boot_rel_pct, 0.025))
        rel_ci_high: float | None = float(np.quantile(boot_rel_pct, 0.975))
    else:
        rel_ci_low = None
        rel_ci_high = None
    eff_hz = (total_samples / total_duration_s) if total_duration_s > 1e-9 else 0.0

    return TelemetryOverheadReport(
        backend_name=backend_name,
        interval_ms=interval_ms,
        num_pairs=num_pairs,
        seed=seed,
        disabled_mean_ms=dis_mean,
        disabled_std_ms=float(np.std(dis_arr, ddof=1)) if len(dis_arr) > 1 else 0.0,
        enabled_mean_ms=ena_mean,
        enabled_std_ms=float(np.std(ena_arr, ddof=1)) if len(ena_arr) > 1 else 0.0,
        paired_diff_ms_mean=float(paired["mean_diff"] or 0.0),
        paired_diff_ms_ci95_low=paired["ci95_low"],
        paired_diff_ms_ci95_high=paired["ci95_high"],
        relative_overhead_pct=rel_mean,
        relative_overhead_ci95_low_pct=rel_ci_low,
        relative_overhead_ci95_high_pct=rel_ci_high,
        effective_sampling_hz=eff_hz,
        total_telemetry_samples=total_samples,
        pair_order=pair_order,
        raw_disabled_ms=disabled_ms,
        raw_enabled_ms=enabled_ms,
        estimator="ratio_of_means_paired_bootstrap",
    )
