"""Reproducible device control, CUDA Event timing, and peak memory measurement."""

from __future__ import annotations

import gc
import os
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import psutil
import torch


@dataclass
class TrialTiming:
    """Timing and memory output of a single independent benchmark trial."""

    trial_index: int
    latencies_ms: list[float]
    mean_ms: float
    median_ms: float
    std_ms: float
    peak_memory_mb: float
    peak_reserved_mb: float


def set_deterministic_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch RNG seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve requested device string into a validated torch.device."""
    req = device.lower().strip()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False.")
        return torch.device(req)
    if req == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device specification: '{device}'")


def configure_tf32(allow_tf32: bool) -> dict[str, Any]:
    """Explicitly configure TF32 matmul/cuDNN flags and return the applied state."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
        return {
            "tf32_matmul_allowed": bool(torch.backends.cuda.matmul.allow_tf32),
            "tf32_cudnn_allowed": bool(torch.backends.cudnn.allow_tf32),
            "float32_matmul_precision": "high" if allow_tf32 else "highest",
        }
    return {
        "tf32_matmul_allowed": False,
        "tf32_cudnn_allowed": False,
        "float32_matmul_precision": "cpu_fp32",
    }


def cuda_sync(device: torch.device) -> None:
    """Synchronize CUDA stream when executing on a GPU device."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak_memory(device: torch.device) -> float:
    """Reset CUDA peak memory counters (or return baseline RSS MB on CPU)."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        return torch.cuda.memory_allocated(device) / (1024**2)
    proc = psutil.Process(os.getpid())
    return proc.memory_info().rss / (1024**2)


def get_peak_memory_mb(device: torch.device) -> tuple[float, float]:
    """Return (peak_allocated_mb, peak_reserved_mb) on CUDA, or (rss_mb, rss_mb) on CPU."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        alloc = torch.cuda.max_memory_allocated(device) / (1024**2)
        reserved = torch.cuda.max_memory_reserved(device) / (1024**2)
        return float(alloc), float(reserved)
    proc = psutil.Process(os.getpid())
    rss = proc.memory_info().rss / (1024**2)
    return float(rss), float(rss)


def time_inference_trial(
    fn: Callable[[], Any],
    warmup_iters: int,
    timed_iters: int,
    device: torch.device,
    trial_index: int = 0,
) -> TrialTiming:
    """Execute warmup + timed iterations using CUDA Events (GPU) or perf_counter (CPU)."""
    with torch.inference_mode():
        for _ in range(max(0, warmup_iters)):
            fn()
        cuda_sync(device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        latencies_ms: list[float] = []
        if device.type == "cuda":
            start_events = [torch.cuda.Event(enable_timing=True) for _ in range(timed_iters)]
            end_events = [torch.cuda.Event(enable_timing=True) for _ in range(timed_iters)]
            for i in range(timed_iters):
                start_events[i].record()
                fn()
                end_events[i].record()
            torch.cuda.synchronize(device)
            for i in range(timed_iters):
                latencies_ms.append(float(start_events[i].elapsed_time(end_events[i])))
        else:
            for _ in range(timed_iters):
                t0 = time.perf_counter()
                fn()
                t1 = time.perf_counter()
                latencies_ms.append((t1 - t0) * 1000.0)

        peak_alloc_mb, peak_reserved_mb = get_peak_memory_mb(device)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return TrialTiming(
        trial_index=trial_index,
        latencies_ms=latencies_ms,
        mean_ms=float(np.mean(arr)),
        median_ms=float(np.median(arr)),
        std_ms=float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        peak_memory_mb=peak_alloc_mb,
        peak_reserved_mb=peak_reserved_mb,
    )
