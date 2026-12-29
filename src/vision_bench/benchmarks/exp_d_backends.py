"""Experiment D: Multi-Backend Comparison (PyTorch Eager, ONNX Runtime, torch.compile, TensorRT)."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vision_bench.backends import (
    BackendUnavailableError,
    SilentFallbackError,
    create_backend,
)
from vision_bench.config import BackendComparisonConfig
from vision_bench.datasets.synthetic import SyntheticDatasetMeta, generate_synthetic_batch
from vision_bench.logging_utils import get_logger
from vision_bench.metrics.reliability import compare_logits_and_predictions
from vision_bench.metrics.stats import summarize_samples
from vision_bench.metrics.timing import (
    configure_tf32,
    cuda_sync,
    reset_peak_memory,
    set_deterministic_seed,
    time_inference_trial,
)
from vision_bench.models.registry import describe_model_metadata, load_model

logger = get_logger("benchmarks.exp_d")


def run_experiment_d(
    cfg: BackendComparisonConfig,
    device: torch.device,
    seed: int = 42,
    pretrained: bool = True,
    allow_tf32: bool = False,
    cache_dir: Path = Path("cache"),
) -> dict[str, Any]:
    """Compare inference backends on export/compile cost, cold start, steady latency, memory & parity."""
    set_deterministic_seed(seed)
    tf32_state = configure_tf32(allow_tf32)
    records: list[dict[str, Any]] = []

    backends_list = list(cfg.backends)
    if "pytorch_eager" not in backends_list:
        backends_list.insert(0, "pytorch_eager")

    for model_name in cfg.models:
        loaded = load_model(model_name, pretrained=pretrained, device="cpu")
        model_meta = describe_model_metadata(loaded)

        # Build shared deterministic reference batches per batch size
        ref_inputs: dict[int, torch.Tensor] = {
            bs: generate_synthetic_batch(bs, 3, cfg.input_size, cfg.input_size, seed=seed + bs)
            for bs in cfg.batch_sizes
        }

        # Collect PyTorch Eager FP32 golden logits per batch size for numerical parity checks
        ref_logits_by_bs: dict[int, np.ndarray] = {}
        eager_fp32 = create_backend("pytorch_eager")
        eager_fp32.prepare(
            loaded_model=loaded,
            sample_input=ref_inputs[cfg.batch_sizes[0]],
            device=device,
            precision="fp32",
            cache_dir=cache_dir,
        )
        for bs, inp in ref_inputs.items():
            ref_logits_by_bs[bs] = eager_fp32.infer_logits_fp32(inp.to(device)).numpy()
        eager_fp32.cleanup()

        # Track eager throughput per (precision, batch_size) for speedup calculation
        eager_ips_lookup: dict[tuple[str, int], float] = {}

        for precision in cfg.precisions:
            for backend_name in backends_list:
                backend = create_backend(backend_name)
                supported, reason = backend.check_support(device, precision)
                if not supported:
                    logger.info(
                        "Exp D skip backend=%s model=%s prec=%s: %s",
                        backend_name,
                        model_name,
                        precision,
                        reason,
                    )
                    for bs in cfg.batch_sizes:
                        records.append(
                            {
                                "experiment": "exp_d_backend_comparison",
                                "model": model_name,
                                "model_family": loaded.spec.family,
                                "backend": backend_name,
                                "precision": precision,
                                "batch_size": bs,
                                "device": str(device),
                                "status": "unsupported",
                                "reason": reason,
                            }
                        )
                    continue

                # Prepare backend on the first batch size (recording export/compile/init/cold-start)
                try:
                    reset_peak_memory(device)
                    prep_info = backend.prepare(
                        loaded_model=loaded,
                        sample_input=ref_inputs[cfg.batch_sizes[0]],
                        device=device,
                        precision=precision,
                        cache_dir=cache_dir,
                        strict_no_cpu_fallback=cfg.strict_no_cpu_fallback,
                    )
                except (BackendUnavailableError, SilentFallbackError) as exc:
                    logger.warning(
                        "Exp D backend=%s failed prepare for %s/%s: %s",
                        backend_name,
                        model_name,
                        precision,
                        exc,
                    )
                    for bs in cfg.batch_sizes:
                        records.append(
                            {
                                "experiment": "exp_d_backend_comparison",
                                "model": model_name,
                                "model_family": loaded.spec.family,
                                "backend": backend_name,
                                "precision": precision,
                                "batch_size": bs,
                                "device": str(device),
                                "status": "unsupported",
                                "reason": str(exc),
                            }
                        )
                    backend.cleanup()
                    continue

                for bs in cfg.batch_sizes:
                    x_dev = ref_inputs[bs].to(device)
                    cuda_sync(device)

                    # Numerical deviation relative to PyTorch Eager FP32
                    cand_logits = backend.infer_logits_fp32(x_dev).numpy()
                    num_rel = compare_logits_and_predictions(
                        ref_logits=ref_logits_by_bs[bs],
                        cand_logits=cand_logits,
                        labels=None,
                        is_real_dataset=False,
                    )

                    trial_means: list[float] = []
                    trial_ips: list[float] = []
                    pooled_iters: list[float] = []
                    peak_mem = 0.0

                    for trial_idx in range(cfg.num_trials):
                        reset_peak_memory(device)
                        trial = time_inference_trial(
                            fn=lambda _b=backend, _x=x_dev: _b.infer_device(_x),
                            warmup_iters=cfg.warmup_iters if trial_idx == 0 else max(2, cfg.warmup_iters // 3),
                            timed_iters=cfg.timed_iters,
                            device=device,
                            trial_index=trial_idx,
                        )
                        trial_means.append(trial.mean_ms)
                        trial_ips.append(bs / (trial.mean_ms / 1000.0))
                        pooled_iters.extend(trial.latencies_ms)
                        peak_mem = max(peak_mem, trial.peak_memory_mb)

                    lat_sum = summarize_samples(trial_means, seed=seed)
                    iter_sum = summarize_samples(pooled_iters, seed=seed)
                    ips_sum = summarize_samples(trial_ips, seed=seed)

                    if backend_name == "pytorch_eager":
                        eager_ips_lookup[(precision, bs)] = ips_sum.mean

                    base_ips = eager_ips_lookup.get((precision, bs))
                    speedup = (ips_sum.mean / base_ips) if base_ips and base_ips > 0 else None

                    records.append(
                        {
                            "experiment": "exp_d_backend_comparison",
                            "model": model_name,
                            "model_family": loaded.spec.family,
                            "model_meta": model_meta,
                            "backend": backend_name,
                            "actual_provider": prep_info.actual_provider,
                            "precision": precision,
                            "precision_mode": prep_info.precision_mode,
                            "batch_size": bs,
                            "device": str(device),
                            "status": "ok",
                            "export_or_compile_ms": prep_info.export_or_compile_ms,
                            "init_ms": prep_info.init_ms,
                            "cold_start_ms": prep_info.cold_start_ms,
                            "steady_latency_ms_mean": lat_sum.mean,
                            "steady_latency_ms_median": lat_sum.median,
                            "steady_latency_ms_std": lat_sum.std,
                            "steady_latency_ms_ci95_low": lat_sum.ci95_low,
                            "steady_latency_ms_ci95_high": lat_sum.ci95_high,
                            "steady_latency_iter_p95_ms": iter_sum.p95,
                            "steady_latency_iter_p99_ms": iter_sum.p99,
                            "throughput_mean_ips": ips_sum.mean,
                            "throughput_std_ips": ips_sum.std,
                            "throughput_ci95_low": ips_sum.ci95_low,
                            "throughput_ci95_high": ips_sum.ci95_high,
                            "speedup_vs_eager": speedup,
                            "peak_memory_mb": peak_mem,
                            "numerical_deviation": {
                                "logit_mae": num_rel.logit_mae,
                                "logit_max_abs_error": num_rel.logit_max_abs_error,
                                "cosine_similarity_mean": num_rel.cosine_similarity_mean,
                                "kl_divergence_mean": num_rel.kl_divergence_mean,
                                "top1_agreement": num_rel.top1_agreement,
                            },
                            "notes": prep_info.notes,
                            "raw_trial_means_ms": trial_means,
                            "raw_trial_ips": trial_ips,
                        }
                    )
                    del x_dev

                backend.cleanup()

        del loaded, ref_inputs
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "experiment": "exp_d_backend_comparison",
        "dataset_provenance": SyntheticDatasetMeta(seed=seed).__dict__,
        "tf32_state": tf32_state,
        "records": records,
    }
