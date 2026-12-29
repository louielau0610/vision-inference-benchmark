"""Experiment B: Precision vs Reliability and Confidence-Margin Flip Analysis."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from vision_bench.backends.base import BackendUnavailableError
from vision_bench.backends.pytorch_eager import PyTorchEagerBackend
from vision_bench.config import PrecisionReliabilityConfig
from vision_bench.datasets.imagenette import (
    ImagenetteDataset,
    ensure_imagenette,
    verify_imagenette_mapping,
)
from vision_bench.datasets.synthetic import generate_synthetic_batch
from vision_bench.logging_utils import get_logger
from vision_bench.metrics.reliability import compare_logits_and_predictions
from vision_bench.metrics.timing import (
    configure_tf32,
    cuda_sync,
    reset_peak_memory,
    set_deterministic_seed,
)
from vision_bench.models.registry import describe_model_metadata, load_model

logger = get_logger("benchmarks.exp_b")


def _collect_all_logits(
    backend: PyTorchEagerBackend,
    batch_iter_fn: Any,
    device: torch.device,
) -> tuple[np.ndarray, list[int], int, float, float]:
    """Stream ordered batches (including final incomplete batch) without hoarding full dataset in RAM."""
    reset_peak_memory(device)
    outputs: list[np.ndarray] = []
    labels_out: list[int] = []
    last_batch_size = 0
    total_infer_ms = 0.0
    warmed = False

    with torch.inference_mode():
        for x_batch, y_batch in batch_iter_fn():
            last_batch_size = int(x_batch.shape[0])
            if not warmed:
                _ = backend.infer_device(x_batch[:1].to(device))
                cuda_sync(device)
                warmed = True

            t0 = time.perf_counter()
            out = backend.infer_device(x_batch.to(device))
            cuda_sync(device)
            total_infer_ms += (time.perf_counter() - t0) * 1000.0

            outputs.append(out.detach().to(device="cpu", dtype=torch.float32).numpy())
            if y_batch is not None:
                labels_out.extend(y_batch.tolist())

    peak_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else 0.0
    )
    return np.concatenate(outputs, axis=0), labels_out, last_batch_size, total_infer_ms, float(peak_mb)


def run_experiment_b(
    cfg: PrecisionReliabilityConfig,
    device: torch.device,
    data_dir: Path,
    seed: int = 42,
    pretrained: bool = True,
    allow_tf32: bool = False,
    cache_dir: Path = Path("cache"),
) -> dict[str, Any]:
    """Run Experiment B: paired FP32 vs low-precision reliability & confidence margin analysis."""
    set_deterministic_seed(seed)
    # Reference FP32 MUST always run with deterministic strict FP32 (tf32=False)!
    ref_tf32_state = configure_tf32(False)
    records: list[dict[str, Any]] = []

    is_real = cfg.dataset.lower() == "imagenette"
    imagenette_root: Path | None = None
    if is_real:
        imagenette_root = ensure_imagenette(data_dir, download=True)

    for model_name in cfg.models:
        loaded = load_model(model_name, pretrained=pretrained, device="cpu")
        model_meta = describe_model_metadata(loaded)

        # Build memory-safe deterministic batch iterator (preserving incomplete final batch!)
        if is_real and imagenette_root is not None:
            verify_imagenette_mapping(loaded.categories)
            ds = ImagenetteDataset(
                root=imagenette_root,
                transform=loaded.preprocess_pil,
                split="val",
                max_samples=cfg.max_samples,
                seed=seed,
            )
            num_samples = len(ds)
            sample_one = ds[0][0].unsqueeze(0)

            def _make_iter(_ds: ImagenetteDataset = ds, _bs: int = cfg.batch_size) -> Any:
                loader = DataLoader(_ds, batch_size=_bs, shuffle=False, drop_last=False)
                for x_b, y_b, _ in loader:
                    yield x_b, y_b
        else:
            # Synthetic fallback (strictly marked is_real_dataset=False, accuracy=None!)
            num_samples = cfg.max_samples
            full_x = generate_synthetic_batch(
                num_samples,
                3,
                loaded.spec.input_size,
                loaded.spec.input_size,
                seed=seed,
            )
            sample_one = full_x[:1]

            def _make_iter(_fx: torch.Tensor = full_x, _bs: int = cfg.batch_size) -> Any:
                for start in range(0, _fx.shape[0], _bs):
                    yield _fx[start : start + _bs], None

        # Step 1: Run strict FP32 reference (TF32 explicitly disabled)
        configure_tf32(False)
        ref_backend = PyTorchEagerBackend()
        ref_prep = ref_backend.prepare(
            loaded_model=loaded,
            sample_input=sample_one,
            device=device,
            precision="fp32",
            cache_dir=cache_dir,
        )
        ref_logits, labels_list, last_batch_size, ref_ms, ref_mem = _collect_all_logits(
            ref_backend, _make_iter, device
        )
        ref_backend.cleanup()
        labels_arr: np.ndarray | None = (
            np.asarray(labels_list, dtype=np.int64) if is_real and labels_list else None
        )

        logger.info(
            "Exp B model=%s dataset=%s (is_real=%s) samples=%d last_batch=%d",
            model_name,
            cfg.dataset,
            is_real,
            num_samples,
            last_batch_size,
        )

        # Build candidate evaluation list: always include strict fp32 self-check,
        # optional fp32_tf32 on CUDA, plus configured precisions.
        eval_entries: list[tuple[str, str, bool]] = []
        for prec in cfg.precisions:
            if prec == "fp32_tf32":
                eval_entries.append(("fp32_tf32", "fp32", True))
            else:
                eval_entries.append((prec, prec, False))

        # Automatically include fp32_tf32 on Ampere/Ada GPUs if not already listed
        if device.type == "cuda" and not any(lbl == "fp32_tf32" for lbl, _, _ in eval_entries):
            props = torch.cuda.get_device_properties(device)
            if props.major >= 8:
                eval_entries.insert(1, ("fp32_tf32", "fp32", True))

        for label_name, prec_key, use_tf32 in eval_entries:
            cand_backend = PyTorchEagerBackend()
            supported, reason = cand_backend.check_support(device, prec_key)
            if not supported:
                records.append(
                    {
                        "experiment": "exp_b_precision_reliability",
                        "model": model_name,
                        "model_family": loaded.spec.family,
                        "precision": label_name,
                        "tf32_enabled": use_tf32,
                        "device": str(device),
                        "dataset": cfg.dataset,
                        "is_real_dataset": is_real,
                        "status": "unsupported",
                        "reason": reason,
                    }
                )
                continue

            tf32_applied = configure_tf32(use_tf32)
            try:
                if label_name == "fp32" and not use_tf32:
                    cand_logits, cand_ms, cand_mem = ref_logits, ref_ms, ref_mem
                    prec_mode = ref_prep.precision_mode
                else:
                    prep = cand_backend.prepare(
                        loaded_model=loaded,
                        sample_input=sample_one,
                        device=device,
                        precision=prec_key,
                        cache_dir=cache_dir,
                    )
                    prec_mode = prep.precision_mode
                    cand_logits, _, _, cand_ms, cand_mem = _collect_all_logits(
                        cand_backend, _make_iter, device
                    )
                    cand_backend.cleanup()
            except BackendUnavailableError as exc:
                records.append(
                    {
                        "experiment": "exp_b_precision_reliability",
                        "model": model_name,
                        "precision": label_name,
                        "status": "unsupported",
                        "reason": str(exc),
                    }
                )
                continue

            rel = compare_logits_and_predictions(
                ref_logits=ref_logits,
                cand_logits=cand_logits,
                labels=labels_arr,
                is_real_dataset=is_real,
                confidence_bins=cfg.confidence_bins,
            )
            records.append(
                {
                    "experiment": "exp_b_precision_reliability",
                    "model": model_name,
                    "model_family": loaded.spec.family,
                    "model_meta": model_meta,
                    "precision": label_name,
                    "precision_mode": prec_mode,
                    "tf32_enabled": bool(tf32_applied["tf32_matmul_allowed"]),
                    "device": str(device),
                    "dataset": cfg.dataset,
                    "is_real_dataset": is_real,
                    "num_samples": num_samples,
                    "batch_size": cfg.batch_size,
                    "last_batch_size": last_batch_size,
                    "status": "ok",
                    "eval_elapsed_ms": cand_ms,
                    "eval_throughput_ips": num_samples / (cand_ms / 1000.0),
                    "peak_memory_mb": cand_mem,
                    "reliability": rel.to_dict(),
                }
            )

        configure_tf32(allow_tf32)
        del loaded
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "experiment": "exp_b_precision_reliability",
        "reference_precision": "fp32 (strict IEEE FP32, TF32=False)",
        "reference_tf32_state": ref_tf32_state,
        "dataset": cfg.dataset,
        "is_real_dataset": is_real,
        "records": records,
    }
