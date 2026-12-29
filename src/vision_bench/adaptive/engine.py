"""Real online adaptive precision inference engine with FP32 reference weight isolation."""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from vision_bench.adaptive.signals import compute_confidence_signal_torch
from vision_bench.backends.base import get_precision_spec
from vision_bench.metrics.timing import configure_tf32, cuda_sync, get_peak_memory_mb
from vision_bench.models.registry import LoadedModel


@dataclass
class AdaptiveBatchOutput:
    """Output and optional stage-level telemetry for one online adaptive batch execution."""

    logits: torch.Tensor
    batch_size: int
    fallback_count: int
    fallback_indices: list[int]
    low_precision_ms: float = 0.0
    confidence_ms: float = 0.0
    select_gather_ms: float = 0.0
    fp32_fallback_ms: float = 0.0
    scatter_ms: float = 0.0
    total_ms: float = 0.0


@dataclass
class AdaptiveDatasetTiming:
    """Measured end-to-end execution statistics over a full dataset pass."""

    total_samples: int
    batch_size: int
    num_batches: int
    last_batch_size: int
    total_fallback_samples: int
    fallback_rate: float
    zero_fallback_batches: int
    partial_fallback_batches: int
    full_fallback_batches: int
    fallback_batch_sizes: list[int]
    total_ms: float
    low_precision_ms: float
    confidence_ms: float
    select_gather_ms: float
    fp32_fallback_ms: float
    scatter_ms: float
    throughput_ips: float
    per_batch_latencies_ms: list[float]
    peak_memory_mb: float
    peak_reserved_mb: float
    model_copy_overhead_mb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AdaptivePrecisionEngine:
    """Real executing two-stage adaptive precision inference system.

    Weight Isolation Guarantee:
    - Under AMP policies (`fp16_amp`, `bf16_amp`), the model retains original master FP32 weights,
      so FP32 fallback runs directly on untouched FP32 weights with autocast disabled (0 extra model copy VRAM).
    - Under weight-cast policies (`fp16_cast`, `bf16_cast`), an independent deep copy of the
      original FP32 weights is kept alongside the cast low-precision model. Truncated FP16/BF16
      weights are NEVER cast back to FP32 for fallback!
    """

    def __init__(
        self,
        loaded_model: LoadedModel,
        device: torch.device,
        low_precision: str = "fp16_amp",
        signal: str = "margin",
        threshold: float = 0.10,
        policy_mode: str = "adaptive",  # "fp32_only", "static_low", "adaptive"
    ) -> None:
        self.loaded_model = loaded_model
        self.device = device
        self.low_precision = low_precision
        self.signal = signal
        self.threshold = float(threshold)
        self.policy_mode = policy_mode

        spec = get_precision_spec(low_precision)
        self.precision_mode = spec.mode

        # Strict IEEE FP32 reference weights (TF32 disabled!)
        configure_tf32(False)

        base_mem_before = (
            torch.cuda.memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
        )
        self.fp32_model: nn.Module = copy.deepcopy(loaded_model.model).eval().to(
            device=device, dtype=torch.float32
        )
        for p in self.fp32_model.parameters():
            p.requires_grad_(False)
        mem_after_fp32 = (
            torch.cuda.memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
        )

        self.low_model: nn.Module
        if spec.mode == "weight_cast":
            cast_dtype = torch.float16 if spec.name == "fp16_cast" else torch.bfloat16
            self.low_model = copy.deepcopy(loaded_model.model).eval().to(
                device=device, dtype=cast_dtype
            )
            for p in self.low_model.parameters():
                p.requires_grad_(False)
        else:
            # AMP uses the exact FP32 master weights via autocast
            self.low_model = self.fp32_model

        mem_after_both = (
            torch.cuda.memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
        )
        self.fp32_model_mb = max(0.0, mem_after_fp32 - base_mem_before)
        self.model_copy_overhead_mb = max(0.0, mem_after_both - mem_after_fp32)

    def set_policy(self, policy_mode: str, signal: str | None = None, threshold: float | None = None) -> None:
        """Update active policy/threshold in-place without reloading GPU weights."""
        self.policy_mode = policy_mode
        if signal is not None:
            self.signal = signal
        if threshold is not None:
            self.threshold = float(threshold)

    def _forward_fp32(self, x: torch.Tensor) -> torch.Tensor:
        if self.device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", enabled=False):
                return self.fp32_model(x.to(dtype=torch.float32))
        return self.fp32_model(x.to(dtype=torch.float32))

    def _forward_low(self, x: torch.Tensor) -> torch.Tensor:
        if self.low_precision == "fp32":
            return self._forward_fp32(x)
        if self.low_precision == "fp16_amp" and self.device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                return self.low_model(x)
        if self.low_precision == "bf16_amp":
            amp_dev = "cuda" if self.device.type == "cuda" else "cpu"
            with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16):
                return self.low_model(x)
        if self.low_precision == "fp16_cast":
            return self.low_model(x.to(torch.float16))
        if self.low_precision == "bf16_cast":
            return self.low_model(x.to(torch.bfloat16))
        raise ValueError(f"Unsupported low_precision '{self.low_precision}'")

    def _timed_call(self, fn: Any) -> tuple[Any, float]:
        if self.device.type == "cuda":
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            out = fn()
            e1.record()
            torch.cuda.synchronize(self.device)
            return out, float(e0.elapsed_time(e1))
        t0 = time.perf_counter()
        out = fn()
        return out, (time.perf_counter() - t0) * 1000.0

    @torch.inference_mode()
    def infer_batch(
        self,
        x_dev: torch.Tensor,
        measure_breakdown: bool = False,
    ) -> AdaptiveBatchOutput:
        """Execute one batch under the configured policy, preserving exact sample ordering."""
        bs = int(x_dev.shape[0])
        if bs == 0:
            raise ValueError("Empty batch passed to AdaptivePrecisionEngine.infer_batch")

        if self.policy_mode == "fp32_only":
            if measure_breakdown:
                out, dt = self._timed_call(lambda: self._forward_fp32(x_dev))
                return AdaptiveBatchOutput(
                    logits=out.float(),
                    batch_size=bs,
                    fallback_count=bs,
                    fallback_indices=list(range(bs)),
                    fp32_fallback_ms=dt,
                    total_ms=dt,
                )
            out = self._forward_fp32(x_dev)
            return AdaptiveBatchOutput(
                logits=out.float(),
                batch_size=bs,
                fallback_count=bs,
                fallback_indices=list(range(bs)),
            )

        if self.policy_mode == "static_low":
            if measure_breakdown:
                out, dt = self._timed_call(lambda: self._forward_low(x_dev))
                return AdaptiveBatchOutput(
                    logits=out.float(),
                    batch_size=bs,
                    fallback_count=0,
                    fallback_indices=[],
                    low_precision_ms=dt,
                    total_ms=dt,
                )
            out = self._forward_low(x_dev)
            return AdaptiveBatchOutput(
                logits=out.float(),
                batch_size=bs,
                fallback_count=0,
                fallback_indices=[],
            )

        # Online adaptive precision pipeline:
        # 1) Low-precision pass -> 2) Observable confidence -> 3) Select uncertain ->
        # 4) Gather micro-batch -> 5) Original-weight FP32 fallback -> 6) Scatter to exact input order
        if not measure_breakdown:
            low_logits = self._forward_low(x_dev)
            scores = compute_confidence_signal_torch(low_logits, signal=self.signal)
            uncertain_idx = torch.nonzero(scores < self.threshold, as_tuple=False).squeeze(-1)
            k = int(uncertain_idx.numel())

            if k == 0:
                return AdaptiveBatchOutput(
                    logits=low_logits.float(),
                    batch_size=bs,
                    fallback_count=0,
                    fallback_indices=[],
                )
            if k == bs:
                fp32_logits = self._forward_fp32(x_dev)
                return AdaptiveBatchOutput(
                    logits=fp32_logits.float(),
                    batch_size=bs,
                    fallback_count=bs,
                    fallback_indices=list(range(bs)),
                )

            x_sub = x_dev.index_select(0, uncertain_idx)
            fp32_sub = self._forward_fp32(x_sub).float()
            out = low_logits.float().clone()
            out.index_copy_(0, uncertain_idx, fp32_sub)
            return AdaptiveBatchOutput(
                logits=out,
                batch_size=bs,
                fallback_count=k,
                fallback_indices=uncertain_idx.detach().cpu().tolist(),
            )

        # Stage-by-stage breakdown mode
        t_all0 = time.perf_counter()
        low_logits, low_ms = self._timed_call(lambda: self._forward_low(x_dev))
        scores, conf_ms = self._timed_call(
            lambda: compute_confidence_signal_torch(low_logits, signal=self.signal)
        )

        t_sel0 = time.perf_counter()
        uncertain_idx = torch.nonzero(scores < self.threshold, as_tuple=False).squeeze(-1)
        k = int(uncertain_idx.numel())
        x_sub = x_dev.index_select(0, uncertain_idx) if 0 < k < bs else None
        cuda_sync(self.device)
        sel_ms = (time.perf_counter() - t_sel0) * 1000.0

        fp32_ms = 0.0
        scatter_ms = 0.0
        if k == 0:
            out = low_logits.float()
            fb_indices: list[int] = []
        elif k == bs:
            out, fp32_ms = self._timed_call(lambda: self._forward_fp32(x_dev))
            out = out.float()
            fb_indices = list(range(bs))
        else:
            assert x_sub is not None
            fp32_sub, fp32_ms = self._timed_call(lambda: self._forward_fp32(x_sub))

            def _scatter() -> torch.Tensor:
                buf = low_logits.float().clone()
                buf.index_copy_(0, uncertain_idx, fp32_sub.float())
                return buf

            out, scatter_ms = self._timed_call(_scatter)
            fb_indices = uncertain_idx.detach().cpu().tolist()

        cuda_sync(self.device)
        total_ms = (time.perf_counter() - t_all0) * 1000.0
        return AdaptiveBatchOutput(
            logits=out,
            batch_size=bs,
            fallback_count=k,
            fallback_indices=fb_indices,
            low_precision_ms=low_ms,
            confidence_ms=conf_ms,
            select_gather_ms=sel_ms,
            fp32_fallback_ms=fp32_ms,
            scatter_ms=scatter_ms,
            total_ms=total_ms,
        )

    @torch.inference_mode()
    def run_batches_timed(
        self,
        batches_dev: list[torch.Tensor],
        measure_breakdown: bool = False,
        return_logits: bool = False,
    ) -> tuple[AdaptiveDatasetTiming, np.ndarray | None]:
        """Run a full sequence of pre-staged batches (including incomplete final batch) with real timing."""
        if not batches_dev:
            raise ValueError("batches_dev cannot be empty")

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

        per_batch_ms: list[float] = []
        fb_sizes: list[int] = []
        zero_b = partial_b = full_b = 0
        total_fb = total_samples = 0
        sum_low = sum_conf = sum_sel = sum_fp32 = sum_scat = 0.0
        logits_parts: list[np.ndarray] = []

        t_pass0 = time.perf_counter()
        for batch in batches_dev:
            bs = int(batch.shape[0])
            total_samples += bs

            if measure_breakdown:
                res = self.infer_batch(batch, measure_breakdown=True)
                b_ms = res.total_ms
                sum_low += res.low_precision_ms
                sum_conf += res.confidence_ms
                sum_sel += res.select_gather_ms
                sum_fp32 += res.fp32_fallback_ms
                sum_scat += res.scatter_ms
            else:
                if self.device.type == "cuda":
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    res = self.infer_batch(batch, measure_breakdown=False)
                    e1.record()
                    torch.cuda.synchronize(self.device)
                    b_ms = float(e0.elapsed_time(e1))
                else:
                    tb0 = time.perf_counter()
                    res = self.infer_batch(batch, measure_breakdown=False)
                    b_ms = (time.perf_counter() - tb0) * 1000.0

            per_batch_ms.append(b_ms)
            k = res.fallback_count
            total_fb += k
            if k == 0:
                zero_b += 1
            elif k == bs:
                full_b += 1
                fb_sizes.append(k)
            else:
                partial_b += 1
                fb_sizes.append(k)

            if return_logits:
                logits_parts.append(res.logits.detach().cpu().numpy())

        cuda_sync(self.device)
        # In non-breakdown mode use sum of synchronized per-batch GPU events; in breakdown use wall pass
        total_ms = (
            float(np.sum(per_batch_ms))
            if not measure_breakdown
            else (time.perf_counter() - t_pass0) * 1000.0
        )
        peak_alloc, peak_res = get_peak_memory_mb(self.device)

        timing = AdaptiveDatasetTiming(
            total_samples=total_samples,
            batch_size=int(batches_dev[0].shape[0]),
            num_batches=len(batches_dev),
            last_batch_size=int(batches_dev[-1].shape[0]),
            total_fallback_samples=total_fb,
            fallback_rate=(total_fb / total_samples) if total_samples > 0 else 0.0,
            zero_fallback_batches=zero_b,
            partial_fallback_batches=partial_b,
            full_fallback_batches=full_b,
            fallback_batch_sizes=fb_sizes,
            total_ms=total_ms,
            low_precision_ms=sum_low,
            confidence_ms=sum_conf,
            select_gather_ms=sum_sel,
            fp32_fallback_ms=sum_fp32,
            scatter_ms=sum_scat,
            throughput_ips=(total_samples / (total_ms / 1000.0)) if total_ms > 0 else 0.0,
            per_batch_latencies_ms=per_batch_ms,
            peak_memory_mb=peak_alloc,
            peak_reserved_mb=peak_res,
            model_copy_overhead_mb=self.model_copy_overhead_mb,
        )
        all_logits = np.concatenate(logits_parts, axis=0) if return_logits else None
        return timing, all_logits

    def cleanup(self) -> None:
        self.low_model = None  # type: ignore[assignment]
        self.fp32_model = None  # type: ignore[assignment]
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
