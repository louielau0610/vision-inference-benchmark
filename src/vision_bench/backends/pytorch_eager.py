"""P0 Inference Backend: PyTorch Eager with explicit AMP, weight-cast, and INT8 modes."""

from __future__ import annotations

import copy
import time
import warnings
from pathlib import Path

import torch
import torch.nn as nn

from vision_bench.backends.base import (
    BackendPrepareInfo,
    BackendUnavailableError,
    InferenceBackend,
    get_precision_spec,
)
from vision_bench.metrics.timing import cuda_sync
from vision_bench.models.registry import LoadedModel


def _cuda_supports_bf16(device: torch.device) -> bool:
    if device.type != "cuda":
        return True  # Modern x86/ARM CPUs support PyTorch bfloat16 software/AMX/AVX512 kernels
    try:
        return bool(torch.cuda.is_bf16_supported())
    except Exception:
        props = torch.cuda.get_device_properties(device)
        return props.major >= 8


class PyTorchEagerBackend(InferenceBackend):
    """Standard PyTorch eager-mode execution with strict eval() and inference_mode()."""

    name = "pytorch_eager"

    def __init__(self, channels_last: bool = False) -> None:
        self.channels_last = channels_last
        self._model: nn.Module | None = None
        self._device: torch.device = torch.device("cpu")
        self._precision: str = "fp32"
        self._model_family: str = "cnn"

    def check_support(self, device: torch.device, precision: str) -> tuple[bool, str]:
        spec = get_precision_spec(precision)
        if spec.name == "int8_dynamic":
            if device.type != "cpu":
                return False, "PyTorch dynamic INT8 quantization is CPU-only (unsupported on CUDA)"
            return True, "ok"
        if spec.requires_cuda and device.type != "cuda":
            return False, f"Precision '{precision}' requires CUDA device; got {device.type}"
        if spec.requires_bf16_hw and device.type == "cuda" and not _cuda_supports_bf16(device):
            return False, "GPU does not natively support BF16 (requires Ampere SM >= 8.0)"
        return True, "ok"

    def prepare(
        self,
        loaded_model: LoadedModel,
        sample_input: torch.Tensor,
        device: torch.device,
        precision: str,
        cache_dir: Path,
        strict_no_cpu_fallback: bool = True,
    ) -> BackendPrepareInfo:
        supported, reason = self.check_support(device, precision)
        if not supported:
            raise BackendUnavailableError(reason)

        spec = get_precision_spec(precision)
        self._device = device
        self._precision = spec.name
        self._model_family = loaded_model.spec.family

        t_init0 = time.perf_counter()
        # Copy only when mutating weights/dtypes/quantization so FP32 reference remains intact
        if spec.mode in {"weight_cast", "dynamic_quant"} or self.channels_last:
            model = copy.deepcopy(loaded_model.model)
        else:
            model = loaded_model.model

        model.eval()
        if spec.name == "fp16_cast":
            model = model.to(device=device, dtype=torch.float16)
        elif spec.name == "bf16_cast":
            model = model.to(device=device, dtype=torch.bfloat16)
        elif spec.name == "int8_dynamic":
            model = model.to("cpu")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                model = torch.ao.quantization.quantize_dynamic(
                    model, {nn.Linear}, dtype=torch.qint8
                )
        else:
            model = model.to(device=device, dtype=torch.float32)

        if self.channels_last and device.type == "cuda" and self._model_family in {
            "cnn",
            "lightweight_cnn",
        }:
            model = model.to(memory_format=torch.channels_last)

        self._model = model
        cuda_sync(device)
        t_init1 = time.perf_counter()

        # Measure first-call cold start latency
        sample = sample_input.to(device)
        t_cold0 = time.perf_counter()
        with torch.inference_mode():
            _ = self.infer_device(sample)
        cuda_sync(device)
        t_cold1 = time.perf_counter()

        provider = f"pytorch_eager_{device.type}"
        if self.channels_last:
            provider += "_channels_last"

        return BackendPrepareInfo(
            backend_name=self.name,
            model_name=loaded_model.spec.name,
            device=str(device),
            precision=spec.name,
            precision_mode=spec.mode,
            export_or_compile_ms=0.0,
            init_ms=(t_init1 - t_init0) * 1000.0,
            cold_start_ms=(t_cold1 - t_cold0) * 1000.0,
            actual_provider=provider,
            notes=spec.description,
        )

    def infer_device(self, x: torch.Tensor) -> torch.Tensor:
        if self._model is None:
            raise RuntimeError("Backend not prepared. Call prepare() first.")

        inp = x if x.device == self._device else x.to(self._device)
        if self.channels_last and self._device.type == "cuda" and self._model_family in {
            "cnn",
            "lightweight_cnn",
        }:
            inp = inp.contiguous(memory_format=torch.channels_last)

        with torch.inference_mode():
            if self._precision == "fp32" or self._precision == "int8_dynamic":
                return self._model(inp)
            if self._precision == "fp16_amp":
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    return self._model(inp)
            if self._precision == "bf16_amp":
                amp_dev = "cuda" if self._device.type == "cuda" else "cpu"
                with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16):
                    return self._model(inp)
            if self._precision == "fp16_cast":
                return self._model(inp.to(torch.float16))
            if self._precision == "bf16_cast":
                return self._model(inp.to(torch.bfloat16))
            raise BackendUnavailableError(f"Unhandled precision '{self._precision}'")

    def cleanup(self) -> None:
        self._model = None
        if self._device.type == "cuda":
            torch.cuda.empty_cache()
