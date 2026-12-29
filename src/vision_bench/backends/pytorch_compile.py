"""P1 Inference Backend: torch.compile with explicit compilation overhead tracking."""

from __future__ import annotations

import copy
import os
import time
from pathlib import Path

import torch
import torch.nn as nn

from vision_bench.backends.base import (
    BackendPrepareInfo,
    BackendUnavailableError,
    InferenceBackend,
    get_precision_spec,
)
from vision_bench.backends.pytorch_eager import _cuda_supports_bf16
from vision_bench.metrics.timing import cuda_sync
from vision_bench.models.registry import LoadedModel


class PyTorchCompileBackend(InferenceBackend):
    """torch.compile backend distinguishing compile-wrapper time, JIT cold-start, and steady-state."""

    name = "torch_compile"

    def __init__(self, compiler_backend: str = "inductor", mode: str = "default") -> None:
        self.compiler_backend = compiler_backend
        self.mode = mode
        self._compiled_model: nn.Module | None = None
        self._device: torch.device = torch.device("cpu")
        self._precision: str = "fp32"

    def check_support(self, device: torch.device, precision: str) -> tuple[bool, str]:
        if not hasattr(torch, "compile"):
            return False, "torch.compile is not available in this PyTorch version"
        spec = get_precision_spec(precision)
        if spec.name == "int8_dynamic":
            return False, "torch.compile benchmark excludes dynamic INT8 quantization"
        if spec.requires_cuda and device.type != "cuda":
            return False, f"Precision '{precision}' requires CUDA; got {device.type}"
        if spec.requires_bf16_hw and device.type == "cuda" and not _cuda_supports_bf16(device):
            return False, "GPU does not natively support BF16"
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

        t_init0 = time.perf_counter()
        model = copy.deepcopy(loaded_model.model).eval()
        if spec.name == "fp16_cast":
            model = model.to(device=device, dtype=torch.float16)
        elif spec.name == "bf16_cast":
            model = model.to(device=device, dtype=torch.bfloat16)
        else:
            model = model.to(device=device, dtype=torch.float32)
        cuda_sync(device)
        t_init1 = time.perf_counter()

        # Ensure ASCII cache paths on Windows to avoid Triton locale decode errors
        triton_cache = (cache_dir / "triton").resolve()
        inductor_cache = (cache_dir / "inductor").resolve()
        triton_cache.mkdir(parents=True, exist_ok=True)
        inductor_cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TRITON_CACHE_DIR", str(triton_cache))
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(inductor_cache))

        # Reset Dynamo cache so compilation time is measured faithfully for each config
        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()

        t_wrap0 = time.perf_counter()
        try:
            compiled = torch.compile(model, backend=self.compiler_backend, mode=self.mode)
        except Exception as exc:
            raise BackendUnavailableError(
                f"torch.compile(backend='{self.compiler_backend}') failed at wrap time: {exc}"
            ) from exc
        t_wrap1 = time.perf_counter()
        self._compiled_model = compiled

        # First call triggers actual TorchDynamo graph capture + Inductor codegen/JIT
        sample = sample_input.to(device)
        t_cold0 = time.perf_counter()
        try:
            with torch.inference_mode():
                _ = self.infer_device(sample)
            cuda_sync(device)
        except Exception as exc:
            self._compiled_model = None
            raise BackendUnavailableError(
                f"torch.compile(backend='{self.compiler_backend}') failed during first-call JIT "
                f"(refusing silent fallback to eager): {type(exc).__name__}: {exc}"
            ) from exc
        t_cold1 = time.perf_counter()

        first_call_ms = (t_cold1 - t_cold0) * 1000.0
        wrap_ms = (t_wrap1 - t_wrap0) * 1000.0

        return BackendPrepareInfo(
            backend_name=self.name,
            model_name=loaded_model.spec.name,
            device=str(device),
            precision=spec.name,
            precision_mode=spec.mode,
            export_or_compile_ms=wrap_ms + first_call_ms,
            init_ms=(t_init1 - t_init0) * 1000.0,
            cold_start_ms=first_call_ms,
            actual_provider=f"torch_compile:{self.compiler_backend}:{self.mode}",
            notes="export_or_compile_ms includes Dynamo capture + backend JIT on first forward pass",
        )

    def infer_device(self, x: torch.Tensor) -> torch.Tensor:
        if self._compiled_model is None:
            raise RuntimeError("torch.compile backend not prepared.")

        inp = x if x.device == self._device else x.to(self._device)
        with torch.inference_mode():
            if self._precision == "fp32":
                return self._compiled_model(inp)
            if self._precision == "fp16_amp":
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    return self._compiled_model(inp)
            if self._precision == "bf16_amp":
                amp_dev = "cuda" if self._device.type == "cuda" else "cpu"
                with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16):
                    return self._compiled_model(inp)
            if self._precision == "fp16_cast":
                return self._compiled_model(inp.to(torch.float16))
            if self._precision == "bf16_cast":
                return self._compiled_model(inp.to(torch.bfloat16))
            raise BackendUnavailableError(f"Unsupported precision '{self._precision}'")

    def cleanup(self) -> None:
        self._compiled_model = None
        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
        if self._device.type == "cuda":
            torch.cuda.empty_cache()
