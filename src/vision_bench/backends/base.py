"""Abstract backend interface and explicit precision-mode definitions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from vision_bench.models.registry import LoadedModel


class BackendUnavailableError(RuntimeError):
    """Raised when a requested backend + device + precision combination is unsupported."""


class SilentFallbackError(BackendUnavailableError):
    """Raised when an inference runtime attempts to silently fall back (e.g. CUDA -> CPU)."""


@dataclass(frozen=True)
class PrecisionSpec:
    """Explicit separation between full precision, AMP, weight casting, and quantization."""

    name: str
    mode: str  # "full", "amp", "weight_cast", "dynamic_quant"
    dtype_name: str  # "float32", "float16", "bfloat16", "qint8"
    requires_cuda: bool
    requires_bf16_hw: bool
    description: str


PRECISION_SPECS: dict[str, PrecisionSpec] = {
    "fp32": PrecisionSpec(
        name="fp32",
        mode="full",
        dtype_name="float32",
        requires_cuda=False,
        requires_bf16_hw=False,
        description="Full FP32 weights and activations (reference precision)",
    ),
    "fp16_amp": PrecisionSpec(
        name="fp16_amp",
        mode="amp",
        dtype_name="float16",
        requires_cuda=True,
        requires_bf16_hw=False,
        description="Automatic Mixed Precision (torch.amp.autocast float16; FP32 weights)",
    ),
    "bf16_amp": PrecisionSpec(
        name="bf16_amp",
        mode="amp",
        dtype_name="bfloat16",
        requires_cuda=False,
        requires_bf16_hw=True,
        description="Automatic Mixed Precision (torch.amp.autocast bfloat16; FP32 weights)",
    ),
    "fp16_cast": PrecisionSpec(
        name="fp16_cast",
        mode="weight_cast",
        dtype_name="float16",
        requires_cuda=True,
        requires_bf16_hw=False,
        description="Explicit FP16 model weight & input conversion (model.half())",
    ),
    "bf16_cast": PrecisionSpec(
        name="bf16_cast",
        mode="weight_cast",
        dtype_name="bfloat16",
        requires_cuda=False,
        requires_bf16_hw=True,
        description="Explicit BF16 model weight & input conversion (model.bfloat16())",
    ),
    "int8_dynamic": PrecisionSpec(
        name="int8_dynamic",
        mode="dynamic_quant",
        dtype_name="qint8",
        requires_cuda=False,
        requires_bf16_hw=False,
        description="Post-training dynamic INT8 quantization of Linear layers (CPU only)",
    ),
}


def get_precision_spec(name: str) -> PrecisionSpec:
    """Lookup a canonical PrecisionSpec by name."""
    key = name.lower().strip()
    if key not in PRECISION_SPECS:
        raise ValueError(
            f"Unknown precision '{name}'. Supported: {', '.join(PRECISION_SPECS.keys())}"
        )
    return PRECISION_SPECS[key]


@dataclass
class BackendPrepareInfo:
    """Metadata and setup latencies recorded during backend initialization."""

    backend_name: str
    model_name: str
    device: str
    precision: str
    precision_mode: str
    export_or_compile_ms: float
    init_ms: float
    cold_start_ms: float
    actual_provider: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InferenceBackend(ABC):
    """Unified contract for all vision inference execution backends."""

    name: str = "base"

    @abstractmethod
    def check_support(
        self,
        device: torch.device,
        precision: str,
    ) -> tuple[bool, str]:
        """Return (is_supported, reason) without silently degrading execution."""

    @abstractmethod
    def prepare(
        self,
        loaded_model: LoadedModel,
        sample_input: torch.Tensor,
        device: torch.device,
        precision: str,
        cache_dir: Path,
        strict_no_cpu_fallback: bool = True,
    ) -> BackendPrepareInfo:
        """Prepare model artifacts, compile/export if needed, and time cold-start execution."""

    @abstractmethod
    def infer_device(self, x: torch.Tensor) -> torch.Tensor:
        """Run forward pass keeping output on the backend device (for accurate timing)."""

    def infer_logits_fp32(self, x: torch.Tensor) -> torch.Tensor:
        """Run forward pass and return float32 logits on CPU for numerical comparisons."""
        out = self.infer_device(x)
        return out.detach().to(device="cpu", dtype=torch.float32)

    def cleanup(self) -> None:
        """Release model/session references and reclaim device memory."""
        return None
