"""Pluggable inference backends (PyTorch Eager, ONNX Runtime, torch.compile, TensorRT)."""

from vision_bench.backends.base import (
    PRECISION_SPECS,
    BackendPrepareInfo,
    BackendUnavailableError,
    InferenceBackend,
    PrecisionSpec,
    SilentFallbackError,
    get_precision_spec,
)
from vision_bench.backends.onnx_runtime import ONNXRuntimeBackend
from vision_bench.backends.pytorch_compile import PyTorchCompileBackend
from vision_bench.backends.pytorch_eager import PyTorchEagerBackend
from vision_bench.backends.tensorrt_backend import TensorRTBackend

BACKEND_REGISTRY: dict[str, type[InferenceBackend]] = {
    "pytorch_eager": PyTorchEagerBackend,
    "onnxruntime": ONNXRuntimeBackend,
    "torch_compile": PyTorchCompileBackend,
    "tensorrt": TensorRTBackend,
}


def create_backend(name: str) -> InferenceBackend:
    """Instantiate a registered inference backend by name."""
    key = name.lower().strip()
    if key not in BACKEND_REGISTRY:
        raise ValueError(
            f"Unknown backend '{name}'. Available: {', '.join(BACKEND_REGISTRY.keys())}"
        )
    return BACKEND_REGISTRY[key]()


__all__ = [
    "BACKEND_REGISTRY",
    "PRECISION_SPECS",
    "BackendPrepareInfo",
    "BackendUnavailableError",
    "InferenceBackend",
    "ONNXRuntimeBackend",
    "PrecisionSpec",
    "PyTorchCompileBackend",
    "PyTorchEagerBackend",
    "SilentFallbackError",
    "TensorRTBackend",
    "create_backend",
    "get_precision_spec",
]
