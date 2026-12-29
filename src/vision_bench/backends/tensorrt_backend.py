"""P2 Inference Backend: Optional TensorRT engine builder and runner."""

from __future__ import annotations

import importlib
import time
from pathlib import Path

import torch

from vision_bench.backends.base import (
    BackendPrepareInfo,
    BackendUnavailableError,
    InferenceBackend,
    get_precision_spec,
)
from vision_bench.backends.onnx_runtime import ONNXRuntimeBackend
from vision_bench.metrics.timing import cuda_sync
from vision_bench.models.registry import LoadedModel


class TensorRTBackend(InferenceBackend):
    """Optional NVIDIA TensorRT backend with explicit availability verification."""

    name = "tensorrt"

    def __init__(self) -> None:
        self._engine = None
        self._context = None
        self._device: torch.device = torch.device("cuda")
        self._precision: str = "fp32"
        self._input_name: str = "input"
        self._output_name: str = "logits"
        self._num_classes: int = 1000

    def check_support(self, device: torch.device, precision: str) -> tuple[bool, str]:
        if device.type != "cuda":
            return False, "TensorRT requires an NVIDIA CUDA GPU"
        try:
            importlib.import_module("tensorrt")
        except ImportError:
            return (
                False,
                "TensorRT Python package ('tensorrt') is not installed in this environment",
            )
        spec = get_precision_spec(precision)
        if spec.name not in {"fp32", "fp16_cast", "fp16_amp"}:
            return False, f"TensorRT backend supports fp32/fp16 (got '{precision}')"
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

        import tensorrt as trt  # type: ignore[import-not-found]

        spec = get_precision_spec(precision)
        self._device = device
        self._precision = spec.name
        self._num_classes = loaded_model.spec.num_classes

        # Export ONNX first via helper
        ort_helper = ONNXRuntimeBackend()
        onnx_path = (
            cache_dir
            / "onnx"
            / f"{loaded_model.spec.name}_fp32_{'pt' if loaded_model.pretrained else 'rand'}.onnx"
        )
        export_ms = ort_helper._export_onnx(loaded_model, sample_input, device, "fp32", onnx_path)

        t_build0 = time.perf_counter()
        trt_logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(trt_logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        parser = trt.OnnxParser(network, trt_logger)

        if not parser.parse_from_file(str(onnx_path)):
            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise BackendUnavailableError(f"TensorRT ONNX parse failed: {'; '.join(errors)}")

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1 GiB workspace
        if spec.name in {"fp16_cast", "fp16_amp"} and builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)

        profile = builder.create_optimization_profile()
        b, c, h, w = sample_input.shape
        self._input_name = network.get_input(0).name
        self._output_name = network.get_output(0).name
        profile.set_shape(self._input_name, (1, c, h, w), (b, c, h, w), (max(b, 64), c, h, w))
        config.add_optimization_profile(profile)

        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise BackendUnavailableError("TensorRT failed to build serialized engine.")

        runtime = trt.Runtime(trt_logger)
        self._engine = runtime.deserialize_cuda_engine(serialized)
        self._context = self._engine.create_execution_context()
        t_build1 = time.perf_counter()

        sample = sample_input.to(device=device, dtype=torch.float32)
        t_cold0 = time.perf_counter()
        _ = self.infer_device(sample)
        cuda_sync(device)
        t_cold1 = time.perf_counter()

        return BackendPrepareInfo(
            backend_name=self.name,
            model_name=loaded_model.spec.name,
            device=str(device),
            precision=spec.name,
            precision_mode=spec.mode,
            export_or_compile_ms=export_ms + (t_build1 - t_build0) * 1000.0,
            init_ms=(t_build1 - t_build0) * 1000.0,
            cold_start_ms=(t_cold1 - t_cold0) * 1000.0,
            actual_provider=f"tensorrt_{trt.__version__}",
            notes="ONNX -> TensorRT serialized engine with dynamic batch optimization profile",
        )

    def infer_device(self, x: torch.Tensor) -> torch.Tensor:
        if self._context is None:
            raise RuntimeError("TensorRT backend not prepared.")
        inp = x.to(device=self._device, dtype=torch.float32).contiguous()
        out = torch.empty((inp.shape[0], self._num_classes), device=self._device, dtype=torch.float32)
        self._context.set_input_shape(self._input_name, tuple(inp.shape))
        self._context.set_tensor_address(self._input_name, inp.data_ptr())
        self._context.set_tensor_address(self._output_name, out.data_ptr())
        stream = torch.cuda.current_stream(self._device).cuda_stream
        self._context.execute_async_v3(stream_handle=stream)
        return out

    def cleanup(self) -> None:
        self._context = None
        self._engine = None
        if self._device.type == "cuda":
            torch.cuda.empty_cache()
