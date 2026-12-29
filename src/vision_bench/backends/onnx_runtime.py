"""P1 Inference Backend: ONNX Runtime with strict provider checks and GPU IO Binding."""

from __future__ import annotations

import contextlib
import copy
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from vision_bench.backends.base import (
    BackendPrepareInfo,
    BackendUnavailableError,
    InferenceBackend,
    SilentFallbackError,
    get_precision_spec,
)
from vision_bench.logging_utils import get_logger
from vision_bench.metrics.timing import cuda_sync
from vision_bench.models.registry import LoadedModel

logger = get_logger("backends.onnx_runtime")
_ORT_DLLS_CONFIGURED = False


def _ensure_cuda_dlls_for_ort() -> None:
    """Register PyTorch's bundled CUDA/cuDNN DLLs so ORT CUDAExecutionProvider locates them."""
    global _ORT_DLLS_CONFIGURED
    if _ORT_DLLS_CONFIGURED:
        return
    _ORT_DLLS_CONFIGURED = True

    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls(cuda=True, cudnn=True)
            except TypeError:
                ort.preload_dlls()
            except Exception:
                pass
    except Exception:
        pass

    if sys.platform == "win32":
        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.exists():
            with contextlib.suppress(Exception):
                os.add_dll_directory(str(torch_lib))
            cur_path = os.environ.get("PATH", "")
            if str(torch_lib) not in cur_path:
                os.environ["PATH"] = f"{torch_lib}{os.pathsep}{cur_path}"


class ONNXRuntimeBackend(InferenceBackend):
    """ONNX Runtime execution with explicit GPU provider verification and zero silent fallback."""

    name = "onnxruntime"

    def __init__(self) -> None:
        self._session = None
        self._input_name: str = "input"
        self._output_name: str = "logits"
        self._device: torch.device = torch.device("cpu")
        self._precision: str = "fp32"
        self._input_dtype: torch.dtype = torch.float32
        self._output_dtype: torch.dtype = torch.float32
        self._num_classes: int = 1000
        self._actual_provider: str = ""

    def check_support(self, device: torch.device, precision: str) -> tuple[bool, str]:
        try:
            import onnx  # noqa: F401
            import onnxruntime as ort
        except ImportError as exc:
            return False, f"onnx or onnxruntime not installed: {exc}"

        spec = get_precision_spec(precision)
        if spec.name not in {"fp32", "fp16_cast"}:
            return (
                False,
                f"ONNX Runtime backend explicitly supports 'fp32' and 'fp16_cast' "
                f"(got '{precision}'; refusing silent precision substitution)",
            )
        if spec.name == "fp16_cast" and device.type != "cuda":
            return False, "ONNX FP16 inference requires CUDAExecutionProvider"

        avail = ort.get_available_providers()
        if device.type == "cuda" and "CUDAExecutionProvider" not in avail:
            return (
                False,
                f"CUDA requested for ONNX Runtime, but CUDAExecutionProvider is unavailable "
                f"(available providers: {avail}). Refusing silent CPU fallback.",
            )
        return True, "ok"

    def _export_onnx(
        self,
        loaded_model: LoadedModel,
        sample_input: torch.Tensor,
        device: torch.device,
        precision: str,
        onnx_path: Path,
    ) -> float:
        """Export PyTorch model to ONNX with dynamic batch dimension and measure export time."""
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()

        export_device = device if precision == "fp16_cast" else torch.device("cpu")
        export_dtype = torch.float16 if precision == "fp16_cast" else torch.float32

        model_copy = copy.deepcopy(loaded_model.model).eval().to(device=export_device, dtype=export_dtype)
        dummy = sample_input[:1].detach().to(device=export_device, dtype=export_dtype)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                try:
                    torch.onnx.export(
                        model_copy,
                        dummy,
                        str(onnx_path),
                        export_params=True,
                        opset_version=17,
                        do_constant_folding=True,
                        input_names=["input"],
                        output_names=["logits"],
                        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
                        dynamo=False,
                    )
                except TypeError:
                    torch.onnx.export(
                        model_copy,
                        dummy,
                        str(onnx_path),
                        export_params=True,
                        opset_version=17,
                        do_constant_folding=True,
                        input_names=["input"],
                        output_names=["logits"],
                        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
                    )
            except Exception as exc:
                del model_copy
                if export_device.type == "cuda":
                    torch.cuda.empty_cache()
                raise BackendUnavailableError(
                    f"ONNX export failed for model={loaded_model.spec.name} precision={precision}: {exc}"
                ) from exc

        del model_copy
        if export_device.type == "cuda":
            torch.cuda.synchronize(export_device)
            torch.cuda.empty_cache()

        return (time.perf_counter() - t0) * 1000.0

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

        import onnxruntime as ort

        if device.type == "cuda":
            _ensure_cuda_dlls_for_ort()

        spec = get_precision_spec(precision)
        self._device = device
        self._precision = spec.name
        self._num_classes = loaded_model.spec.num_classes
        self._input_dtype = torch.float16 if spec.name == "fp16_cast" else torch.float32
        self._output_dtype = self._input_dtype

        onnx_path = (
            cache_dir
            / "onnx"
            / f"{loaded_model.spec.name}_{spec.name}_{'pt' if loaded_model.pretrained else 'rand'}.onnx"
        )
        export_ms = self._export_onnx(loaded_model, sample_input, device, spec.name, onnx_path)

        t_init0 = time.perf_counter()
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if device.type == "cuda":
            requested_providers = ["CUDAExecutionProvider"]
        else:
            requested_providers = ["CPUExecutionProvider"]

        try:
            session = ort.InferenceSession(
                str(onnx_path),
                sess_options=sess_opts,
                providers=requested_providers,
            )
        except Exception as exc:
            raise BackendUnavailableError(
                f"Failed to initialize ONNX Runtime session with providers={requested_providers}: {exc}"
            ) from exc

        active_providers = session.get_providers()
        if (
            device.type == "cuda"
            and strict_no_cpu_fallback
            and "CUDAExecutionProvider" not in active_providers
        ):
            raise SilentFallbackError(
                f"ONNX Runtime silently fell back from CUDAExecutionProvider to {active_providers}."
            )

        self._session = session
        self._input_name = session.get_inputs()[0].name
        self._output_name = session.get_outputs()[0].name
        self._actual_provider = active_providers[0] if active_providers else "unknown"
        cuda_sync(device)
        t_init1 = time.perf_counter()

        # Cold-start first inference
        sample = sample_input.to(device=device, dtype=self._input_dtype)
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
            export_or_compile_ms=export_ms,
            init_ms=(t_init1 - t_init0) * 1000.0,
            cold_start_ms=(t_cold1 - t_cold0) * 1000.0,
            actual_provider=self._actual_provider,
            notes=f"active_providers={active_providers}; io_binding={'cuda' if device.type == 'cuda' else 'cpu'}",
        )

    def infer_device(self, x: torch.Tensor) -> torch.Tensor:
        if self._session is None:
            raise RuntimeError("ONNX Runtime backend not prepared.")

        inp = x.to(device=self._device, dtype=self._input_dtype).contiguous()
        if self._device.type == "cuda":
            np_dtype = np.float16 if self._input_dtype == torch.float16 else np.float32
            out = torch.empty(
                (inp.shape[0], self._num_classes),
                device=self._device,
                dtype=self._output_dtype,
            ).contiguous()
            io_binding = self._session.io_binding()
            dev_id = self._device.index or 0
            io_binding.bind_input(
                name=self._input_name,
                device_type="cuda",
                device_id=dev_id,
                element_type=np_dtype,
                shape=tuple(inp.shape),
                buffer_ptr=inp.data_ptr(),
            )
            io_binding.bind_output(
                name=self._output_name,
                device_type="cuda",
                device_id=dev_id,
                element_type=np_dtype,
                shape=tuple(out.shape),
                buffer_ptr=out.data_ptr(),
            )
            self._session.run_with_iobinding(io_binding)
            return out

        inp_np = inp.cpu().numpy()
        outputs = self._session.run([self._output_name], {self._input_name: inp_np})
        return torch.from_numpy(outputs[0])

    def cleanup(self) -> None:
        self._session = None
        if self._device.type == "cuda":
            torch.cuda.empty_cache()
