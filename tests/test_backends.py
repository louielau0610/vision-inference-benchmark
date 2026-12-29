"""Tests for inference backends, ONNX parity, and strict no-silent-CPU-fallback enforcement."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vision_bench.backends import (
    BackendUnavailableError,
    ONNXRuntimeBackend,
    PyTorchEagerBackend,
    SilentFallbackError,
    TensorRTBackend,
)
from vision_bench.datasets.synthetic import generate_synthetic_batch
from vision_bench.models.registry import load_model


def test_pytorch_eager_cpu_fp32_and_int8(tmp_path: Path) -> None:
    loaded = load_model("mobilenet_v3_large", pretrained=False, device="cpu")
    x = generate_synthetic_batch(2, 3, 224, 224, seed=42)

    eager_fp32 = PyTorchEagerBackend()
    info = eager_fp32.prepare(loaded, x, torch.device("cpu"), "fp32", tmp_path)
    assert info.actual_provider == "pytorch_eager_cpu"
    out_fp32 = eager_fp32.infer_logits_fp32(x)
    assert out_fp32.shape == (2, 1000)

    # FP16 AMP must be cleanly flagged as unsupported on CPU
    ok_fp16, reason = eager_fp32.check_support(torch.device("cpu"), "fp16_amp")
    assert ok_fp16 is False
    assert "CUDA" in reason

    # Dynamic INT8 quantization runs cleanly on CPU
    eager_int8 = PyTorchEagerBackend()
    info_q = eager_int8.prepare(loaded, x, torch.device("cpu"), "int8_dynamic", tmp_path)
    assert info_q.precision_mode == "dynamic_quant"
    out_int8 = eager_int8.infer_logits_fp32(x)
    assert out_int8.shape == (2, 1000)


def test_onnxruntime_cpu_export_and_parity(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    loaded = load_model("mobilenet_v3_large", pretrained=False, device="cpu")
    x = generate_synthetic_batch(2, 3, 224, 224, seed=42)

    eager = PyTorchEagerBackend()
    eager.prepare(loaded, x, torch.device("cpu"), "fp32", tmp_path)
    ref_logits = eager.infer_logits_fp32(x).numpy()

    ort_backend = ONNXRuntimeBackend()
    prep = ort_backend.prepare(loaded, x, torch.device("cpu"), "fp32", tmp_path)
    assert prep.export_or_compile_ms > 0
    assert prep.actual_provider == "CPUExecutionProvider"

    ort_logits = ort_backend.infer_logits_fp32(x).numpy()
    assert ort_logits.shape == ref_logits.shape
    mae = float(np.mean(np.abs(ort_logits - ref_logits)))
    assert mae < 1e-4
    assert np.array_equal(np.argmax(ref_logits, axis=1), np.argmax(ort_logits, axis=1))


def test_onnxruntime_refuses_silent_cpu_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")

    # Case 1: CUDA requested when only CPUExecutionProvider is installed
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    backend = ONNXRuntimeBackend()
    ok, reason = backend.check_support(torch.device("cuda"), "fp32")
    assert ok is False
    assert "Refusing silent CPU fallback" in reason

    loaded = load_model("mobilenet_v3_large", pretrained=False, device="cpu")
    x = generate_synthetic_batch(1, 3, 224, 224, seed=1)
    with pytest.raises(BackendUnavailableError, match="Refusing silent CPU fallback"):
        backend.prepare(loaded, x, torch.device("cuda"), "fp32", tmp_path)

    # Case 2: ORT claims CUDA is available, but InferenceSession silently falls back to CPU
    monkeypatch.setattr(
        ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    fake_session = MagicMock()
    fake_session.get_providers.return_value = ["CPUExecutionProvider"]
    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: fake_session)
    monkeypatch.setattr(backend, "_export_onnx", lambda *a, **kw: 1.0)

    with pytest.raises(SilentFallbackError, match="silently fell back"):
        backend.prepare(loaded, x, torch.device("cuda"), "fp32", tmp_path, strict_no_cpu_fallback=True)


def test_tensorrt_cleanly_reports_unsupported_on_cpu() -> None:
    trt = TensorRTBackend()
    ok, reason = trt.check_support(torch.device("cpu"), "fp32")
    assert ok is False
    assert "CUDA" in reason


@pytest.mark.gpu
def test_cuda_backends_when_gpu_available(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("No CUDA GPU available")

    device = torch.device("cuda")
    loaded = load_model("mobilenet_v3_large", pretrained=False, device="cpu")
    x = generate_synthetic_batch(4, 3, 224, 224, seed=42, device="cuda")

    for prec in ["fp32", "fp16_amp", "fp16_cast"]:
        backend = PyTorchEagerBackend()
        info = backend.prepare(loaded, x, device, prec, tmp_path)
        out = backend.infer_logits_fp32(x)
        assert out.shape == (4, 1000)
        assert info.actual_provider == "pytorch_eager_cuda"
        backend.cleanup()

    ort_gpu = ONNXRuntimeBackend()
    ok, _ = ort_gpu.check_support(device, "fp32")
    if ok:
        info = ort_gpu.prepare(loaded, x, device, "fp32", tmp_path)
        assert info.actual_provider == "CUDAExecutionProvider"
        out_ort = ort_gpu.infer_logits_fp32(x)
        assert out_ort.shape == (4, 1000)
        ort_gpu.cleanup()
