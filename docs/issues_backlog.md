# Engineering Issue Log & Future Backlog

This log tracks real engineering issues, compatibility limits, measured performance regressions, and unexecuted extensions discovered directly during implementation and RTX 4060 benchmarking.

---

### Issue #1 — ONNX Runtime GPU CUDA 13.x vs. PyTorch CUDA 12.6 ABI Mismatch (Silent CPU Fallback)
- **Status**: Resolved (mitigated & guarded)
- **Observed Behavior**: Installing the latest `onnxruntime-gpu==1.32.0` alongside `torch==2.14.1+cu126` caused `onnxruntime_providers_cuda.dll` to fail loading `cublasLt64_13.dll`, triggering an attempted silent fallback from `CUDAExecutionProvider` to `CPUExecutionProvider`.
- **Detection**: Caught immediately at runtime by `ONNXRuntimeBackend.prepare()`'s strict provider verification (`SilentFallbackError`).
- **Resolution**: Pinned a CUDA 12–compatible wheel (`onnxruntime-gpu==1.23.2`) matching PyTorch's bundled CUDA 12.6 / cuDNN 9 DLLs and added `_ensure_cuda_dlls_for_ort()` to register `torch/lib` cleanly on Windows. Unit test `test_onnxruntime_refuses_silent_cpu_fallback` locks in this safeguard.

---

### Issue #2 — `vit_b_16` TorchScript ONNX Export Fails on `aten::_native_multi_head_attention`
- **Status**: Open (`status=unsupported` recorded explicitly in Experiment D)
- **Observed Behavior**: Exporting `torchvision.models.vit_b_16` via `torch.onnx.export(..., opset_version=17, dynamo=False)` fails with:
  `Exporting the operator 'aten::_native_multi_head_attention' to ONNX opset version 17 is not supported.`
- **Root Cause**: Torchvision's `nn.MultiheadAttention` fast path dispatches to `_native_multi_head_attention` in eval mode without gradients, which TorchScript's legacy ONNX exporter lacks a symbolic mapping for.
- **Proposed Next Step**: Support the PyTorch Dynamo ONNX exporter (`dynamo=True` with `onnxscript` and opset 18+) or temporarily disable the fused fast path (`torch.backends.mha.set_fastpath_enabled(False)`) during ONNX export and verify numerical parity against Eager FP32.

---

### Issue #3 — `torch.compile` (TorchInductor) Throughput Regression on `ViT-B/16` at `B=8, 32`
- **Status**: Open (measured & documented)
- **Observed Behavior**: On the 24-SM NVIDIA GeForce RTX 4060 Laptop GPU, `torch.compile(backend="inductor", mode="default")` speeds up `ViT-B/16` (`fp16_cast`) by `1.71×` at `B=1` (`12.20 ms -> 7.16 ms`), but regresses to `0.63×` at `B=8` and `0.82×` at `B=32` (and `0.42×–0.62×` in `fp32`).
- **Root Cause**: TorchInductor emits `Not enough SMs to use max_autotune_gemm mode` on 24-SM GPUs and generates suboptimal GEMM/attention schedules relative to PyTorch Eager's direct cuBLAS/SDPA dispatch at larger token counts (`B * 197`).
- **Proposed Next Step**: Evaluate `mode="reduce-overhead"` (CUDA Graphs) and benchmark on higher-SM datacenter GPUs (e.g., L4 / A100 / H100) to isolate hardware SM-threshold effects.

---

### Issue #4 — Pixel-Resampler Discrepancy Between PIL CPU Bilinear and PyTorch GPU `F.interpolate`
- **Status**: Open (measured trade-off in Experiment E)
- **Observed Behavior**: Moving multi-region crop + resize from PIL CPU to GPU `F.interpolate(..., mode="bilinear", align_corners=False, antialias=True)` reduced end-to-end latency by **2.39×–2.61×** (`1215.1 ms -> 465.3 ms` on 256 crops), but produced `mean_abs_logit_diff = 0.0312` and **11/256 Top-1 flips (`95.70%` agreement)** relative to PIL. Adding `channels_last` introduced zero additional flips.
- **Root Cause**: PIL's C imaging resampler uses integer-quantized intermediate pixel rounding and slightly different filter boundary conventions than float32 GPU `F.interpolate`.
- **Proposed Next Step**: Benchmark `torchvision.ops.roi_align` and `DALI` / `torchvision.transforms.v2` GPU uint8 resize kernels, and quantify Imagenette ground-truth Top-1 accuracy delta (not just PIL agreement) to determine whether accuracy is neutral despite individual boundary flips.

---

### Issue #5 — Windows Triton 3.9 `UnicodeDecodeError` in `triton/knobs.py` Under Non-UTF8 Locale Paths
- **Status**: Mitigated
- **Observed Behavior**: On Windows systems with non-ASCII entries in system environment variables, `triton-windows 3.9.0` raised `UnicodeDecodeError` when querying cache paths via `getenv`.
- **Resolution**: `PyTorchCompileBackend.prepare()` now ensures ASCII-safe `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` defaults inside the workspace `cache/` directory, and runs document `PYTHONUTF8=1`.

---

### Issue #6 — Unexecuted Optional Backends & Models (`TensorRT`, `CLIP ViT-B/32`, `INT8` Calibration)
- **Status**: Planned
- **Details**:
  - `TensorRTBackend` is implemented with dynamic optimization profiles and availability probing, but `tensorrt` is not installed on the local Windows host (`status=unsupported` recorded cleanly in Experiment D).
  - `clip_vit_b_32` is registered in `models/registry.py`, pending optional `open_clip_torch` installation.
  - GPU static INT8 quantization (e.g., TensorRT PTQ calibration or TorchAO INT8) is deferred; currently CPU dynamic INT8 quantization (`int8_dynamic`) is implemented and unit-tested.

---

### Issue #7 — High-Margin Tail Bin Sample Size Variance on Imagenette
- **Status**: Open (statistical scope)
- **Observed Behavior**: Across all 3,925 Imagenette2-320 validation images, ResNet-50 places only `n=18` samples in the `[0.9, 1.0]` margin bin (0 flips, but Wilson 95% upper bound is `17.6%` purely due to small `n`).
- **Proposed Next Step**: Add an optional loader for full ImageNet-1K validation (`n=50,000`) for users with local ImageNet copies to shrink tail-bin confidence intervals.
