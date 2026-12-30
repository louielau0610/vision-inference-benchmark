# Engineering Issue Log & Future Backlog

This log tracks real engineering issues, compatibility limits, measured performance regressions, and unexecuted extensions discovered directly during implementation and RTX 4060 benchmarking.

---

### Issue #1 — ONNX Runtime GPU CUDA 13.x vs. PyTorch CUDA 12.6 ABI Mismatch (Silent CPU Fallback)
- **Status**: Resolved (mitigated & guarded)
- **Observed Behavior**: Installing `onnxruntime-gpu==1.32.0` alongside `torch==2.14.1+cu126` caused `onnxruntime_providers_cuda.dll` to fail loading `cublasLt64_13.dll`, triggering an attempted silent fallback from `CUDAExecutionProvider` to `CPUExecutionProvider`.
- **Resolution**: Pinned a CUDA 12–compatible wheel (`onnxruntime-gpu==1.23.2`) matching PyTorch's bundled CUDA 12.6 / cuDNN 9 DLLs and added `_ensure_cuda_dlls_for_ort()` plus `SilentFallbackError` enforcement (covered by `test_onnxruntime_refuses_silent_cpu_fallback`).

---

### Issue #2 — `vit_b_16` TorchScript ONNX Export Fails on `aten::_native_multi_head_attention`
- **Status**: Open (`status=unsupported` recorded explicitly in Experiment D)
- **Observed Behavior**: Exporting `torchvision.models.vit_b_16` via `torch.onnx.export(..., opset_version=17, dynamo=False)` fails because TorchScript lacks a symbolic mapping for `aten::_native_multi_head_attention`.
- **Proposed Next Step**: Support the PyTorch Dynamo ONNX exporter (`dynamo=True`, opset 18+) or disable the fused MHA fastpath during export and verify numerical parity against Eager FP32.

---

### Issue #3 — `torch.compile` (TorchInductor) Throughput Regression on `ViT-B/16` at `B=8, 32`
- **Status**: Open (measured & documented)
- **Observed Behavior**: On the 24-SM NVIDIA GeForce RTX 4060 Laptop GPU, `torch.compile(backend="inductor", mode="default")` speeds up `ViT-B/16` (`fp16_cast`) by `1.71×` at `B=1`, but regresses to `0.63×` at `B=8` and `0.82×` at `B=32` (and `0.42×–0.62×` in `fp32`) after emitting `Not enough SMs to use max_autotune_gemm mode`.
- **Proposed Next Step**: Evaluate `mode="reduce-overhead"` (CUDA Graphs) and benchmark on higher-SM datacenter GPUs (L4 / A100 / H100).

---

### Issue #4 — Pixel-Resampler Discrepancy Between PIL CPU Bilinear and PyTorch GPU `F.interpolate` (Experiment E 2×2 Attribution Resolved)
- **Status**: Root-cause attributed via 2×2 factorial experiment (trade-off open)
- **Attribution Update**: Previous v0.1.0 profiling only compared `A vs B` (`11/256` flips) and `A vs C` (`11/256` flips) without checking `B vs C` directly. The new controlled 2×2 factorial ablation (`run_id=20261229T151757Z_eprofiling_f1295b`, `K=10` trials) directly verified:
  - `B vs C` (`gpu_nchw` vs. `gpu_channels_last`): **0/256 Top-1 flips** (`100.00%` agreement, `logit_mae = 0.000473`, `kl = 1.29e-6`).
  - `A vs A2` (`pil_nchw` vs. `pil_channels_last`): **0/256 Top-1 flips** (`100.00%` agreement, `logit_mae = 0.000466`).
  - `A vs B` vs. `A vs C` flip-set identity: exact same 11/256 low-margin regions (`Jaccard = 1.0`, `shared = 11`).
  - Direct input-tensor diagnostics: PIL uint8 bilinear vs. GPU float32 `F.interpolate(..., antialias=True)` differs by `0.282` approx uint8 pixel MAE (`max = 1.01` pixel level); disabling antialiasing inflates max pixel divergence to `49.78`.
- **Proposed Next Step**: Benchmark `torchvision.transforms.v2` GPU uint8 resize / NVIDIA DALI and evaluate Imagenette ground-truth accuracy neutrality.

---

### Issue #5 — Experiment Provenance Clobbering Across Incremental Runs (P0 Resolved)
- **Status**: Resolved (`7881cb2`, `fc1b611`, `7c09f3c`)
- **Root Cause**: Earlier runs wrote flat `manifest.json`, `config_resolved.json`, and `environment.json` into the shared output directory, causing subsequent partial runs (e.g., running Experiment D after C/E) to overwrite shared metadata and record null Git fields.
- **Resolution**: Implemented immutable per-run `runs/<run_id>/provenance.json` with SHA-256 artifact checksums, incremental `suite_manifest.json` indexing, full 40-char Git SHA + dirty detection, honest legacy migration (`legacy_unknown` where unverifiable), and report-time provenance auditing (`tests/test_provenance.py`).

---

### Issue #5b — Cross-Platform CRLF vs. LF Artifact Checksum Drift (P0 Resolved)
- **Status**: Resolved (`fix/cross-platform-artifact-integrity`)
- **Observed Behavior**: Windows runs serialized JSON/CSV artifacts with CRLF (`\r\n`) and hashed CRLF bytes, while Git (`core.autocrlf=true` with no `.gitattributes`) committed LF (`\n`) blobs. On Linux checkouts, `0/20` registered artifacts under `results/full_gpu/` matched recorded SHA-256 digests (`20/20` matched after restoring CRLF bytes).
- **Resolution**: Added stdlib-only canonical UTF-8/LF serialization (`src/vision_bench/io_utils.py`), repository `.gitattributes` enforcing `text eol=lf` for all text/result files and `binary` for binary assets, strict size/SHA-256/per-run-copy validation in `provenance.py`, report-time fail-fast integrity enforcement (`ProvenanceIntegrityError`), safe idempotent LF migration of all 20 active artifacts (0 scientific values changed), and cross-platform Linux + Windows CI verification on raw GitHub checkouts (`tests/test_cross_platform_integrity.py`).

---

### Issue #6 — Windows Triton 3.9 `UnicodeDecodeError` in `triton/knobs.py` Under Non-UTF8 Locale Paths
- **Status**: Mitigated
- **Resolution**: `PyTorchCompileBackend.prepare()` sets ASCII-safe `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` defaults inside workspace `cache/`, and runs document `PYTHONUTF8=1`.

---

### Issue #7 — Unexecuted Optional Backends, Models & External Captioning Weights
- **Status**: Planned
- **Details**:
  - `TensorRTBackend` is implemented with dynamic optimization profiles, pending local `tensorrt` installation (`status=unsupported` logged cleanly).
  - `clip_vit_b_32` is registered pending optional `open_clip_torch`.
  - `ExternalRegionCaptionerAdapter` is implemented and unit-tested (`tests/test_region_workloads.py`), but end-to-end training-free region captioning GPU evaluation is not executed in this public repository because downstream VLM decoder and memory-bank weights are external dependencies.

---

### Issue #8 — Finite-Sample Statistical Resolution on Imagenette Calibration Split (`n_cal=1,178`)
- **Status**: Open (statistical scope)
- **Observed Behavior**: On `n_cal=1,178` calibration images (30% of Imagenette2-320), even `0` observed residual disagreements yield a minimum exact 95% Clopper–Pearson upper bound of `0.254%`, leaving strict risk targets `ε <= 0.25%` statistically unresolved. Similarly, high-margin tail bins on ResNet-50 contain small counts (`n=18` in `[0.9, 1.0]`).
- **Proposed Next Step**: Support full ImageNet-1K validation (`n=50,000`; `n_cal=15,000` achieves `0.020%` zero-error 95% upper bound) for users with local ImageNet installations.
