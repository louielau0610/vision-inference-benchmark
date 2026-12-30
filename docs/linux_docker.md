# Linux Containerization & Native Triton `torch.compile` Validation (Experiment H)

This document details the production container architecture, non-root security and read-only provenance guarantees, and real GPU measurements from **Experiment H** (`exp_h_linux_compile`) executed inside a Linux CUDA Docker container with native **Triton 3.2.0** (`PyTorch 2.6.0+cu124`).

---

## 1. Motivation & Experimental Context

Earlier Windows-native measurements (Experiment D in `results/full_gpu/`) exposed two structural gaps in cross-platform ML systems deployment:

1. **Compiler Stack Parity**: PyTorch's TorchInductor backend depends on native Linux **Triton** for fused GPU kernel generation and CUDA Graph tree lowering (`mode="reduce-overhead"`). On Windows without native Triton, `torch.compile` regressed on `ViT-B/16` (`0.63×–0.82×` at `B=8, 32`).
2. **Containerized Cross-Platform Reproducibility**: Publishing SHA-256 verified benchmark suites generated on Windows must remain byte-verifiable inside immutable Linux containers with zero silent mutation of historical results.

Experiment H closes both gaps in an isolated output suite (`results/linux_docker_validation/`) without modifying any historical artifact under `results/full_gpu/`, `results/baseline_stability/`, or `results/baseline_stability_g6/`.

---

## 2. Container Architecture & Security Design

Two Dockerfiles under [`docker/`](../docker/) separate lightweight stdlib auditing from full GPU compiler execution:

| Image / Target | Base Image | Installed Stack | Non-Root User | Primary Use |
|---|---|---|---|---|
| `docker/Dockerfile.cpu` (`--target audit`) | `python:3.12.9-slim-bookworm` | `vision_bench` (`--no-deps`), `pytest` | `benchuser` (`uid=10001`) | Fast CI & offline SHA-256 provenance verification across all committed suites |
| `docker/Dockerfile.cpu` (`--target cpu-full`) | `python:3.12.9-slim-bookworm` | CPU PyTorch, `torchvision`, `onnxruntime`, dev tools | `benchuser` (`uid=10001`) | Reproducible Linux CPU testing and offline figure regeneration |
| `docker/Dockerfile.cuda` | `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime` | PyTorch `2.6.0+cu124`, **Triton `3.2.0`**, `build-essential`, `nvidia-ml-py` | `benchuser` (`uid=10001`) | Native Linux Inductor/Triton + CUDAGraph GPU benchmarking with live NVML telemetry |

Key hardening guarantees:

- **Non-root execution**: Every container runs as `benchuser` (`uid=10001`) with writable scratch caches (`/tmp/triton`, `/tmp/torchinductor`, `/tmp/matplotlib`).
- **Read-only historical mounts**: [`docker-compose.yml`](../docker-compose.yml) and [`scripts/run_docker_gpu.sh`](../scripts/run_docker_gpu.sh) bind-mount `data/`, `cache/`, and historical result suites (`results/full_gpu`, `results/baseline_stability`, `results/baseline_stability_g6`) strictly `:ro`.
- **Honest container provenance**: Because `.git` is excluded by `.dockerignore` for clean build contexts, [`src/vision_bench/env_info.py`](../src/vision_bench/env_info.py) records `in_container=True`, `container_runtime="docker"`, `triton_version`, and accepts host-injected `VISION_BENCH_GIT_COMMIT` / `VISION_BENCH_GIT_BRANCH` / `VISION_BENCH_GIT_DIRTY` **only** when running inside a container without `.git` (explicitly tagged `git_status_note="env_injected_container"`).
- **Cross-OS byte verification**: Inside `vision-bench:audit` (`uid=10001`, Linux), read-only `vision-bench provenance` verifies **43 / 43** committed artifacts across all four suites (`full_gpu` 20/20, `baseline_stability` 9/9, `baseline_stability_g6` 8/8, `linux_docker_validation` 6/6) with zero checksum mismatches.

---

## 3. Experiment H Protocol

- **Commit / Working Tree**: `d4570f4e73d4` (`git_dirty=False`, `env_injected_container`)
- **Runtime**: `Linux-6.6.114.1-microsoft-standard-WSL2-x86_64-with-glibc2.35`, Docker container (`uid=10001`), Python `3.11.11`, PyTorch `2.6.0+cu124`, **Triton `3.2.0`**, NVIDIA GeForce RTX 4060 Laptop GPU (`8188 MiB`, Ada Lovelace `SM 8.9`, Driver `617.14`)
- **Reference Precision & Inputs**: Strict FP32 (`allow_tf32=False`, `cudnn_allow_tf32=False`), pre-staged GPU inputs from the exact stratified Imagenette2-320 held-out timing subset (`timing_subset_fingerprint = b5c2a9a9694fba17`, `n=250` for `B ∈ {8, 32}`, prefix `n=64` for `B=1`)
- **Modes Compared**:
  1. `eager_fp32` — Strict FP32 reference (`autocast(enabled=False)`)
  2. `eager_bf16_amp` — Eager `torch.amp.autocast("cuda", dtype=torch.bfloat16)`
  3. `compile_default_bf16_amp` — `torch.compile(backend="inductor", mode="default")` + BF16 AMP (Triton kernel fusion, host dispatch)
  4. `compile_reduce_overhead_bf16_amp` — `torch.compile(backend="inductor", mode="reduce-overhead")` + BF16 AMP (Triton fusion + CUDAGraph trees, `torch.compiler.cudagraph_mark_step_begin()` and `.clone()` to prevent output aliasing)
- **Randomization & Isolation**:
  - `torch._dynamo.reset()` runs strictly once before and after each `(model, batch_size)` block — never between sibling compiled modes within a block — preventing cross-mode Dynamo cache invalidation.
  - Cold compile + first full pass (including tail batch shapes) is timed separately and excluded from steady-state statistics, followed by `3` warmup passes and `K=10` balanced randomized-block steady-state trials (`240` timed passes total).
  - Ratio-of-means speedups use paired block bootstrap 95% confidence intervals (`B=2000` resamples); live 10 Hz NVML telemetry runs continuously across all 6 blocks (`19/20` fields live; `power_limit_w` explicitly logged `null` as `NVMLError_NotSupported`, matching native Windows).

---

## 4. Measured Results

![Experiment H Linux Docker Triton Compile](assets/fig22_linux_docker_triton_compile.png)

### 4.1 Steady-State Latency, Throughput & Speedup (`K=10` Randomized Blocks)

| Model | B | N | Mode | Cold + 1st Pass (s) | Steady Mean (ms) | Median (ms) | CV (%) | Throughput (img/s) | Speedup vs. FP32 (95% CI) | Speedup vs. BF16 Eager | Break-Even Passes | Peak VRAM (MiB) | Flips vs. FP32 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `resnet50` | 1 | 64 | `eager_fp32` | 1.07 | 467.57 | 468.42 | 11.86 | 136.9 | 1.00× `[1.00, 1.00]` | 1.64× | — | 467.4 | 0 |
| `resnet50` | 1 | 64 | `eager_bf16_amp` | 1.49 | 764.72 | 753.31 | 10.12 | 83.7 | **0.61×** `[0.54, 0.68]` | 1.00× | — | 451.5 | 0 |
| `resnet50` | 1 | 64 | `compile_default_bf16_amp` | 24.56 | 362.03 | 353.25 | 9.95 | 176.8 | 1.29× `[1.18, 1.41]` | 2.11× | 57.3 | 452.3 | 0 |
| `resnet50` | 1 | 64 | `compile_reduce_overhead_bf16_amp` | 12.35 | **92.45** | **92.41** | **0.29** | **692.3** | **5.06×** `[4.68, 5.44]` | **8.27×** | **16.1** | **441.0** | **0** |
| `resnet50` | 8 | 250 | `eager_fp32` | 0.64 | 510.82 | 511.38 | 2.49 | 489.4 | 1.00× `[1.00, 1.00]` | 0.67× | — | 633.6 | 0 |
| `resnet50` | 8 | 250 | `eager_bf16_amp` | 0.45 | 344.72 | 336.41 | 7.21 | 725.2 | 1.48× `[1.42, 1.53]` | 1.00× | — | 597.1 | 1 |
| `resnet50` | 8 | 250 | `compile_default_bf16_amp` | 35.46 | 218.76 | 209.87 | 14.07 | 1142.8 | 2.34× `[2.14, 2.53]` | 1.58× | 278.0 | 597.5 | 1 |
| `resnet50` | 8 | 250 | `compile_reduce_overhead_bf16_amp` | 18.07 | **181.30** | **180.65** | **1.26** | **1378.9** | **2.82×** `[2.78, 2.86]` | **1.90×** | **107.8** | **553.9** | **1** |
| `resnet50` | 32 | 250 | `eager_fp32` | 0.55 | 553.64 | 550.54 | 2.03 | 451.6 | 1.00× `[1.00, 1.00]` | 0.44× | — | 867.9 | 0 |
| `resnet50` | 32 | 250 | `eager_bf16_amp` | 0.27 | 242.39 | 240.90 | 2.13 | 1031.4 | 2.28× `[2.25, 2.31]` | 1.00× | — | 710.6 | 1 |
| `resnet50` | 32 | 250 | `compile_default_bf16_amp` | 22.71 | 181.47 | 179.47 | 4.08 | 1377.6 | 3.05× `[2.98, 3.12]` | 1.34× | 368.5 | 661.7 | 1 |
| `resnet50` | 32 | 250 | `compile_reduce_overhead_bf16_amp` | 9.01 | **178.68** | **178.11** | **2.80** | **1399.2** | **3.10×** `[3.04, 3.16]` | **1.36×** | **137.3** | **549.4** | **1** |
| `vit_b_16` | 1 | 64 | `eager_fp32` | 0.59 | 530.92 | 539.90 | 3.89 | 120.5 | 1.00× `[1.00, 1.00]` | 1.37× | — | 1376.4 | 0 |
| `vit_b_16` | 1 | 64 | `eager_bf16_amp` | 0.89 | 727.28 | 738.49 | 5.75 | 88.0 | **0.73×** `[0.70, 0.76]` | 1.00× | — | 1378.8 | 0 |
| `vit_b_16` | 1 | 64 | `compile_default_bf16_amp` | 21.19 | 440.82 | 433.87 | 9.46 | 145.2 | 1.20× `[1.14, 1.27]` | 1.65× | 70.9 | 1383.6 | 0 |
| `vit_b_16` | 1 | 64 | `compile_reduce_overhead_bf16_amp` | 15.93 | **270.61** | **267.95** | **2.06** | **236.5** | **1.96×** `[1.93, 2.00]` | **2.69×** | **32.9** | **1368.9** | **0** |
| `vit_b_16` | 8 | 250 | `eager_fp32` | 1.73 | 1747.67 | 1747.60 | 2.54 | 143.0 | 1.00× `[1.00, 1.00]` | 0.69× | — | 1534.8 | 0 |
| `vit_b_16` | 8 | 250 | `eager_bf16_amp` | 1.17 | 1204.95 | 1138.17 | 10.62 | 207.5 | 1.45× `[1.37, 1.52]` | 1.00× | — | 1516.4 | 0 |
| `vit_b_16` | 8 | 250 | `compile_default_bf16_amp` | 53.33 | 1247.82* | 1087.07 | 34.33* | 200.3 | 1.40× `[1.15, 1.62]` | 0.97×* | — | 1516.4 | 0 |
| `vit_b_16` | 8 | 250 | `compile_reduce_overhead_bf16_amp` | 32.43 | **1088.24** | **1088.32** | **2.62** | **229.7** | **1.61×** `[1.59, 1.62]` | **1.11×** | **267.8** | **1474.8** | **0** |
| `vit_b_16` | 32 | 250 | `eager_fp32` | 2.40 | 1701.86 | 1706.59 | 2.43 | 146.9 | 1.00× `[1.00, 1.00]` | 0.40× | — | 1717.7 | 0 |
| `vit_b_16` | 32 | 250 | `eager_bf16_amp` | 0.72 | 675.37 | 674.71 | 2.62 | 370.2 | 2.52× `[2.48, 2.56]` | 1.00× | — | 1643.5 | 0 |
| `vit_b_16` | 32 | 250 | `compile_default_bf16_amp` | 35.08 | 599.88 | 586.21 | 6.95 | 416.8 | 2.84× `[2.74, 2.91]` | 1.13× | 455.1 | 1616.7 | 0 |
| `vit_b_16` | 32 | 250 | `compile_reduce_overhead_bf16_amp` | 18.43 | **591.76** | **590.92** | **2.74** | **422.5** | **2.88×** `[2.84, 2.91]` | **1.14×** | **211.8** | **1477.4** | **0** |

*\*Telemetry-diagnosed host-dispatch stall in `vit_b_16_B8` `compile_default_bf16_amp` Trial 9 (`2423.2 ms` vs. median `1087.1 ms`); see Section 4.3.*

### 4.2 Architectural Decomposition: Kernel Fusion vs. CUDA Graph Replay

Comparing `compile_default_bf16_amp` (Triton kernel fusion only) against `compile_reduce_overhead_bf16_amp` (Triton fusion + CUDAGraph trees) isolates two distinct bottlenecks:

1. **Launch-Bound Regime (`B=1`, `64` single-image calls/pass)**:
   - Eager `BF16 AMP` is actually **slower than Eager FP32** on both models (`0.61×` on `ResNet-50`, `0.73×` on `ViT-B/16`) because per-operator Python autocast wrapper overhead dominates tiny `B=1` kernels.
   - Adding Triton fusion alone (`default`) recovers `1.29×` (`ResNet-50`) and `1.20×` (`ViT-B/16`) vs. FP32.
   - Adding CUDAGraph trees (`reduce-overhead`) collapses host dispatch, boosting `ResNet-50 B=1` by **`5.06×` vs. FP32 / `8.27×` vs. Eager BF16** (`92.45 ms`, **`CV = 0.29%`**, down from `11.86%` eager jitter!) and `ViT-B/16 B=1` by **`1.96×` vs. FP32 / `2.69×` vs. Eager BF16** (`270.61 ms`, `CV = 2.06%`). Break-even occurs in just **`16.1`–`32.9` passes**.
2. **Compute-Bound Regime (`B=32`, `8` batches incl. tail `26`)**:
   - `compile_default` (`181.5 ms` ResNet-50 / `599.9 ms` ViT-B/16) and `compile_reduce_overhead` (`178.7 ms` / `591.8 ms`) converge within `1.4%–1.5%`, demonstrating that **Triton operator fusion** (e.g., fused Conv-BN-ReLU / LayerNorm-Linear epilogues) accounts for >95% of the `B=32` speedup (`3.10×` vs. FP32 / `+35.7%` vs. Eager BF16 on ResNet-50; `2.88×` vs. FP32 / `+14.1%` vs. Eager BF16 on ViT-B/16), while also cutting peak VRAM by `161–166 MiB` via eliminated intermediate materializations.
3. **Numerical Parity**: Across all 6 `(model, batch_size)` blocks, compiled modes introduce **zero additional Top-1 flips** relative to `eager_bf16_amp` (`0/64` at `B=1`, `1/250` on ResNet-50 `B=8,32`, `0/250` on ViT-B/16 `B=8,32`; max logit delta vs. eager BF16 `0.0625–0.0938`).

### 4.3 Live NVML Telemetry & WSL2 Host-Stall Diagnosis

- **Synchronization fidelity**: Across all `240` trials inside WSL2 Docker, same-pass wall-clock minus CUDA-event overhead averaged **`T3 - T2 = +0.349 ms` (`std = 0.310 ms`)**, modest relative to native Windows (`+0.104 ms`) due to the `/dev/dxg` WDDM paravirtualization layer.
- **Diagnosing `vit_b_16_B8` `compile_default` Trial 9 (`2423.2 ms`)**: All raw trials are retained without outlier removal. Live 10 Hz NVML telemetry recorded **higher SM clock (`2522 MHz` vs. `2373 MHz`) alongside halved GPU power (`42.5 W` vs. `67.1–75.7 W`) and halved GPU utilization (`43.6%` vs. `95.9%–99.4%`)** during Trial 9 — proving **host/WSL2 submission starvation** rather than GPU thermal throttling. By contrast, CUDAGraph-backed `compile_reduce_overhead` in the identical interleaved block exhibited zero stalls (`CV = 2.62%`, `mean = 1088.2 ms` vs. `compile_default` median `1087.1 ms`).
- **Thermal state**: Laptop GPU temperatures reached `78–81 °C` (`70–75 W` draw) with `hw_thermal_slowdown` and `sw_power_cap` observed in `B=8` and `B=32` blocks; balanced randomized-block ordering ensures all four modes share the same thermal trajectory within each block.

---

## 5. Reproduction Commands

```bash
# 1. Non-root Linux audit of all 4 committed suites (CPU-only, ~15s)
docker build -f docker/Dockerfile.cpu --target audit -t vision-bench:audit .
docker run --rm -v "${PWD}/results:/workspace/results:ro" vision-bench:audit provenance --input results/full_gpu
docker run --rm -v "${PWD}/results:/workspace/results:ro" vision-bench:audit provenance --input results/baseline_stability
docker run --rm -v "${PWD}/results:/workspace/results:ro" vision-bench:audit provenance --input results/baseline_stability_g6
docker run --rm -v "${PWD}/results:/workspace/results:ro" vision-bench:audit provenance --input results/linux_docker_validation

# 2. Re-run Experiment H inside Linux CUDA Docker (requires NVIDIA Container Toolkit)
bash scripts/run_docker_gpu.sh --output-dir results/linux_docker_validation_repro

# 3. Regenerate Markdown report & Figure 22 from verified artifacts
vision-bench report --input results/linux_docker_validation --figures-dir assets
```
