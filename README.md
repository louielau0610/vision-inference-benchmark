# Vision Inference Benchmark

[![CI](https://github.com/louielau0610/vision-inference-benchmark/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/louielau0610/vision-inference-benchmark/actions/workflows/ci.yml)
[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%E2%80%933.12-185CCB)](pyproject.toml)
[![MIT license](https://img.shields.io/badge/License-MIT-007867)](LICENSE)

Measure how batching, precision and compilation change **inference time and prediction agreement** in PyTorch and ONNX Runtime. The benchmark covers image classification and multi-region visual encoding with ResNet-50, MobileNetV3-Large and ViT-B/16.

[Inspect the results](#inspect-the-results) · [Run a benchmark](#run-a-benchmark) · [System architecture](#system-architecture) · [Experiment index](#experiment-index)

## Encoding 505 regions in 3.95 seconds

A dual-view encoder needs both the full image and a local crop for each region. The sequential baseline encodes the same image once per box. Encoding each image once and sharing its patch features across boxes saved 7.8 seconds per pass, the largest gain in this experiment.

[![Mean time for 505 regions fell from 16.25 s to 8.43 s with feature reuse, 7.28 s with crop batching and 3.95 s with FP16 autocast.](assets/region_encoding.svg)](results/full_gpu/exp_f2_region_workload.json)

On an **RTX 4060 Laptop GPU (8 GiB)**, the combined changes produced a **4.11× speedup** over sequential FP32. Timing covers dual-view ViT-B/16 encoding on 50 COCO 2017 images. Caption generation and text retrieval are outside the measurement.

[Encoder implementation](src/vision_bench/workloads/shared_region_vit.py) · [All seven configurations](assets/fig15_region_workload_scaling.png) · [Trial data](results/full_gpu/exp_f2_region_workload.json) · [Method](docs/region_workloads.md)

## What changes when inference gets faster?

### When is an FP32 retry worth it?

For each image, the adaptive policy runs BF16 autocast first. If the top two class probabilities differ by less than 0.02, it retries in FP32. On the same 2,747 Imagenette evaluation images, the policy gave different results across models.

| Model | BF16 disagreements | FP32 retries | Remaining disagreements |
|---|---:|---:|---:|
| ViT-B/16 | 3 | 15 (0.55%) | **0** |
| ResNet-50 | 11 | 86 (3.13%) | **0** |
| MobileNetV3-Large | 37 | 100 (3.64%) | **4** |

A disagreement means the top prediction changed relative to FP32. The reference can also be wrong. Experiment F used 1,178 separate calibration images. An earlier exploratory analysis used the entire validation set.

[Policy and uncertainty bounds](docs/adaptive_precision.md) · [Risk vs. throughput](assets/fig10_adaptive_risk_throughput_pareto.png) · [Evaluation records](results/full_gpu/exp_f_adaptive_precision.json)

### Which change explains the result?

| Question | Controlled comparison | Evidence |
|---|---|---|
| Did memory layout change predictions? | On 256 ResNet-50 crops, switching to `channels_last` alone changed **0** predictions. Switching from PIL to GPU resizing changed **11** under either layout. Together the changes cut mean time from 710 to 255 ms. | [E · 2×2 ablation](assets/fig9_profiling_ab.png) |
| How much did compilation add? | For ViT-B/16 at batch size 32, `reduce-overhead` cut a 250-image pass from 675 to 592 ms **at fixed BF16 precision**. The first compiled pass took 18.43 s. | [H · Cold and steady-state timing](docs/linux_docker.md) |
| Did the timing hold across sessions? | The isolated memory experiment **failed** its stability check. The largest spread across three sessions was 28.82%, above the 12% limit. Thermal slowdown flags were present. | [G6 · Audit record](results/baseline_stability_g6/exp_g6_regression_checks.json) |

These measurements come from one laptop GPU. Experiments A–G6 used CUDA 12.6 and H used CUDA 12.4. The archived adaptive runs in G lack enough metadata to verify cross-session comparability; a separate full-metadata 3-process re-evaluation (`comparability_valid=True`, retaining active thermal-throttling warnings) is archived in [results/adaptive_reeval_verified/report.md](results/adaptive_reeval_verified/report.md). See the [stability analysis](docs/baseline_stability.md) and [evidence index](docs/reproducibility.md#5-evidence-index) before comparing runs.

## System architecture

[![The runner feeds image or region workloads through an inference backend, records timing and prediction data, and writes a run archive. Reports and diagnostics read the archived results through manifest checks.](assets/system_architecture.svg)](assets/system_architecture.png)

The [runner](src/vision_bench/benchmarks/runner.py) dispatches each workload to its configured backend. The [timing code](src/vision_bench/metrics/timing.py) separates CUDA event timing from wall time. Selected experiments also sample [GPU telemetry](docs/gpu_telemetry.md).

The [manifest validator](src/vision_bench/provenance.py) checks registered files before analysis. A valid checksum means the file matches its manifest. Stability and prediction agreement have separate tests.

## Inspect the results

With Python 3.10–3.12, you can audit the four committed suites and generate a diagnostic report without installing PyTorch, downloading weights or running a GPU.

```bash
git clone https://github.com/louielau0610/vision-inference-benchmark.git
cd vision-inference-benchmark
python -m pip install --no-deps -e .

vision-bench provenance --input results/full_gpu
vision-bench diagnose \
  --input results/full_gpu results/baseline_stability \
          results/baseline_stability_g6 results/linux_docker_validation \
  --markdown-out outputs/diagnosis.md --json-out outputs/diagnosis.json
```

Open `outputs/diagnosis.md` and follow a reference such as `[F001]` to its source file, field and run ID in `outputs/diagnosis.json`. The [offline diagnostic rules](docs/agentic_diagnostics.md) flag patterns for investigation. A timing spike alone cannot identify its cause.

## Run a benchmark

From the repository root on Linux with Docker and Make, run the CPU smoke test. The image build needs network access. The benchmark then runs offline on synthetic inputs and writes its report and figures to `outputs/docker_quickstart/`.

```bash
make docker-quickstart
```

| Task | Command or guide |
|---|---|
| Verify the four archived suites in a read-only mount | `make docker-verify` |
| Check CUDA, ONNX Runtime CUDA and NVML with NVIDIA Container Toolkit | `make docker-smoke-gpu` |
| Install natively or use Compose | [Deployment](docs/deployment.md) · [Troubleshooting](docs/troubleshooting.md) |
| Run the Linux compilation benchmark | [Build the compiler image and run H](docs/linux_docker.md#reproduce-or-inspect) |

<details>
<summary>Native commands for individual experiments</summary>

Use the [native installation instructions](docs/deployment.md#5-native-installation-without-docker) first. The synthetic CPU example uses untrained weights. GPU experiments require the appropriate datasets and pretrained weights. Use a separate output directory for each run to protect the published results.

```bash
vision-bench doctor
vision-bench run --config configs/quickstart.yaml --device cpu --output-dir outputs/quickstart
vision-bench report --input outputs/quickstart
vision-bench provenance --input outputs/quickstart
```

```bash
# A, B and D. Select one experiment at a time.
vision-bench run --config configs/full_gpu.yaml --only exp_a --output-dir outputs/a
vision-bench run --config configs/full_gpu.yaml --only exp_b --output-dir outputs/b
vision-bench run --config configs/full_gpu.yaml --only exp_d --output-dir outputs/d

# Region batching, profiling and adaptive precision
vision-bench regions --config configs/regions.yaml --output-dir outputs/c
vision-bench profile --config configs/profiling.yaml --output-dir outputs/e
vision-bench adaptive --config configs/adaptive.yaml --output-dir outputs/f
vision-bench workload --config configs/region_workload.yaml --output-dir outputs/f2

# Baseline stability, isolated processes and compilation
vision-bench stability --config configs/baseline_stability.yaml --output-dir outputs/g
vision-bench run --config configs/residency_ablation_g6.yaml --only exp_g6 --output-dir outputs/g6
vision-bench run --config configs/linux_docker_validation.yaml --only exp_h --output-dir outputs/h
```

For the archived F2 image selection, set `region_workload.sample_manifest_path` in a copy of the configuration to [the frozen COCO manifest](configs/manifests/coco_val2017_f2_historical_50images.json). Run `vision-bench workload` with that configuration.

</details>

## Experiment index

| ID | Experiment | Implementation or protocol | Result |
|---|---|---|---|
| A | Batch size, throughput and memory | [Batch scaling](src/vision_bench/benchmarks/exp_a_batching.py) | [Throughput](assets/fig1_throughput_vs_batch_size.png) |
| B | Precision and top-1 agreement | [Precision audit](src/vision_bench/benchmarks/exp_b_precision.py) | [Flip rates](assets/fig7_flip_rate_vs_margin.png) |
| C | Region micro-batching | [Batching strategies](src/vision_bench/batching) | [Scaling](assets/fig6_region_batching.png) |
| D | Inference backends | [Backend comparison](src/vision_bench/benchmarks/exp_d_backends.py) | [Speedups](assets/fig5_backend_speedup.png) |
| E | Preprocessing and memory layout | [Paired comparisons](docs/methodology.md) | [Measurements](results/full_gpu/exp_e_profiling.json) |
| F | Adaptive precision | [Fallback engine](src/vision_bench/adaptive/engine.py) | [Runtime overhead](assets/fig14_adaptive_runtime_overhead.png) |
| F2 | Dual-view encoding | [Region workload](src/vision_bench/workloads/exp_f2_region_workload.py) | [Region throughput](assets/fig15_region_workload_scaling.png) |
| G | FP32 baseline stability & verified adaptive re-eval | [Session protocol](docs/baseline_stability.md) | [Session report](results/baseline_stability/report.md) · [Verified adaptive](results/adaptive_reeval_verified/report.md) |
| G6 | Isolated GPU memory residency | [Configuration](configs/residency_ablation_g6.yaml) | [Process comparison](assets/fig21_isolated_residency_ablation.png) |
| H | Linux compilation | [Compiler modes](src/vision_bench/benchmarks/exp_h_linux_compile.py) | [First pass and steady state](assets/fig22_linux_docker_triton_compile.png) |

[Measurement methodology](docs/methodology.md) · [Reproducibility & evidence index](docs/reproducibility.md#5-evidence-index) · [CI workflow](.github/workflows/ci.yml) · [MIT license](LICENSE)
