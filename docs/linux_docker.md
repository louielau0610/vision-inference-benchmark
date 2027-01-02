# Experiment H — Linux inference with torch.compile

The largest speedup in this run occurred at batch size one on ResNet-50. Over a pass of 64 single-image calls, `reduce-overhead` took 92.45 ms versus 467.57 ms for eager FP32. That 5.06× ratio combines a change in precision with compilation. The eager BF16 pass took 764.72 ms.

At batch size 32, ViT-B/16 took 591.76 ms with `reduce-overhead` and 675.37 ms with eager BF16. The incremental speedup was 1.14×. The first compiled pass took 18.43 s, so short jobs may be faster in eager mode.

![Measured throughput and first-pass costs](../assets/fig22_linux_docker_triton_compile.png)

## Measurement protocol

The [archived run](../results/linux_docker_validation/) used a GeForce RTX 4060 Laptop GPU under Linux on WSL2, Docker, Python 3.11.11, PyTorch 2.6.0+cu124, CUDA 12.4 and Triton 3.2.0. The [original build recipe](https://github.com/louielau0610/vision-inference-benchmark/blob/d4570f4e73d457ff8d8c19cbf8671e61847744ac/docker/Dockerfile.cuda) documents that environment. The current CUDA 12.6 image is a different environment.

- Batch size 1 uses the first 64 images of the 250-image held-out Imagenette timing subset. Batch sizes 8 and 32 use all 250, including the final partial batch. Compare modes within each block.
- A pass covers all preloaded inputs. Steady-state CUDA event timing excludes input loading, the first pass, warmup and the separate prediction check. FP32 comparisons disable TF32.
- Each of six blocks interleaves four modes over ten paired trials. Speedups divide mean baseline time by mean candidate time. The 95% bootstrap intervals describe within-run variability on this host.
- First-pass wall time includes lazy compilation and inference. The compiler cache may already be warm. Break-even estimates divide extra first-pass time by steady-state savings relative to eager BF16 and assume those savings persist.
- Both compiled modes matched eager BF16 Top-1 predictions on the measured inputs. The table counts disagreements against FP32. This check does not establish full-dataset accuracy or bitwise equality.

## Results

| Model | B | N | Mode | First pass (s) | Steady Mean (ms) | Median (ms) | CV (%) | Throughput (img/s) | Speedup vs. FP32 (95% CI) | Speedup vs. BF16 Eager | Break-Even Passes | Peak VRAM (MiB) | Flips vs. FP32 |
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

The default compiled ViT-B/16 run at batch size 8 averaged 1,247.82 ms, slower than eager BF16 at 1,204.95 ms. The 2,423 ms trial remains in the mean. Wall time and sampled clocks alone cannot establish why that trial was slow. The compiler settings can affect fusion, launch overhead and graph capture together. This experiment does not measure their individual contributions.

## Reproduce or inspect

Verify the six published artifacts without a GPU or PyTorch after a lightweight installation.

```bash
vision-bench provenance --input results/linux_docker_validation
```

For a new run, use Linux, Docker BuildKit and NVIDIA Container Toolkit with a BF16-capable NVIDIA GPU. The optional `cuda-compile` stage extends the existing CUDA image with a compiler and Python headers. The first run needs network access for Imagenette and model weights unless both caches are populated. Do not compare results across software stacks as if only compiler flags changed.

```bash
mkdir -p data cache/torch outputs/exp_h
docker build --target cuda-compile -t vision-bench:compile \
  --build-arg GIT_COMMIT="$(git rev-parse HEAD)" \
  --build-arg GIT_DIRTY="$(test -z "$(git status --porcelain)" && echo false || echo true)" \
  --build-arg IMAGE_TAG=vision-bench:compile .
docker run --rm --init --gpus all --user "$(id -u):$(id -g)" \
  -v "$PWD/data:/workspace/data" -v "$PWD/cache/torch:/tmp/torch" \
  -v "$PWD/outputs/exp_h:/workspace/outputs" vision-bench:compile \
  run --only exp_h --config configs/linux_docker_validation.yaml \
  --device cuda --output-dir /workspace/outputs
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/outputs/exp_h:/workspace/outputs" vision-bench:compile \
  report --input /workspace/outputs --figures-dir /workspace/outputs/figures
docker run --rm --network none -v "$PWD/outputs/exp_h:/workspace/outputs:ro" \
  vision-bench:compile provenance --input /workspace/outputs
```

For a native Linux installation with the same prerequisites, use `vision-bench run --only exp_h --config configs/linux_docker_validation.yaml`. New runs default to `outputs/linux_docker_validation`. See [deployment](deployment.md) for the ordinary CPU and CUDA smoke tests.
