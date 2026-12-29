# Confidence-Aware Adaptive Precision Inference (Experiment F)

## 1. Research Question & Experimental Protocol

**Research Question**: *Can a confidence-aware mixed-precision inference policy retain most of the computational benefits of low-precision execution while reducing prediction disagreements with an IEEE FP32 reference?*

### Protocol Safeguards
- **Strict IEEE FP32 Reference**: `allow_tf32=False` (`torch.backends.cuda.matmul.allow_tf32 = False`, `cudnn.allow_tf32 = False`, `set_float32_matmul_precision("highest")`).
- **Models**: `ResNet-50` (`ResNet50_Weights.IMAGENET1K_V2`, 25.56M), `MobileNetV3-Large` (`MobileNet_V3_Large_Weights.IMAGENET1K_V2`, 5.48M), and `ViT-B/16` (`ViT_B_16_Weights.IMAGENET1K_V1`, 86.57M).
- **Precision Regimes**: `FP16 AMP`, `BF16 AMP` (shared FP32 master weights via `torch.amp.autocast`), plus `FP16 Cast` and `BF16 Cast` (separate untouched FP32 fallback model copy; truncated low-precision weights are **never** upcast back to FP32).
- **Dataset & Disjoint Stratified Split**: Imagenette2-320 validation split (`n = 3,925` real images, mapped to ImageNet-1K classes) deterministically split (`seed = 42`) into **30% calibration (`n_cal = 1,178`, fingerprint `b277fe3e6eb387b5`)** and **70% held-out evaluation (`n_eval = 2,747`)** preserving class proportions. All risk-constrained thresholds are fitted exclusively on the calibration split.
- **Prior Exploration Disclosure**: Experiment B previously evaluated the full Imagenette2-320 validation set (`n = 3,925`) during exploratory margin analysis. While Experiment F enforces a strict disjoint 30/70 split for policy fitting, independent unseen test sets remain desirable for external generalization (see [Limitations](../README.md#8-limitations)).
- **No FP32 Leakage**: All deployable policies (Policies B–E) compute confidence exclusively from observable low-precision logits (`margin`, `max_prob`, `neg_entropy`, `logit_gap`). Hindsight `oracle_fp32_margin` policies are explicitly tagged `oracle_only=True` and excluded from deployable rankings.
- **Real Online Execution**: Systems metrics come from actually executing `AdaptivePrecisionEngine` on held-out real images across `B ∈ {1, 8, 16, 32, 64}` (`n = 80` at `B = 1` for `800` per-batch samples; `n = 250` at `B ≥ 8` preserving incomplete tail batches `[2, 10, 26, 58]`) over **10 randomized interleaved timing trials** on an NVIDIA GeForce RTX 4060 Laptop GPU. The linear formula `low_ms + fallback_rate × fp32_ms` is reported strictly as a theoretical reference to measure real overhead divergence.

---

## 2. Observable Confidence Signal Discriminative Power (Held-Out `n = 2,747`)

Can low-precision outputs identify Top-1 flips relative to FP32 without observing FP32? Table 1 reports exact Mann–Whitney AUROC and Average Precision (AP) on the held-out split (`ViT-B/16 fp16_cast` produced `0/2,747` flips and is omitted from ranking metrics).

| Model | Low Precision | Eval Flips / 2,747 | `margin` AUROC / AP | `logit_gap` AUROC / AP | `max_prob` AUROC / AP | `neg_entropy` AUROC / AP | Oracle FP32 Margin (Non-Deployable) |
|---|---|---:|---:|---:|---:|---:|---:|
| ResNet-50 | `fp16_amp` | 2 (0.073%) | **0.9996** / **0.583** | 0.9989 / 0.417 | 0.9847 / 0.035 | 0.8741 / 0.008 | 0.9984 / 0.250 |
| ResNet-50 | `bf16_amp` | 11 (0.400%) | 0.9957 / **0.549** | **0.9965** / 0.547 | 0.9369 / 0.053 | 0.8160 / 0.015 | 0.9932 / 0.308 |
| ResNet-50 | `fp16_cast` | 3 (0.109%) | **0.9982** / **0.341** | 0.9980 / 0.306 | 0.9677 / 0.029 | 0.8610 / 0.007 | 0.9990 / 0.458 |
| ResNet-50 | `bf16_cast` | 13 (0.473%) | 0.9933 / **0.729** | **0.9944** / 0.659 | 0.9411 / 0.087 | 0.8370 / 0.019 | 0.9951 / 0.371 |
| MobileNetV3-L | `fp16_amp` | 5 (0.182%) | 0.9976 / 0.610 | **0.9984** / **0.648** | 0.9132 / 0.020 | 0.8012 / 0.009 | 0.9986 / 0.597 |
| MobileNetV3-L | `bf16_amp` | 37 (1.347%) | **0.9893** / **0.471** | 0.9880 / 0.463 | 0.9394 / 0.152 | 0.8553 / 0.063 | 0.9873 / 0.466 |
| MobileNetV3-L | `fp16_cast` | 4 (0.146%) | 0.9970 / 0.448 | **0.9976** / **0.473** | 0.8848 / 0.017 | 0.6977 / 0.005 | 0.9991 / 0.658 |
| MobileNetV3-L | `bf16_cast` | 42 (1.529%) | **0.9799** / **0.372** | 0.9789 / 0.343 | 0.9275 / 0.180 | 0.8460 / 0.089 | 0.9755 / 0.264 |
| ViT-B/16 | `fp16_amp` | 1 (0.036%) | **1.0000** / **1.000** | **1.0000** / **1.000** | 0.9490 / 0.007 | 0.8248 / 0.002 | 0.9996 / 0.500 |
| ViT-B/16 | `bf16_amp` | 3 (0.109%) | **0.9993** / **0.533** | **0.9993** / **0.533** | 0.9458 / 0.013 | 0.7256 / 0.003 | 0.9970 / 0.342 |
| ViT-B/16 | `bf16_cast` | 5 (0.182%) | **0.9995** / **0.743** | 0.9993 / 0.734 | 0.9646 / 0.224 | 0.8276 / 0.047 | 0.9985 / 0.752 |

**Takeaway**: Observable low-precision **`margin`** (`p_top1 - p_top2`) and **`logit_gap`** (`z_top1 - z_top2`) achieve **0.979–1.000 AUROC** across every non-zero-flip regime, matching or slightly surpassing the non-deployable Oracle FP32 margin. By contrast, `max_prob` (`0.885–0.985`) and `neg_entropy` (`0.698–0.874`) suffer 3×–20× worse Average Precision because they conflate tail-class spread with Top-1/Top-2 boundary proximity.

---

## 3. Held-Out Policy Reliability & Calibration Risk Audit (`n_eval = 2,747`)

Table 2 compares Policies A–E and the Oracle-Only upper bound across primary AMP regimes (`BF16 AMP` and `FP16 AMP`). Exact one-sided 95% Clopper–Pearson upper bounds are reported alongside point estimates. Notice that at `n_cal = 1,178`, even `0` calibration errors yield a minimum 95% Clopper–Pearson upper bound of **`0.254%`**, so targets `ε ≤ 0.25%` are explicitly flagged **`statistically_unresolved`**.

| Model & Precision | Policy | Threshold τ | Fallback (%) | Residual Flips / 2,747 | Residual Rate (CP95 Upper) | Flip Recall | Top-1 Acc (Δ vs. Static) | Calib. Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **ResNet-50 · `bf16_amp`** | Policy A: FP32 Ref | — | 100.00 | 0 | 0.000% (≤0.109%) | 100.0% | 87.55% (-0.07 pp) | — |
| | Policy B: Static Low | — | 0.00 | 11 | 0.400% (≤0.662%) | 0.0% | 87.62% (+0.00 pp) | — |
| | Policy C: Margin 0.01 | 0.0100 | 1.57 | 1 | 0.036% (≤0.173%) | 90.9% | 87.51% (-0.11 pp) | fixed |
| | Policy C: Margin 0.02 | 0.0200 | 3.13 | **0** | **0.000%** (≤0.109%) | **100.0%** | 87.55% (-0.07 pp) | fixed |
| | Policy C: Margin 0.10 | 0.1000 | 13.29 | **0** | **0.000%** (≤0.109%) | **100.0%** | 87.55% (-0.07 pp) | fixed |
| | Policy D: Calib ε=0.10% | 0.0038 | 0.66 | 3 | 0.109% (≤0.282%) | 72.7% | 87.59% (-0.04 pp) | unresolved |
| | Policy E: LogitGap ε=0.10% | 0.0313 | 0.98 | 2 | 0.073% (≤0.229%) | 81.8% | 87.55% (-0.07 pp) | unresolved |
| | Policy E: MaxProb ε=0.10% | 0.1230 | 3.42 | 8 | 0.291% (≤0.525%) | 27.3% | 87.73% (+0.11 pp) | unresolved |
| | Policy E: NegEntropy ε=0.10% | -5.2273 | 16.75 | 4 | 0.146% (≤0.333%) | 63.6% | 87.59% (-0.04 pp) | unresolved |
| | *Oracle FP32 Margin 0.10* | *0.1000* | *13.07* | *0* | *0.000%* (≤0.109%) | *100.0%* | *87.55%* (-0.07 pp) | *oracle_only* |
| **MobileNetV3-L · `bf16_amp`** | Policy A: FP32 Ref | — | 100.00 | 0 | 0.000% (≤0.109%) | 100.0% | 80.85% (+0.00 pp) | — |
| | Policy B: Static Low | — | 0.00 | 37 | 1.347% (≤1.768%) | 0.0% | 80.85% (+0.00 pp) | — |
| | Policy C: Margin 0.02 | 0.0200 | 3.64 | 4 | 0.146% (≤0.333%) | 89.2% | 80.85% (+0.00 pp) | fixed |
| | Policy C: Margin 0.05 | 0.0500 | 7.86 | **0** | **0.000%** (≤0.109%) | **100.0%** | 80.85% (+0.00 pp) | fixed |
| | Policy C: Margin 0.10 | 0.1000 | 13.65 | **0** | **0.000%** (≤0.109%) | **100.0%** | 80.85% (+0.00 pp) | fixed |
| | Policy D: Calib ε=0.10% | 0.0147 | 2.88 | 9 | 0.328% (≤0.571%) | 75.7% | 80.78% (-0.07 pp) | unresolved |
| | Policy E: LogitGap ε=0.10% | 0.0938 | 3.79 | **2** | **0.073%** (≤0.229%) | **94.6%** | 80.85% (+0.00 pp) | unresolved |
| | Policy E: MaxProb ε=0.10% | 0.2989 | 15.25 | 4 | 0.146% (≤0.333%) | 89.2% | 80.78% (-0.07 pp) | unresolved |
| | Policy E: NegEntropy ε=0.10% | -3.0794 | 29.09 | 6 | 0.218% (≤0.431%) | 83.8% | 80.78% (-0.07 pp) | unresolved |
| **ViT-B/16 · `bf16_amp`** | Policy A: FP32 Ref | — | 100.00 | 0 | 0.000% (≤0.109%) | 100.0% | 91.85% (-0.11 pp) | — |
| | Policy B: Static Low | — | 0.00 | 3 | 0.109% (≤0.282%) | 0.0% | 91.95% (+0.00 pp) | — |
| | Policy C: Margin 0.01 | 0.0100 | **0.25** | **0** | **0.000%** (≤0.109%) | **100.0%** | 91.85% (-0.11 pp) | fixed |
| | Policy C: Margin 0.02 | 0.0200 | 0.55 | **0** | **0.000%** (≤0.109%) | **100.0%** | 91.85% (-0.11 pp) | fixed |
| | Policy C: Margin 0.10 | 0.1000 | 3.68 | **0** | **0.000%** (≤0.109%) | **100.0%** | 91.85% (-0.11 pp) | fixed |
| | Policy D: Calib ε=0.10% | -1.0000 | 0.00 | 3 | 0.109% (≤0.282%) | 0.0% | 91.95% (+0.00 pp) | unresolved |
| **FP16 AMP (all 3 models)** | Static Low (R50 / MNv3 / ViT) | — | 0.00 | 2 / 5 / 1 | 0.073% / 0.182% / 0.036% | 0.0% | 87.55 / 80.82 / 91.88% | — |
| | Margin 0.01 (R50 / MNv3 / ViT) | 0.0100 | 1.64 / 1.82 / 0.22 | **0 / 0 / 0** | **0.000%** (≤0.109%) | **100.0%** | 87.55 / 80.85 / 91.85% | fixed |

**Critical Distinction — Parity vs. Ground-Truth Accuracy**: Restoring FP32 agreement does **not** systematically raise ground-truth Top-1 accuracy. On `ResNet-50 bf16_amp` (`-0.07 pp`), `MobileNetV3-L bf16_cast` (`-0.15 pp`), and `ViT-B/16 bf16_amp` (`-0.11 pp`), low-precision boundary flips slightly favored the ground-truth label by 1–4 images. Adaptive precision protects **behavioral regression parity against FP32**, not ground-truth accuracy.

![Fallback Rate vs. Residual Disagreement](../assets/fig11_fallback_vs_residual_disagreement.png)

---

## 4. Real Executed Online Systems Benchmark (RTX 4060, `K = 10` Interleaved Trials)

Table 3 reports real measured end-to-end performance at `B = 32` (`n = 250` real held-out images; 8 batches with incomplete tail batch `26`) alongside the theoretical linear proxy (`low_ms + fallback_rate × fp32_ms`).

| Model | Precision | Policy | Online FB (%) | Real Latency (ms) | Linear Proxy (ms) | Gap vs. Linear (ms) | Throughput (img/s) | Speedup vs. FP32 | Batch P95 / P99 (ms) | Peak VRAM (Copy +MiB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ResNet-50** | `bf16_amp` | FP32 Ref | 100.0 | 862.1 ± 8.0 | 862.1 | 0.0 | 290.0 | 1.00× | 114.0 / 117.3 | 668.6 (0.0) |
| | | Static Low | 0.0 | 349.0 ± 3.1 | 349.0 | 0.0 | 716.5 | **2.47×** | 47.6 / 47.8 | 512.3 (0.0) |
| | | Margin τ=0.02 | 3.6 | 399.7 ± 6.5 | 380.0 | +19.7 | 625.6 | **2.16×** | 59.9 / 67.1 | 512.3 (0.0) |
| | | Margin τ=0.10 | 11.6 | 467.8 ± 6.3 | 449.0 | +18.8 | 534.7 | 1.84× | 78.8 / 81.0 | 512.3 (0.0) |
| | | Calib ε=0.10% | 0.4 | 360.0 ± 5.2 | 352.4 | +7.5 | 694.6 | **2.39×** | 56.4 / 57.8 | 512.3 (0.0) |
| | `bf16_cast` | Margin τ=0.02 | 2.8 | 377.9 ± 4.1 | 365.9 | +12.0 | 661.7 | **2.27×** | 59.5 / 68.4 | 572.0 (**+50.4**) |
| | `fp16_amp` | Static / τ=0.02 | 0.0 / 3.6 | 335.1 / 383.9 | 335.1 / 366.0 | 0.0 / +17.9 | 746.3 / 651.3 | **2.57× / 2.24×** | 45.6 / 58.9 | 511.9 (0.0) |
| **MobileNetV3-L** | `bf16_amp` | FP32 Ref | 100.0 | 235.4 ± 14.3 | 235.4 | 0.0 | 1,071.8 | 1.00× | 39.5 / 41.7 | 415.4 (0.0) |
| | | Static Low | 0.0 | 145.6 ± 8.5 | 145.6 | 0.0 | 1,726.4 | **1.62×** | 24.4 / 27.0 | 307.1 (0.0) |
| | | Margin τ=0.02 | 2.4 | 203.1 ± 12.1 | 151.3 | **+51.8** | 1,239.1 | 1.16× | 40.2 / 46.2 | 307.1 (0.0) |
| | | Margin τ=0.10 | 14.0 | 249.5 ± 17.5 | 178.6 | **+71.0** | 1,016.9 | **0.94× (slower!)** | 44.9 / 51.2 | 307.1 (0.0) |
| | | LogitGap ε=0.10% | 1.6 | 187.4 ± 16.4 | 149.4 | +38.0 | 1,376.2 | **1.26×** | 39.9 / 48.4 | 307.1 (0.0) |
| | `bf16_cast` | Static / Calib | 0.0 / 4.4 | 137.4 / 195.2 | 137.4 / 147.7 | 0.0 / +47.6 | 1,845.3 / 1,292.6 | **1.70× / 1.20×** | 24.7 / 38.4 | 327.1 (**+10.6**) |
| | `fp16_amp` | Static / τ=0.02 | 0.0 / 2.0 | 158.3 / 237.6 | 158.3 / 162.7 | 0.0 / +75.0 | 1,585.2 / 1,059.4 | **1.40× / 0.93×** | 24.0 / 44.9 | 307.1 (0.0) |
| **ViT-B/16** | `bf16_amp` | FP32 Ref | 100.0 | 3,803.5 ± 68.7 | 3,803.5 | 0.0 | 65.9 | 1.00× | 549.9 / 637.3 | 1,053.8 (0.0) |
| | | Static Low | 0.0 | 1,383.1 ± 31.1 | 1,383.1 | 0.0 | 182.1 | **2.75×** | 211.0 / 217.8 | 979.7 (0.0) |
| | | Margin τ=0.02 | 0.8 | 1,403.1 ± 33.7 | 1,413.6 | -10.4 | 178.9 | **2.71×** | 213.1 / 236.8 | 979.7 (0.0) |
| | | Margin τ=0.10 | 3.2 | 1,503.3 ± 36.1 | 1,504.8 | -1.6 | 166.9 | **2.53×** | 233.6 / 278.3 | 979.7 (0.0) |
| | `bf16_cast` | Static / τ=0.02 | 0.0 / 0.4 | 858.2 / 890.2 | 858.2 / 868.9 | 0.0 / +21.3 | 291.3 / 280.9 | **3.10× / 2.99×** | 110.9 / 134.1 | 1,124.5 (**+181.2**) |
| | `fp16_amp` | Static / τ=0.02 | 0.0 / 0.8 | 1,377.5 / 1,396.4 | 1,377.5 / 1,408.1 | 0.0 / -11.7 | 182.8 / 179.4 | **2.78× / 2.74×** | 217.1 / 208.8 | 979.1 (0.0) |
| | `fp16_cast` | Static / τ=0.02 | 0.0 / 0.8 | 855.3 / 894.3 | 855.3 / 876.5 | 0.0 / +17.8 | 292.3 / 279.6 | **3.11× / 2.97×** | 110.3 / 128.0 | 1,124.5 (**+181.2**) |

*Note on tail quantiles*: At `B = 32` (`8` batches × `10` trials = `80` batch samples) and `B = 64` (`4` × `10` = `40` samples), `P99` carries an automatic finite-sample `quantile_warning` (`n < 100`). At `B = 1` (`800` samples), `B = 8` (`320` samples), and `B = 16` (`160` samples), `P95` and `P99` exceed the 100-sample threshold.

![Risk-Throughput Pareto Frontier](../assets/fig10_adaptive_risk_throughput_pareto.png)
![Measured Latency vs. Analytical Proxy](../assets/fig12_threshold_vs_latency.png)
![Architecture Policy Comparison](../assets/fig13_policy_comparison_architectures.png)
![Online Runtime Overhead Breakdown](../assets/fig14_adaptive_runtime_overhead.png)

---

## 5. Direct Answers to the Seven Research Questions

1. **Does low-precision margin predict FP32-vs-low-precision flips?**
   **Yes.** Across all 11 non-zero-flip `(model, precision)` pairs, low-precision `margin` achieves **0.980–1.000 AUROC**, matching or slightly beating the hindsight FP32 margin (`0.976–0.9996`).
2. **Does the Experiment B `FP32 margin < 0.10` finding transfer to online low-precision decisions?**
   **Yes for recall (`100%`, `0/2,747` residual flips across all 12 configs), no for cost-optimality.** Fixed `τ = 0.10` incurs `13.3%–13.7%` fallback on CNNs when `τ = 0.02` (`3.1%`) already yields `0/2,747` on ResNet-50 (`fp16_amp`/`bf16_amp`/`fp16_cast`) and `τ = 0.01–0.02` (`0.22%–0.80%`) suffices on ViT-B/16.
3. **Which observable confidence signal provides the best risk–cost trade-off?**
   **Top-1 vs. Top-2 boundary signals (`margin` and `logit_gap`) decisively outperform `max_prob` and `neg_entropy`.** On `MobileNetV3-L bf16_amp` (`ε = 0.10%`), `logit_gap` cuts residual flips from `37` to `2` at `3.79%` fallback, whereas `max_prob` needs `15.25%` (`4` residual) and `neg_entropy` needs `29.09%` (`6` residual).
4. **Does real executed adaptive fallback retain net computational speedups over FP32?**
   **Yes on compute-bound models and batch sizes (`B ≥ 16–64`)**: `ViT-B/16 bf16_amp τ=0.02` delivers **`2.71×`** vs. FP32 (retaining `98.6%` of static `2.75×` with `0/2,747` flips); `ResNet-50 bf16_amp τ=0.02` delivers **`2.16×`** (`-53.6%` latency, `0/2,747` flips); `MobileNetV3-L bf16_amp` reaches **`1.58×–1.67×`** at `B = 64`.
5. **Do different architectures require different fallback thresholds?**
   **Yes.** Sharp Transformer logits (`ViT-B/16`) reach `0/2,747` flips at `τ = 0.01–0.02` (`<1%` fallback), `ResNet-50` requires `τ = 0.02–0.05` (`3.1%–7.6%`), and depthwise-separable `MobileNetV3-Large` under 7-bit BF16 needs `τ = 0.05–0.10` (`7.9%–13.7%`) to reach zero flips.
6. **When does micro-batch fallback overhead offset low-precision savings?**
   - **Small/launch-bound batches**: At `B = 1` on `ResNet-50` (`0.59×–0.68×`) and `B ∈ {1, 8, 16}` on `MobileNetV3-Large` (`0.57×–0.87×`), even static AMP loses to FP32 due to dispatch overhead; adaptive fallback makes it worse (`0.40×–0.66×`).
   - **Per-batch micro-batch amplification**: On `MobileNetV3-L bf16_amp B = 32`, `τ = 0.10` triggers partial fallback in **8/8 batches** (`~4` images/batch). Executing 8 tiny FP32 micro-batches costs `122.7 ms` — half of a full `B = 32` FP32 pass for just 14% of images — pushing real latency (`249.5 ms`, **`0.94×`**) **`+71.0 ms` above the linear proxy (`178.6 ms`)** and slower than pure FP32 (`235.4 ms`)!
   - **Cross-batch queuing mitigation**: Accumulating uncertain samples across batches into full FP32 micro-batches (rather than flushing per batch) would eliminate this small-`k` penalty at the cost of increased per-request tail latency.
7. **When is static FP16 strictly more rational than adaptive precision?**
   Whenever **10-bit mantissa FP16** already satisfies the reliability target: `ViT-B/16 fp16_cast` (`0/2,747` flips, `3.11×`), `ViT-B/16 fp16_amp` (`0.036%` flips, `2.78×–2.93×`), and `ResNet-50 fp16_amp` (`0.073%` flips, `2.57×`) achieve `≥99.93%` FP32 agreement with zero `torch.nonzero` synchronization, tighter `P99` tail latency, and zero weight-copy VRAM overhead (`+50.4–181.2 MiB` required by cast modes). Adaptive precision is most compelling under **BF16 / lower-mantissa regimes** on **compute-bound batch sizes (`B ≥ 32`)** when strict FP32 behavioral parity is required.
