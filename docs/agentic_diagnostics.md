# Evidence-Grounded Agentic Performance Diagnostics (`vision-bench diagnose`)

`vision-bench diagnose` is a pure-stdlib, three-layer diagnostic engine that converts cryptographically verified GPU benchmark artifacts into structured root-cause findings and human-readable reports while enforcing **100% rejection of unverified/tampered artifacts** and **0% numeric hallucination escape**.

---

## 1. Three-Layer Zero-Hallucination Architecture

Conventional LLM log summarizers can read stale or modified files, fabricate speedup numbers, and conflate thermal throttling with host launch starvation. `vision-bench diagnose` separates security, statistical attribution, and prose generation into three auditable layers under [`src/vision_bench/diagnose/`](../src/vision_bench/diagnose/):

| Layer | Module | Responsibility | Failure Behavior |
|---|---|---|---|
| **Layer 1: Provenance Sandbox** | [`sandbox.py`](../src/vision_bench/diagnose/sandbox.py) | Read-only SHA-256 and byte-size validation against `suite_manifest.json` (`vision_bench_v2`) or `provenance_manifest.json` (`drosonav_cuda_bench_v1`). Populates an append-only `FactRegistry` anchoring every value to `artifact@sha256[:12]:json_path`. | Raises `ProvenanceRejectionError` (CLI exit code `2`). Never scans unindexed directories or reads unregistered orphan JSONs. |
| **Layer 2: Deterministic Classifier** | [`classifier.py`](../src/vision_bench/diagnose/classifier.py) | Pure-Python rule engine classifying systems regimes across 7 bottleneck categories + explicit finite-sample scope guards. | Emits only `DiagnosticFinding` objects backed by registered `[Fxxx]` fact IDs. |
| **Layer 3: Synthesizer + Verifier** | [`synthesizer.py`](../src/vision_bench/diagnose/synthesizer.py), [`verifier.py`](../src/vision_bench/diagnose/verifier.py) | Supports an offline `DeterministicEvidenceSynthesizer` (default) and a pluggable `CallableLLMSynthesizer`. Every generated narrative passes through `verify_diagnostic_narrative()`. | Raises `NarrativeHallucinationError` (CLI exit code `2`) if any `[Fxxx]` citation is missing/unknown or any numeric value diverges from its cited `FactRegistry` entry beyond display-precision rounding tolerance. |

---

## 2. Diagnostic Taxonomy (7 Root-Cause Categories)

1. **`LAUNCH_BOUND_DISPATCH`**: Small-batch eager AMP regressions (`< 0.95×` vs. FP32) resolved by CUDAGraph-backed compilation (`reduce-overhead`) or tiny-tensor `StaticPolicyGraphRunner` (`aten::` op count collapsed via Triton fusion).
2. **`COMPUTE_FUSION_BOUND`**: Large-batch (`B ≥ 32`) convergence (`≤ 5%` gap) between `compile_default` and `compile_reduce_overhead`, proving Triton kernel fusion rather than host dispatch dominates steady-state gains.
3. **`HOST_SUBMISSION_STARVATION`**: Latency spikes (`≥ 1.5×` median) accompanied by steady/high SM clock alongside depressed GPU utilization (`< 65%`) and halved power draw — isolating host/WSL2 submission stalls rather than GPU thermal throttling.
4. **`THERMAL_OR_POWER_THROTTLING`**: Active NVML `hw_thermal_slowdown` / `sw_thermal_slowdown` flags with elevated GPU temperature (`≥ 78 °C`).
5. **`PREPROCESSING_AND_NUMERICAL_PARITY_DRIFT`**: 2×2 CPU-vs-GPU preprocessing attribution (`0` flips from `channels_last`, `Jaccard = 1.0` resampling flips) and uncalibrated adaptive proxy detection (`Spearman p ≥ 0.05`).
6. **`BASELINE_INSTABILITY_OR_CONFOUNDING`**: Unexplained cross-context FP32 baseline drift (`≥ 15%` spread across contexts, as flagged in historical Experiment F) vs. verified controlled stability (Experiment G).
7. **`TRAINING_AMDAHL_AND_MEMORY_BOTTLENECK`**: Cross-repository PPO training round decomposition (`DrosoNav` `drosonav_cuda_bench_v1`), isolating rollout vs. 32-step BPTT optimization shares under Amdahl's Law.
8. **`INSUFFICIENT_EVIDENCE_OR_SCOPE_LIMIT`**: Explicit guard for low-power isolated ablations (e.g., Experiment G6 `n=3` balanced process blocks).

---

## 3. Automated 20-Case Evaluation Harness

[`src/vision_bench/diagnose/eval_harness.py`](../src/vision_bench/diagnose/eval_harness.py) (executed in CI via [`tests/test_diagnose_eval_harness.py`](../tests/test_diagnose_eval_harness.py)) validates 20 deterministic and adversarial cases without requiring a GPU or PyTorch:

| Evaluation Group | Cases | Objective | Measured Result |
|---|---:|---|---|
| **A. Real Committed Verified Suites** | 4 | Classify all 4 published suites (`full_gpu`, `baseline_stability`, `baseline_stability_g6`, `linux_docker_validation`) with 100% verifier pass | **4 / 4 (100%)** |
| **B. Synthetic Systems Regimes** | 6 | Launch-bound, compute-fusion, host starvation vs. thermal separation, FP32 drift, cross-repo `DrosoNav` P1/P2 schema | **6 / 6 (100%)** |
| **C. Adversarial Provenance Tampering** | 5 | Missing manifest, same-length single-digit SHA-256 tamper, corrupt manifest, unregistered `SENTINEL` orphan JSON, tampered `DrosoNav` JSON | **5 / 5 Rejected (100% rejection, 0% leak)** |
| **D. Adversarial LLM Hallucinations** | 5 | Fabricated speedup via `CallableLLMSynthesizer`, nonexistent `[F999]` citation, uncited quantitative claim, subtle rounding inflation, cross-fact citation mismatch | **5 / 5 Blocked (0% hallucination escape)** |

---

## 4. CLI Usage

Because `vision_bench.diagnose` uses only the Python standard library, it runs identically on Windows, Linux, and inside the lightweight non-root `vision-bench:audit` Docker container (`uid=10001`):

```bash
# Diagnose all four verified suites in one cross-suite audit
vision-bench diagnose \
  --input results/full_gpu results/baseline_stability results/baseline_stability_g6 results/linux_docker_validation \
  --json-out /tmp/diagnosis.json \
  --markdown-out /tmp/diagnosis.md

# Cross-repository diagnosis combining vision-inference-benchmark + DrosoNav CUDA benchmark
vision-bench diagnose \
  --input results/linux_docker_validation ../DrosoNav/results/cuda_graphs_benchmark

# Diagnostic-only inspection of unverified results (explicitly stamped UNVERIFIED)
vision-bench diagnose --input results/custom_unverified --allow-unverified --markdown-out /tmp/unverified.md
```
