"""YAML configuration schemas and loader for vision-inference-benchmark."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class BatchScalingConfig:
    """Configuration for Experiment A: Batch Size Scaling."""

    enabled: bool = True
    models: list[str] = field(default_factory=lambda: ["resnet50", "vit_b_16"])
    batch_sizes: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32, 64, 128])
    precisions: list[str] = field(default_factory=lambda: ["fp32", "fp16_amp"])
    warmup_iters: int = 10
    timed_iters: int = 30
    num_trials: int = 5
    input_size: int = 224
    include_e2e_transfer: bool = True


@dataclass
class PrecisionReliabilityConfig:
    """Configuration for Experiment B: Precision vs Reliability."""

    enabled: bool = True
    models: list[str] = field(default_factory=lambda: ["resnet50", "vit_b_16"])
    precisions: list[str] = field(
        default_factory=lambda: ["fp32", "fp16_amp", "bf16_amp", "fp16_cast", "bf16_cast"]
    )
    dataset: str = "imagenette"
    max_samples: int = 500
    batch_size: int = 32
    confidence_bins: list[float] = field(default_factory=lambda: [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.01])


@dataclass
class RegionBatchingConfig:
    """Configuration for Experiment C: Region-Level Batched Inference."""

    enabled: bool = True
    models: list[str] = field(default_factory=lambda: ["resnet50", "vit_b_16"])
    strategies: list[str] = field(
        default_factory=lambda: ["sequential", "per_image", "cross_image", "dynamic_microbatch"]
    )
    regions_per_image: list[int] = field(default_factory=lambda: [1, 4, 8, 16, 32, 64])
    num_images: int = 8
    max_batch_size: int = 32
    precision: str = "fp32"
    warmup_trials: int = 2
    num_trials: int = 5
    dataset: str = "imagenette_regions"
    input_size: int = 224


@dataclass
class BackendComparisonConfig:
    """Configuration for Experiment D: Backend Comparison."""

    enabled: bool = True
    models: list[str] = field(default_factory=lambda: ["resnet50", "vit_b_16"])
    backends: list[str] = field(
        default_factory=lambda: ["pytorch_eager", "onnxruntime", "torch_compile", "tensorrt"]
    )
    batch_sizes: list[int] = field(default_factory=lambda: [1, 8, 32])
    precisions: list[str] = field(default_factory=lambda: ["fp32", "fp16_amp"])
    warmup_iters: int = 10
    timed_iters: int = 30
    num_trials: int = 5
    input_size: int = 224
    strict_no_cpu_fallback: bool = True


@dataclass
class ProfilingConfig:
    """Configuration for Experiment E: Performance Profiling and 2x2 Ablation."""

    enabled: bool = True
    model: str = "resnet50"
    num_images: int = 8
    regions_per_image: int = 32
    max_batch_size: int = 32
    precision: str = "fp16_amp"
    warmup_trials: int = 3
    num_trials: int = 10
    export_chrome_trace: bool = False


@dataclass
class AdaptivePrecisionConfig:
    """Configuration for Experiment F: Confidence-Aware Adaptive Precision Inference."""

    enabled: bool = False
    models: list[str] = field(default_factory=lambda: ["resnet50", "mobilenet_v3_large", "vit_b_16"])
    low_precisions: list[str] = field(
        default_factory=lambda: ["fp16_amp", "bf16_amp", "fp16_cast", "bf16_cast"]
    )
    dataset: str = "imagenette"
    max_samples: int = 3925
    calibration_fraction: float = 0.30
    eval_batch_size: int = 32
    margin_thresholds: list[float] = field(
        default_factory=lambda: [0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20]
    )
    risk_epsilons: list[float] = field(
        default_factory=lambda: [0.0001, 0.0005, 0.001, 0.0025, 0.005]
    )
    alternative_signals: list[str] = field(
        default_factory=lambda: ["margin", "max_prob", "neg_entropy", "logit_gap"]
    )
    timing_batch_sizes: list[int] = field(default_factory=lambda: [1, 8, 16, 32, 64])
    timing_warmup_trials: int = 2
    timing_trials: int = 10
    timing_max_samples: int = 512


@dataclass
class RegionWorkloadConfig:
    """Configuration for Experiment F2: Shared-Image Multi-Region Vision Workload."""

    enabled: bool = False
    backbone: str = "vit_b_16"
    dataset: str = "coco_regions"
    num_images: int = 16
    min_regions_per_image: int = 4
    max_regions_per_image: int = 16
    crop_batch_sizes: list[int] = field(default_factory=lambda: [1, 4, 8, 16])
    precisions: list[str] = field(default_factory=lambda: ["fp32", "fp16_amp"])
    warmup_trials: int = 2
    num_trials: int = 5
    adaptive_cosine_threshold: float = 0.70
    sample_manifest_path: str | None = None


@dataclass
class BaselineStabilityConfig:
    """Configuration for Experiment G: GPU Telemetry, FP32 Baseline Stability & Adaptive Re-eval."""

    enabled: bool = False
    mode: str = "main"  # "pilot", "main", or "smoke"
    primary_model: str = "vit_b_16"
    control_models: list[str] = field(default_factory=lambda: ["resnet50"])
    primary_batch_size: int = 32
    extended_batch_sizes: list[int] = field(default_factory=lambda: [8, 16, 64])
    dataset: str = "imagenette"
    max_samples: int = 3925
    calibration_fraction: float = 0.30
    timing_max_samples: int = 250
    num_sessions: int = 3
    trials_per_session: int = 10
    warmup_passes: int = 2
    extended_trials: int = 5
    history_trials: int = 5
    process_isolation_trials: int = 5
    telemetry_enabled: bool = True
    telemetry_backend: str = "auto"  # "auto", "nvml", "nvidia_smi", "mock"
    telemetry_interval_ms: float = 100.0
    telemetry_overhead_pairs: int = 10
    run_workload_history: bool = True
    run_process_isolation: bool = True
    run_timing_comparison: bool = True
    run_operator_profiling: bool = True
    run_adaptive_reevaluation: bool = True
    adaptive_low_precision: str = "bf16_amp"
    adaptive_margin_threshold: float = 0.02
    fp32_drift_warn_pct: float = 5.0
    fp32_drift_fail_pct: float = 10.0
    max_trial_cv_warn_pct: float = 5.0
    max_trial_cv_fail_pct: float = 15.0
    max_cross_session_spread_warn_pct: float = 5.0
    max_cross_session_spread_fail_pct: float = 12.0
    min_telemetry_coverage_warn: float = 0.90
    min_telemetry_coverage_fail: float = 0.70
    max_clock_drop_warn_pct: float = 10.0
    max_clock_drop_fail_pct: float = 20.0
    min_trials_per_condition: int = 10
    # Experiment G6 — Isolated-process memory residency ablation settings
    residency_ablation_blocks: int = 3
    residency_trials_per_process: int = 5
    residency_include_r3_cast_context: bool = True
    residency_use_subprocesses: bool = True
    expected_timing_subset_fingerprint: str | None = None


@dataclass
class LinuxCompileConfig:
    """Configuration for Experiment H: Linux Container & Native Triton torch.compile Validation."""

    enabled: bool = False
    models: list[str] = field(default_factory=lambda: ["resnet50", "vit_b_16"])
    batch_sizes: list[int] = field(default_factory=lambda: [1, 8, 32])
    dataset: str = "imagenette"
    max_samples: int = 3925
    calibration_fraction: float = 0.30
    timing_max_samples: int = 250
    timing_max_samples_b1: int = 64
    modes: list[str] = field(
        default_factory=lambda: [
            "eager_fp32",
            "eager_bf16_amp",
            "compile_default_bf16_amp",
            "compile_reduce_overhead_bf16_amp",
        ]
    )
    warmup_passes: int = 2
    num_trials: int = 10
    telemetry_enabled: bool = True
    telemetry_backend: str = "auto"
    telemetry_interval_ms: float = 100.0
    expected_timing_subset_fingerprint: str | None = None


@dataclass
class SuiteConfig:
    """Top-level configuration for a reproducible benchmark run."""

    name: str = "quickstart"
    seed: int = 42
    device: str = "auto"  # "auto", "cuda", "cpu"
    pretrained: bool = True
    allow_tf32: bool = False
    randomize_order: bool = True
    output_dir: str = "results/quickstart"
    data_dir: str = "data"
    cache_dir: str = "cache"
    batch_scaling: BatchScalingConfig = field(default_factory=BatchScalingConfig)
    precision_reliability: PrecisionReliabilityConfig = field(
        default_factory=PrecisionReliabilityConfig
    )
    region_batching: RegionBatchingConfig = field(default_factory=RegionBatchingConfig)
    backend_comparison: BackendComparisonConfig = field(default_factory=BackendComparisonConfig)
    profiling: ProfilingConfig = field(default_factory=ProfilingConfig)
    adaptive_precision: AdaptivePrecisionConfig = field(default_factory=AdaptivePrecisionConfig)
    region_workload: RegionWorkloadConfig = field(default_factory=RegionWorkloadConfig)
    baseline_stability: BaselineStabilityConfig = field(default_factory=BaselineStabilityConfig)
    linux_compile: LinuxCompileConfig = field(default_factory=LinuxCompileConfig)


def _merge_dataclass(cls: type[Any], data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    valid_fields = set(cls.__dataclass_fields__.keys())
    unknown = set(data.keys()) - valid_fields
    if unknown:
        raise ValueError(f"Unknown configuration keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def load_config(path: str | Path) -> SuiteConfig:
    """Load and validate a YAML benchmark configuration file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}, got {type(raw).__name__}")

    top_keys = {
        "name",
        "seed",
        "device",
        "pretrained",
        "allow_tf32",
        "randomize_order",
        "output_dir",
        "data_dir",
        "cache_dir",
        "batch_scaling",
        "precision_reliability",
        "region_batching",
        "backend_comparison",
        "profiling",
        "adaptive_precision",
        "region_workload",
        "baseline_stability",
        "linux_compile",
    }
    unknown = set(raw.keys()) - top_keys
    if unknown:
        raise ValueError(f"Unknown top-level configuration keys: {sorted(unknown)}")

    return SuiteConfig(
        name=raw.get("name", cfg_path.stem),
        seed=int(raw.get("seed", 42)),
        device=str(raw.get("device", "auto")),
        pretrained=bool(raw.get("pretrained", True)),
        allow_tf32=bool(raw.get("allow_tf32", False)),
        randomize_order=bool(raw.get("randomize_order", True)),
        output_dir=str(raw.get("output_dir", f"results/{cfg_path.stem}")),
        data_dir=str(raw.get("data_dir", "data")),
        cache_dir=str(raw.get("cache_dir", "cache")),
        batch_scaling=_merge_dataclass(BatchScalingConfig, raw.get("batch_scaling")),
        precision_reliability=_merge_dataclass(
            PrecisionReliabilityConfig, raw.get("precision_reliability")
        ),
        region_batching=_merge_dataclass(RegionBatchingConfig, raw.get("region_batching")),
        backend_comparison=_merge_dataclass(BackendComparisonConfig, raw.get("backend_comparison")),
        profiling=_merge_dataclass(ProfilingConfig, raw.get("profiling")),
        adaptive_precision=_merge_dataclass(AdaptivePrecisionConfig, raw.get("adaptive_precision")),
        region_workload=_merge_dataclass(RegionWorkloadConfig, raw.get("region_workload")),
        baseline_stability=_merge_dataclass(
            BaselineStabilityConfig, raw.get("baseline_stability")
        ),
        linux_compile=_merge_dataclass(LinuxCompileConfig, raw.get("linux_compile")),
    )
